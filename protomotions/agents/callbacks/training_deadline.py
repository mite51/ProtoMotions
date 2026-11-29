"""Absolute wall-clock stop and runtime continuation audit for bounded local jobs."""

from __future__ import annotations

import json
from pathlib import Path
import signal
import time

import torch


class TrainingDeadline:
    """Fabric callback that audits true-resume state at fit start and enforces a wall-clock deadline.

    Responsibilities:
    1. On `on_fit_start(agent)`:
       - Verifies that `agent` loaded in `RESUME` mode has bit-for-bit identical
         model parameters, `actor_optimizer` / `critic_optimizer` Adam moments and step counts,
         `epoch`, `step_count`, `adv_mean_ema` / `adv_std_ema`, and `running_reward_norm`
         relative to `root_dir / "last.ckpt"`.
       - If `continuation.json` records a zero-padded input extension (`migration`),
         instantiates the parent model before any policy update and asserts numerical
         forward-pass parity (`mean_action` and `value` within `2e-4`) on live environment
         reset observations, writing `migration_parity.json`.
       - Writes `runtime_resume_audit.json` so the supervisor can verify that true-resume
         was audited before any gradient step.
       - If `curriculum.json` requests `validate_strength`, verifies that `set_body_stamina`
         updates actual PhysX joint stiffness, damping, and effort limits on the articulation.
       - If `curriculum.json` requests `evaluation_only`, runs `agent.evaluator.evaluate()`
         immediately and sets `agent._should_stop = True` so no rollout or policy update runs.
    2. On `after_train(agent)` or `SIGTERM`:
       - Sets `agent._should_stop = True` when `time.time() >= self.deadline` or `SIGTERM`
         is received, allowing the current epoch to save `last.ckpt` and exit cleanly.
    """

    def __init__(self, deadline: float):
        self.deadline = float(deadline)
        self.requested = False
        signal.signal(signal.SIGTERM, self._request_stop)

    def _request_stop(self, *_args) -> None:
        self.requested = True

    def after_train(self, agent) -> None:
        if self.requested or time.time() >= self.deadline:
            agent._should_stop = True

    def on_fit_start(self, agent) -> None:
        reference = torch.load(
            agent.root_dir / "last.ckpt", map_location="cpu", weights_only=False
        )
        actual = agent.get_state_dict({})

        for name in ("actor_optimizer", "critic_optimizer"):
            for pid, state in reference[name]["state"].items():
                for key, value in state.items():
                    other = actual[name]["state"][pid][key]
                    if isinstance(value, torch.Tensor):
                        assert torch.equal(value, other.cpu()), (name, pid, key)
                    else:
                        assert value == other

        for key, value in reference["model"].items():
            assert torch.equal(value, actual["model"][key].cpu()), key

        assert reference["epoch"] == agent.current_epoch
        assert reference["step_count"] == agent.step_count

        for key in ("adv_mean_ema", "adv_std_ema"):
            if key in reference:
                torch.testing.assert_close(
                    reference[key], actual[key].cpu(), rtol=0, atol=0
                )

        for key, value in reference.get("running_reward_norm", {}).items():
            torch.testing.assert_close(
                value, actual["running_reward_norm"][key].cpu(), rtol=0, atol=0
            )

        continuation_path = agent.root_dir / "continuation.json"
        migration = (
            json.loads(continuation_path.read_text())
            if continuation_path.exists()
            else {"migration": []}
        )
        parity = {}

        if migration.get("migration") and agent.current_epoch == migration["epoch"]:
            from protomotions.agents.ppo.model import PPOModel
            from protomotions.agents.utils.normalization import (
                materialize_lazy_running_stats_from_state_dict,
            )

            parent = Path(migration["parent"])
            cfg = torch.load(
                parent.parent / "resolved_configs.pt",
                map_location="cpu",
                weights_only=False,
            )["agent"].model
            cfg.actor.minibrain_checkpoint = None
            old_state = torch.load(parent, map_location="cpu", weights_only=False)[
                "model"
            ]
            old_model = PPOModel(cfg)
            materialize_lazy_running_stats_from_state_dict(old_model, old_state)
            old_model.materialize_from_state_dict(old_state)
            old_model.load_state_dict(old_state)
            old_model._actor._main_brain_last_layer_scaled = True
            old_model.eval()
            agent.eval()

            obs, _ = agent.env.reset()
            td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(obs))[:16]
            with torch.no_grad():
                old_out = old_model(td.cpu().clone())
                new_out = agent.model(td.clone())

            for key in ("mean_action", "value"):
                difference = (
                    (old_out[key] - new_out[key].cpu()).abs().max().item()
                )
                torch.testing.assert_close(
                    old_out[key], new_out[key].cpu(), rtol=2e-4, atol=2e-4
                )
                parity[key] = difference

            (agent.root_dir / "migration_parity.json").write_text(
                json.dumps(parity, indent=2)
            )

        (agent.root_dir / "runtime_resume_audit.json").write_text(
            json.dumps(
                {
                    "epoch": agent.current_epoch,
                    "step_count": agent.step_count,
                    "model_and_adam_equal": True,
                    "deadline_unix": self.deadline,
                    "migration_parity": parity,
                },
                indent=2,
            )
        )

        self.after_train(agent)

        curriculum_path = agent.root_dir / "curriculum.json"
        settings = (
            json.loads(curriculum_path.read_text())
            if curriculum_path.exists()
            else {}
        )

        if settings.get("validate_strength"):
            import warp as wp

            env = agent.env
            sim = agent.env.simulator
            previous = env._body_stamina.clone()
            ids = torch.tensor([0], device=agent.device)
            env.set_body_stamina(
                torch.full((1, 23), 0.9, device=agent.device), ids
            )
            nominal = sim._nominal_strength_properties[0]
            for key, factor in (
                ("joint_stiffness", 0.9),
                ("joint_damping", 0.9**0.5),
                ("joint_effort_limits", 0.9),
            ):
                value = getattr(sim._robots[0].data, key)
                value = (
                    value
                    if isinstance(value, torch.Tensor)
                    else wp.to_torch(value)
                )
                torch.testing.assert_close(value[0], nominal[key][0] * factor)
            env.set_body_stamina(previous)
            (agent.root_dir / "strength_validation.json").write_text(
                json.dumps({"engine_properties_verified": True})
            )

        if settings.get("evaluation_only"):
            if not agent._should_stop:
                agent.evaluator.evaluate()
                agent._should_stop = True
