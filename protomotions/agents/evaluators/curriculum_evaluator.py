"""Mimic evaluation with persistent, separately reported curriculum groups."""

from __future__ import annotations

import json
import time

import torch

from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator


class CurriculumEvaluator(MimicEvaluator):
    """Evaluates mimic tracking across named curriculum groups and maintains group sampling shares.

    Reads `<root_dir>/curriculum.json` to:
    1. Control perturbation mode during evaluation (`"healthy"` disables stamina/push
       randomization; `"training"` evaluates under active perturbations and records
       physical `push_count` and `opponent_contact_samples`).
    2. Compute per-group failure rates and tracking metrics (`gt_error`, `gr_error`,
       `max_joint_error`) for `regular`, `capture_train`, `capture_heldout`, `getups`,
       or `attacks`, appending a JSON line to `<root_dir>/evaluations.jsonl`.
    3. Re-normalize `motion_manager.motion_weights` after adaptive hard-mining updates
       so each configured group in `sampling_shares` (e.g., 90% regular + 10% capture_train,
       0% capture_heldout) retains its exact target probability mass.
    """

    def initialize_eval(self):
        self._opponent_contact_samples = 0
        self._opponent_max_force = 0.0
        self._push_count_start = getattr(
            self.env.simulator, "_push_count_total", 0
        )
        return super().initialize_eval()

    def _on_episode_step(self, env_ids, extras, actions) -> None:
        super()._on_episode_step(env_ids, extras, actions)
        if getattr(self.env.simulator.config, "opponent_contact_probes", False):
            import warp as wp

            for character in range(2):
                for body in (
                    "L_Hand",
                    "R_Hand",
                    "Chest",
                    "L_Ankle",
                    "R_Ankle",
                    "L_Toe",
                    "R_Toe",
                ):
                    sensor = self.env.simulator._scene[
                        f"opponent_probe_{character}_{body}"
                    ]
                    forces = sensor.data.force_matrix_w
                    if forces is None:
                        continue
                    forces = (
                        forces
                        if isinstance(forces, torch.Tensor)
                        else wp.to_torch(forces)
                    )
                    forces = forces[
                        torch.unique(env_ids // self.env.num_characters)
                    ]
                    magnitudes = forces.norm(dim=-1)
                    self._opponent_contact_samples += int(
                        (magnitudes > 1.0).sum()
                    )
                    self._opponent_max_force = max(
                        self._opponent_max_force, magnitudes.max().item()
                    )

    def _disable_perturbations(self) -> None:
        super()._disable_perturbations()
        self._saved_stamina_randomization = getattr(
            self.env.config, "randomize_body_stamina", False
        )
        stamina = getattr(self.env, "_body_stamina", None)
        self._saved_stamina = stamina.clone() if stamina is not None else None
        settings = json.loads(
            (self.agent.root_dir / "curriculum.json").read_text()
        )
        self._condition = settings.get("evaluation_condition", "healthy")
        if self._condition == "healthy":
            self.env.config.randomize_body_stamina = False
            return
        if self._condition == "training":
            self.env.simulator._push_enabled = self._saved_push_enabled
            return
        raise ValueError(f"Unknown evaluation condition: {self._condition}")

    def _restore_perturbations(self) -> None:
        super()._restore_perturbations()
        self.env.config.randomize_body_stamina = (
            self._saved_stamina_randomization
        )
        if self._saved_stamina is not None:
            self.env.set_body_stamina(self._saved_stamina)

    def process_eval_results(self):
        result = super().process_eval_results()
        path = self.agent.root_dir / "curriculum.json"
        settings = json.loads(path.read_text())
        report = {
            "epoch": self.agent.current_epoch,
            "time": time.time(),
            "condition": self._condition,
            "groups": {},
        }
        report.update(
            opponent_contact_samples=self._opponent_contact_samples,
            opponent_max_force=self._opponent_max_force,
            push_count=getattr(self.env.simulator, "_push_count_total", 0)
            - self._push_count_start,
        )
        if getattr(self.env.simulator.config, "opponent_contact_probes", False):
            report["opponent_probe_layout"] = (
                "hands_chest_ankles_toes_against_all_opponent_bodies"
            )

        for name, ids in settings.get("eval_groups", {}).items():
            ids = torch.tensor(ids, device=self.device, dtype=torch.long)
            ids = ids[self._eval_mask[ids]]
            if not len(ids):
                continue
            values = {
                "count": len(ids),
                "failure_rate": self._motion_failed[ids].float().mean().item(),
            }
            for metric, sums in self._component_value_sum.items():
                counts = self._component_step_count[metric][ids]
                valid = counts > 0
                values[metric] = (
                    (sums[ids][valid] / counts[valid]).mean().item()
                )
            report["groups"][name] = values

        shares = settings.get("sampling_shares", {})
        if shares:
            weights = self.motion_manager.motion_weights.clone()
            num_motions = max(weights.numel(), 1)
            for group, share in shares.items():
                ids = torch.tensor(
                    settings["eval_groups"][group],
                    device=self.device,
                    dtype=torch.long,
                )
                if not len(ids):
                    continue
                weights[ids] = (
                    weights[ids]
                    / weights[ids].sum().clamp_min(1e-12)
                    * (share * num_motions)
                )
            self.motion_manager.update_sampling_weights(weights)

        if self.fabric.global_rank == 0:
            with (self.agent.root_dir / "evaluations.jsonl").open("a") as f:
                f.write(json.dumps(report, allow_nan=False) + "\n")

        return result
