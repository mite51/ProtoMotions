"""Create a new, fully resumable MiniBrain stage without resetting Adam state.

Run with the training environment. Inputs are trusted local torch checkpoints.
The original run is never modified. The output is consumed by ordinary RESUME.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import torch


def sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8388608), b""):
            h.update(block)
    return h.hexdigest()


def extend_inputs(configs: dict, checkpoint: dict) -> list[dict]:
    """Append `collision_primitives` (102-D) and `stamina_obs` (23-D), preserving all existing column positions and Adam steps.

    Note on `HierarchicalPPOActor`:
    `MLPWithConcat` concatenates `tensordict[k]` in the exact order of `net_config.in_keys`.
    In the base checkpoint, `actor.mu_model.in_keys` is:
        `['max_coords_obs', 'mimic_target_poses', 'previous_actions', 'joint_load_obs', 'minibrain_base_cmd']`
    Appending `['collision_primitives', 'stamina_obs']` to the end of `mu_model.in_keys`
    (and `critic.in_keys`) places their `102 + 23 = 125` columns at the exact right-hand
    tail of `mlp.0.weight`, `exp_avg`, `exp_avg_sq`, and `norm.running_obs_norm.{mean,var}`.
    Because the appended `mlp.0.weight` columns are zero-initialized, the policy and critic
    outputs on any input are bit-for-bit identical before the first gradient step, while
    existing Adam first/second moments and step counts remain 100% intact.
    """
    agent = configs["agent"]
    additions = [("collision_primitives", 102), ("stamina_obs", 23)]
    actor = agent.model.actor

    if any(k in actor.mu_model.in_keys for k, _ in additions):
        if not all(k in actor.mu_model.in_keys for k, _ in additions):
            raise ValueError("Partially extended architecture is unsupported")
        return []

    if not actor.freeze_minibrain or actor.learnable_std:
        raise ValueError("Migration requires frozen MiniBrain and fixed logstd")

    changes = []
    for prefix, opt_key, net_config in (
        ("_actor.mu", "actor_optimizer", actor.mu_model),
        ("_critic", "critic_optimizer", agent.model.critic),
    ):
        key = prefix + ".mlp.0.weight"
        old = checkpoint["model"][key]
        width = sum(n for _, n in additions)
        names = [
            k
            for k in checkpoint["model"]
            if k.startswith(prefix + ".mlp.")
        ]
        opt = checkpoint[opt_key]
        ids = [
            i
            for g in opt["param_groups"]
            for i in g["params"]
            if i in opt["state"]
        ]
        if len(ids) != len(names) or names[0] != key:
            raise ValueError(f"Unexpected optimizer parameter layout: {prefix}")
        for name, pid in zip(names, ids):
            if opt["state"][pid]["exp_avg"].shape != checkpoint["model"][name].shape:
                raise ValueError(f"Optimizer shape mismatch: {name}")

        checkpoint["model"][key] = torch.cat(
            [old, old.new_zeros(old.shape[0], width)], dim=1
        )
        for moment in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if moment in opt["state"][ids[0]]:
                value = opt["state"][ids[0]][moment]
                opt["state"][ids[0]][moment] = torch.cat(
                    [value, value.new_zeros(value.shape[0], width)], dim=1
                )

        norm = prefix + ".norm.running_obs_norm."
        mean = checkpoint["model"][norm + "mean"]
        var = checkpoint["model"][norm + "var"]
        checkpoint["model"][norm + "mean"] = torch.cat(
            [mean, mean.new_zeros(102), mean.new_ones(23)]
        )
        checkpoint["model"][norm + "var"] = torch.cat(
            [var, var.new_ones(width)]
        )
        net_config.in_keys = list(net_config.in_keys) + [
            k for k, _ in additions
        ]
        changes.append(
            {
                "parameter": key,
                "old_width": old.shape[1],
                "new_width": old.shape[1] + width,
            }
        )

    actor.in_keys = list(actor.in_keys) + [k for k, _ in additions]
    agent.model.in_keys = list(agent.model.in_keys) + [
        k for k, _ in additions
    ]
    return changes


def assert_preserved(parent: dict, child: dict, changes: list[dict]) -> None:
    """Fail closed if anything outside the declared migration was changed."""
    expanded = {item["parameter"] for item in changes}
    for key, value in parent["model"].items():
        other = child["model"][key]
        if key in expanded:
            other = other[:, : value.shape[1]]
        elif other.shape != value.shape and (
            key.endswith(".mean") or key.endswith(".var")
        ):
            other = other[: value.shape[0]]
        if not torch.equal(value, other):
            raise AssertionError(f"Model state changed: {key}")

    for name in ("actor_optimizer", "critic_optimizer"):
        a, b = parent[name], child[name]
        assert a["param_groups"] == b["param_groups"]
        assert a["state"].keys() == b["state"].keys()
        for pid, state in a["state"].items():
            for key, value in state.items():
                other = b["state"][pid][key]
                if isinstance(value, torch.Tensor):
                    if value.shape != other.shape:
                        other = other[:, : value.shape[1]]
                    assert torch.equal(value, other), (name, pid, key)
                else:
                    assert value == other

    for key in ("epoch", "step_count", "adv_mean_ema", "adv_std_ema"):
        if key in parent:
            assert parent[key] == child[key], key

    for key, value in parent.get("running_reward_norm", {}).items():
        assert torch.equal(value, child["running_reward_norm"][key]), key


def prepare(parent_path: Path, output: Path, settings: dict) -> Path:
    """Prepare a new stage directory for true-resume (`RESUME` mode in `train_agent.py`)."""
    parent_path, output = Path(parent_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)

    source = parent_path.parent
    configs = torch.load(
        source / "resolved_configs.pt", map_location="cpu", weights_only=False
    )
    original = torch.load(parent_path, map_location="cpu", weights_only=False)
    state = copy.deepcopy(original)

    changes = (
        extend_inputs(configs, state) if settings.get("extend_inputs") else []
    )
    configs["agent"].model.actor.minibrain_checkpoint = None
    old_motion = configs["motion_lib"].motion_file

    for section, updates in settings.get("config_updates", {}).items():
        for dotted, value in updates.items():
            target = configs[section]
            parts = dotted.split(".")
            for part in parts[:-1]:
                target = getattr(target, part)
            if not hasattr(target, parts[-1]):
                raise ValueError(f"Unknown setting {section}.{dotted}")
            setattr(target, parts[-1], value)

    configs["simulator"].experiment_name = output.name
    if settings.get("sync_robot_control_limits", True):
        from protomotions.robot_configs.smpl import SmplRobotConfig

        fresh_smpl = SmplRobotConfig()
        for j_name, c_info in configs["robot"].control.control_info.items():
            if j_name in fresh_smpl.control.control_info:
                c_info.effort_limit = fresh_smpl.control.control_info[
                    j_name
                ].effort_limit
                c_info.velocity_limit = fresh_smpl.control.control_info[
                    j_name
                ].velocity_limit
        if (
            configs["env"].action_config is not None
            and "effort_limit" in configs["env"].action_config
        ):
            configs["env"].action_config["effort_limit"] = torch.tensor(
                [
                    float(
                        configs["robot"]
                        .control.control_info[j]
                        .effort_limit
                    )
                    for j in configs["robot"].kinematic_info.dof_names
                ],
                dtype=torch.float32,
            )
    if (
        "gr_rew" in configs["env"].reward_components
        and settings.get("sharpen_gr_rew", True)
    ):
        configs["env"].reward_components["gr_rew"].static_params[
            "coefficient"
        ] = -10.0
    if "push" in settings:
        from protomotions.simulator.base_simulator.config import (
            DomainRandomizationConfig,
            PushDomainRandomizationConfig,
        )

        configs["simulator"].domain_randomization = (
            DomainRandomizationConfig(
                push=PushDomainRandomizationConfig(**settings["push"])
            )
            if settings["push"]
            else None
        )

    configs["agent"].training_max_iterations = settings.get(
        "max_iterations", state["epoch"] + 100000
    )
    configs["agent"].training_max_steps = 10000000000000
    configs["agent"].save_epoch_checkpoint_every = None
    configs["agent"].save_last_checkpoint_every = 50
    configs["agent"].evaluator.save_predicted_motion_lib_every = None
    configs["agent"].evaluator._target_ = (
        "protomotions.agents.evaluators.curriculum_evaluator.CurriculumEvaluator"
    )
    configs["agent"].edge_case_collector_config.enabled = False

    state["best_evaluated_score"] = None
    assert_preserved(original, state, changes)

    args = json.loads((source / "config.yaml").read_text())
    args.update(
        experiment_name=output.name,
        checkpoint=str(parent_path),
        motion_file=configs["motion_lib"].motion_file,
        num_envs=configs["simulator"].num_envs,
        batch_size=configs["agent"].batch_size,
        training_max_steps=configs["agent"].training_max_steps,
        training_max_iterations=configs["agent"].training_max_iterations,
        overrides=[],
        use_wandb=False,
    )

    output.mkdir(parents=True)
    torch.save(state, output / "last.ckpt")
    torch.save(configs, output / "resolved_configs.pt")

    inference = copy.deepcopy(configs)
    inference["env"].termination_components = {}
    inference["env"].max_episode_length = 1000000
    inference["env"].motion_manager.init_start_prob = 1.0
    torch.save(inference, output / "resolved_configs_inference.pt")

    (output / "config.yaml").write_text(json.dumps(args, indent=2))
    shutil.copyfile(
        source / "experiment_config.py", output / "experiment_config.py"
    )
    (output / "curriculum.json").write_text(json.dumps(settings, indent=2))

    if "motion_weights" in settings:
        weights = torch.tensor(
            settings["motion_weights"], dtype=torch.float32
        )
        task = Path(configs["motion_lib"].motion_file).name
        torch.save(
            {
                "motion_manager": {
                    "motion_file_name": configs["motion_lib"].motion_file,
                    "motion_weights": weights,
                }
            },
            output / f"env_{task}.ckpt",
        )
    elif old_motion == configs["motion_lib"].motion_file:
        sidecar = source / f"env_{Path(old_motion).name}.ckpt"
        if sidecar.exists():
            shutil.copyfile(sidecar, output / sidecar.name)

    (output / "continuation.json").write_text(
        json.dumps(
            {
                "parent": str(parent_path),
                "parent_sha256": sha256(parent_path),
                "epoch": state["epoch"],
                "step_count": state["step_count"],
                "migration": changes,
                "optimizer_preservation_verified": True,
                "reset_fields": ["best_evaluated_score"],
                "sampler": (
                    "explicit mapped weights"
                    if "motion_weights" in settings
                    else "same-library sidecar or new-library initialization"
                ),
            },
            indent=2,
        )
    )

    assert_preserved(
        original,
        torch.load(
            output / "last.ckpt", map_location="cpu", weights_only=False
        ),
        changes,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    print(
        prepare(
            args.parent, args.output, json.loads(args.settings.read_text())
        )
    )
