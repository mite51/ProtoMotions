"""Supervise bounded, state-preserving stages and deterministic evaluation gates.

Orchestrates a 12-hour multi-stage true-resume training regime:
1. Baseline evaluation (`panel.pt`, 108 clips across `regular`, `capture_train`,
   `capture_heldout`, and `getups`).
2. 3-iteration true-resume smoke test verifying Adam + reward normalizer state
   preservation before committing to long stages.
3. Curriculum stages (`captures` -> `normal` -> `stamina` -> `pushes` -> `opponent`
   -> `retention`), where:
   - Every stage transition uses `scripts.curriculum.continue_minibrain.prepare` so `train_agent.py`
     runs in true `RESUME` mode (preserving model weights, `RunningMeanStd` stats,
     both Adam optimizers, `running_reward_norm`, `adv_mean_ema`/`adv_std_ema`,
     and hard-mining `motion_weights`).
   - When `preserve_inputs` is `False` (default for fighting/perturbation training),
     entering `stamina`, `pushes`, or `opponent` losslessly extends the Main Brain
     and Critic first layer with `collision_primitives` (102-D) and `stamina_obs` (23-D)
     via zero-padded column concatenation, verified by `TrainingDeadline` (`migration_parity.json`).
   - Before `stamina`, `pushes`, and `opponent`, a physical validation pass verifies
     engine strength scaling (`strength_validation.json`), non-zero push counts
     (`pushes_validated.json`), and actual multi-character impact forces
     (`opponent_validated.json`).
   - After each stage, a deterministic evaluation gate checks `regular` and
     `capture_heldout` failure rates (<= baseline + 2%) and tracking errors
     (<= baseline * 1.05). If a stage fails the gate, the supervisor checks
     `score_based.ckpt`, runs a bounded 45-minute consolidation pass on `combined.pt`,
     and if still failing, rolls back to the last accepted checkpoint.
4. Final evaluation across healthy, stamina, pushes, and opponent conditions,
   followed by verified ONNX export (`deployment/export_minibrain_onnx.py`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.curriculum.continue_minibrain import prepare  # noqa: E402

RUN = Path(
    os.environ.get(
        "PROTOMOTIONS_CURRICULUM_RUN",
        str(ROOT / "results/overnight_v5"),
    )
).resolve()
JOB = (
    json.loads((RUN / "job.json").read_text())
    if (RUN / "job.json").exists()
    else {}
)
DEADLINE = float(JOB.get("deadline_unix", time.time() + 8 * 3600))
TRAINING_END = float(JOB.get("training_end_unix", DEADLINE - 2700))
STOP_WORK = float(JOB.get("stop_work_unix", DEADLINE - 600))


def stage_directory(label: str) -> Path:
    return ROOT / "results" / f"{RUN.name}_{label}"


def prepare_stage(parent: Path, directory: Path, settings: dict) -> Path:
    """Lock the requested MiniBrain version and observation contract, then prepare true-resume directory."""
    cfg = torch.load(
        parent.parent / "resolved_configs.pt",
        map_location="cpu",
        weights_only=False,
    )
    actor = cfg["agent"].model.actor
    if JOB.get("minibrain_feature_dim") is not None:
        assert (
            actor.minibrain_config.feature_dim == JOB["minibrain_feature_dim"]
        )
    if JOB.get("preserve_inputs"):
        assert not settings.get("extend_inputs")
        assert "collision_primitives" not in actor.in_keys
        assert "stamina_obs" not in actor.in_keys
        assert list(actor.in_keys) == JOB["actor_input_keys"]
        assert list(actor.mu_model.in_keys) == JOB["main_input_keys"]
        assert actor.freeze_minibrain
    return prepare(parent, directory, settings)


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def status(**fields) -> None:
    previous = (
        json.loads((RUN / "status.json").read_text())
        if (RUN / "status.json").exists()
        else {}
    )
    previous.update(
        fields, updated_at=time.time(), deadline_unix=DEADLINE
    )
    write_json(RUN / "status.json", previous)
    print(json.dumps(fields), flush=True)


def run_process(
    command: list[str],
    log_path: Path,
    end: float,
    audit_path: Path | None = None,
    startup_timeout: float = 180.0,
) -> int:
    if time.time() >= end:
        raise TimeoutError("No remaining allocation")
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        MPLCONFIGDIR="/tmp/protomotions-mpl",
        MUJOCO_GL="egl",
        PYTHONUNBUFFERED="1",
        PROTOMOTIONS_TRAINING_DEADLINE=str(end),
    )
    started_at = time.time()
    with log_path.open("w") as output:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        status(
            worker_pid=process.pid,
            worker_command=command,
            worker_deadline=end,
            log=str(log_path),
        )
        sent_stop = False
        while process.poll() is None:
            now = time.time()
            if (
                audit_path is not None
                and not audit_path.exists()
                and (now - started_at) >= startup_timeout
            ):
                output.write(
                    f"\n[supervisor] Startup timeout ({startup_timeout}s) waiting for {audit_path.name}; killing stuck Kit launch.\n"
                )
                output.flush()
                os.killpg(process.pid, signal.SIGKILL)
                break
            if now >= end and not sent_stop:
                os.killpg(process.pid, signal.SIGTERM)
                sent_stop = True
            if now >= min(end + 90, DEADLINE):
                os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(5)
        code = process.wait()
    status(worker_pid=None, worker_exit_code=code)
    return code


def launch(directory: Path, end: float, max_startup_retries: int = 3) -> dict:
    args = json.loads((directory / "config.yaml").read_text())
    audit_path = directory / "runtime_resume_audit.json"
    command = [
        sys.executable,
        "-m",
        "protomotions.train_agent",
        "--robot-name",
        "smpl",
        "--simulator",
        "isaaclab",
        "--headless",
        "true",
        "--experiment-name",
        directory.name,
        "--experiment-path",
        args["experiment_path"],
        "--num-envs",
        str(args["num_envs"]),
        "--batch-size",
        str(args["batch_size"]),
        "--motion-file",
        args["motion_file"],
    ]
    code = -1
    for attempt in range(1, max_startup_retries + 1):
        audit_path.unlink(missing_ok=True)
        launched_at = time.time()
        code = run_process(
            command,
            RUN / f"{directory.name}.log",
            end,
            audit_path=audit_path,
            startup_timeout=180.0,
        )
        if audit_path.exists():
            break
        status(
            startup_retry=attempt,
            stage_directory=str(directory),
            last_exit_code=code,
        )
        time.sleep(3)
    if not audit_path.exists():
        raise RuntimeError(
            f"Runtime continuation audit missing after {max_startup_retries} attempts: {directory} (exit {code})"
        )
    if (directory / "last.ckpt").stat().st_mtime < launched_at:
        raise RuntimeError(
            f"Worker did not save a fresh checkpoint: {directory}"
        )
    state = torch.load(
        directory / "last.ckpt", map_location="cpu", weights_only=False
    )
    if (
        "actor_optimizer" not in state
        or "critic_optimizer" not in state
    ):
        raise RuntimeError("Incomplete checkpoint")
    return state


def map_groups(info: dict, panel: bool) -> dict[str, list[int]]:
    total_motions = (
        info["original_motion_count"]
        + info.get("capture_motion_count", 24)
        + info.get("motionbricks_motion_count", 0)
    )
    ids = info["panel_ids"] if panel else list(range(total_motions))
    mapping = {old: new for new, old in enumerate(ids)}
    return {
        k: [mapping[i] for i in v if i in mapping]
        for k, v in info["eval_groups"].items()
    }


def sampler_weights(
    parent: Path,
    info: dict,
    cap_fraction: float,
    mb_fraction: float = 0.0,
    panel: bool = False,
    regular_only: bool = False,
) -> list[float]:
    def identity(path: str) -> str:
        return "/".join(path.replace("\\", "/").split("/")[-3:])

    old = {}
    ancestor = parent
    visited = set()
    lineage = []
    while ancestor.parent not in visited:
        visited.add(ancestor.parent)
        rcfg_path = ancestor.parent / "resolved_configs.pt"
        if not rcfg_path.exists():
            break
        acfg = torch.load(
            rcfg_path,
            map_location="cpu",
            weights_only=False,
        )
        afile = acfg["motion_lib"].motion_file
        if Path(afile).exists():
            alib = torch.load(
                afile, map_location="cpu", weights_only=False, mmap=True
            )
            aside = ancestor.parent / f"env_{Path(afile).name}.ckpt"
            aw = (
                torch.load(aside, map_location="cpu", weights_only=False)[
                    "motion_manager"
                ]["motion_weights"]
                if aside.exists()
                else alib["motion_weights"]
            )
            lineage.append(
                {
                    identity(p): float(w)
                    for p, w in zip(alib["motion_files"], aw)
                }
            )
        meta = ancestor.parent / "continuation.json"
        if not meta.exists():
            break
        ancestor = Path(json.loads(meta.read_text())["parent"])

    for mapping in reversed(lineage):
        old.update(mapping)

    destination = RUN / ("panel.pt" if panel else "combined.pt")
    target = torch.load(
        destination, map_location="cpu", weights_only=False, mmap=True
    )
    weights = torch.tensor(
        [old.get(identity(p), 1.0) for p in target["motion_files"]]
    )
    groups = map_groups(info, panel)
    getup_ids = groups.get("getups", [])
    if getup_ids:
        weights[getup_ids] = torch.clamp(weights[getup_ids], min=5.0)
    if regular_only:
        weights = weights[: info["original_motion_count"]]
        n_reg = max(len(weights), 1)
        return (weights / weights.sum().clamp_min(1e-12) * n_reg).tolist()

    n_total = max(len(weights), 1)
    has_mb = bool(groups.get("motionbricks_train"))
    actual_mb = mb_fraction if has_mb else 0.0
    reg_share = max(0.0, 1.0 - cap_fraction - actual_mb)
    shares = [
        ("regular", reg_share),
        ("capture_train", cap_fraction),
        ("capture_heldout", 0.0),
    ]
    if has_mb:
        shares.extend(
            [
                ("motionbricks_train", actual_mb),
                ("motionbricks_heldout", 0.0),
            ]
        )
    for name, share in shares:
        ids = groups.get(name, [])
        if ids:
            weights[ids] = (
                weights[ids]
                / weights[ids].sum().clamp_min(1e-12)
                * (share * n_total)
            )
    return weights.tolist()


def settings_for(
    parent: Path,
    info: dict,
    stage: str,
    panel: bool = False,
    evaluate: bool = False,
) -> dict:
    # Keep combined.pt active across captures, normal, stamina, pushes, and retention during training
    # so generated MotionBricks motions are trained under healthy, strength, and push conditions.
    use_combined = (not evaluate and stage in ("captures", "normal", "stamina", "pushes", "retention")) or (
        stage in ("baseline", "healthy_eval")
    )
    cap_fraction = 0.10 if stage == "captures" else 0.05
    has_mb = bool(info["eval_groups"].get("motionbricks_train"))
    mb_fraction = (0.25 if stage == "captures" else 0.15) if has_mb else 0.0
    groups = map_groups(info, panel)
    motion_file = (
        str(RUN / ("panel.pt" if panel else "combined.pt"))
        if use_combined
        else info["source_motion_file"]
    )
    if not use_combined:
        groups = {
            "regular": list(range(info["original_motion_count"])),
            "getups": info["eval_groups"]["getups"],
        }

    excluded_ids = list(groups.get("capture_heldout", [])) + list(
        groups.get("motionbricks_heldout", [])
    )

    settings = {
        "stage": stage,
        "evaluation_only": evaluate,
        "evaluation_condition": "healthy",
        "eval_groups": groups,
        "push": None,
        "config_updates": {
            "motion_lib": {"motion_file": motion_file},
            "simulator": {
                "num_envs": 128 if panel else 4096,
                "num_characters": 1,
                "opponent_contact_probes": False,
            },
            "agent": {"batch_size": 512 if panel else 16384},
            "env": {
                "captured_reset_manifest": (
                    info["capture_manifest"] if use_combined else None
                ),
                "ref_respawn_offset": 0.0 if use_combined else 0.05,
                "character_fixed_reference_offsets": False,
                "motion_manager._target_": (
                    "protomotions.envs.motion_manager.mimic_motion_manager.MimicMotionManager"
                ),
                "motion_manager.init_start_prob": 0.2,
                "motion_manager.exclude_motion_ids": (
                    excluded_ids if excluded_ids else None
                ),
                "randomize_body_stamina": False,
                "body_stamina_probability": 0.5,
            },
        },
        "motion_weights": sampler_weights(
            parent,
            info,
            cap_fraction,
            mb_fraction,
            panel,
            regular_only=not use_combined,
        ),
    }

    if use_combined:
        shares = {
            "regular": max(0.0, 1.0 - cap_fraction - mb_fraction),
            "capture_train": cap_fraction,
            "capture_heldout": 0.0,
        }
        if has_mb:
            shares["motionbricks_train"] = mb_fraction
            shares["motionbricks_heldout"] = 0.0
        settings["sampling_shares"] = shares

    if stage in ("stamina", "pushes", "opponent") and not JOB.get(
        "preserve_inputs", False
    ):
        settings["extend_inputs"] = True

    if stage == "stamina":
        settings["config_updates"]["env"].update(
            randomize_body_stamina=True,
            body_stamina_range=[0.9, 1.0],
        )

    if stage == "pushes":
        settings["push"] = {
            "push_interval_range": [1.0, 3.0],
            "max_linear_velocity": [0.25, 0.25, 0.0],
            "episode_probability": 0.5,
        }

    if stage == "opponent":
        settings["config_updates"]["simulator"].update(
            num_envs=2048,
            num_characters=2,
            character_spawn_radius=0.65,
            opponent_contact_probes=True,
        )
        settings["config_updates"]["env"].update(
            character_spawn_radius=0.65,
            character_min_spawn_separation=0.7,
            character_spawn_radius_variance=0.1,
            character_interaction_target_radius=0.1,
            character_fixed_reference_offsets=True,
        )
        settings["config_updates"]["env"]["motion_manager._target_"] = (
            "protomotions.envs.motion_manager.paired_attack_motion_manager.PairedAttackMotionManager"
        )
        settings["config_updates"]["env"][
            "motion_manager.init_start_prob"
        ] = 1.0
        settings["config_updates"]["motion_lib"]["motion_file"] = str(
            RUN / "attacks.pt"
        )
        attack_info = json.loads((RUN / "attacks.json").read_text())
        settings["motion_weights"] = [
            1.0 / len(attack_info["source_ids"])
        ] * len(attack_info["source_ids"])
        settings["eval_groups"] = {
            "attacks": list(range(len(attack_info["source_ids"])))
        }
        settings["evaluation_condition"] = "training"

    return settings


def evaluate(parent: Path, info: dict, label: str) -> dict:
    directory = stage_directory(f"eval_{label}")
    settings = settings_for(
        parent, info, "healthy_eval", panel=True, evaluate=True
    )
    prepare_stage(parent, directory, settings)
    status(
        phase="evaluation",
        stage=label,
        stage_directory=str(directory),
    )
    launch(directory, min(time.time() + 900, STOP_WORK))
    lines = (directory / "evaluations.jsonl").read_text().splitlines()
    for p in ("last.ckpt", "score_based.ckpt", f"env_{Path(settings['config_updates']['motion_lib']['motion_file']).name}.ckpt"):
        (directory / p).unlink(missing_ok=True)
    return json.loads(lines[-1])


def evaluate_condition(
    parent: Path, info: dict, condition: str, label: str | None = None
) -> dict:
    directory = stage_directory(label or f"final_{condition}")
    settings = settings_for(parent, info, condition, evaluate=True)
    settings["config_updates"]["simulator"]["num_envs"] = 128
    settings["config_updates"]["agent"]["batch_size"] = 512
    settings["evaluation_condition"] = "training"
    if condition != "opponent":
        settings["config_updates"]["motion_lib"]["motion_file"] = str(
            RUN / "regular_panel.pt"
        )
        settings["eval_groups"] = {
            "regular": list(range(len(info["regular_panel"])))
        }
        settings["motion_weights"] = [
            1.0 / len(info["regular_panel"])
        ] * len(info["regular_panel"])
    if condition == "stamina":
        settings["config_updates"]["env"]["body_stamina_probability"] = 1.0
        settings["validate_strength"] = True
    if condition == "pushes":
        settings["push"]["episode_probability"] = 1.0
    prepare_stage(parent, directory, settings)
    status(phase="evaluation", stage=f"final_{condition}")
    launch(directory, min(time.time() + 600, STOP_WORK))
    result = json.loads(
        (directory / "evaluations.jsonl").read_text().splitlines()[-1]
    )
    for p in ("last.ckpt", "score_based.ckpt", f"env_{Path(settings['config_updates']['motion_lib']['motion_file']).name}.ckpt"):
        (directory / p).unlink(missing_ok=True)
    return result


def validate_condition(parent: Path, info: dict, condition: str) -> None:
    """Check the actual simulator condition before enabling its training stage."""
    report = evaluate_condition(
        parent, info, condition, f"validate_{condition}"
    )
    if condition == "stamina":
        check = (
            stage_directory(f"validate_{condition}")
            / "strength_validation.json"
        )
        assert json.loads(check.read_text())["engine_properties_verified"]
    elif condition == "pushes":
        assert report["push_count"] > 0, "No physical pushes were applied"
    elif condition == "opponent":
        assert (
            report["opponent_contact_samples"] > 0
        ), "No physical opponent contact was measured"
    write_json(
        RUN / f"{condition}_validated.json",
        {
            "checkpoint": str(parent),
            "report": report,
            "validated_at": time.time(),
            "preserve_inputs": JOB.get("preserve_inputs", False),
        },
    )


def export_accepted(parent: Path) -> None:
    status(phase="exporting", accepted_checkpoint=str(parent))
    code = run_process(
        [
            sys.executable,
            "deployment/export_minibrain_onnx.py",
            "--checkpoint",
            str(parent),
            "--output",
            str(RUN / "export"),
        ],
        RUN / "export.log",
        STOP_WORK,
    )
    status(export_exit_code=code)
    if code != 0:
        raise RuntimeError(
            "Final ONNX export failed; full checkpoint retained"
        )
    if JOB.get("preserve_inputs") or JOB.get("expected_onnx_input_names"):
        import onnx
        import yaml

        graph = onnx.load(
            str(RUN / "export/unified_pipeline.onnx"),
            load_external_data=False,
        )
        actual = [value.name for value in graph.graph.input]
        expected_names = JOB.get("expected_onnx_input_names") or JOB.get(
            "onnx_input_names"
        )
        if expected_names is not None:
            assert actual == expected_names, actual
        config = yaml.safe_load(
            (RUN / "export/unified_pipeline.yaml").read_text()
        )
        if JOB.get("minibrain_feature_dim") is not None:
            assert (
                config["metadata"]["minibrain_feature_dim"]
                == JOB["minibrain_feature_dim"]
            )
        write_json(
            RUN / "export/input_contract_verified.json",
            {
                "verified": True,
                "input_names": actual,
                "minibrain_feature_dim": JOB.get("minibrain_feature_dim"),
            },
        )


def gate(baseline: dict, candidate: dict) -> list[str]:
    reasons = []
    for group in ("regular", "capture_heldout"):
        base, new = baseline["groups"][group], candidate["groups"][group]
        if new["failure_rate"] > base["failure_rate"] + 0.02:
            reasons.append(f"{group} failure rate")
        for metric in ("gt_error", "gr_error"):
            if new[metric] > max(base[metric] * 1.05, base[metric] + 1e-5):
                reasons.append(f"{group} {metric}")
    return reasons


def finalize_existing() -> None:
    """Recover interrupted final evaluations without ever starting training."""
    saved = json.loads((RUN / "status.json").read_text())
    parent = Path(saved["accepted_checkpoint"])
    baseline = json.loads((RUN / "baseline.json").read_text())
    info = json.loads((RUN / "dataset.json").read_text())
    history = json.loads((RUN / "history.json").read_text())
    status(
        phase="finalizing",
        supervisor_pid=os.getpid(),
        worker_pid=None,
        error=None,
    )
    candidate = stage_directory("retention") / "last.ckpt"
    if candidate.exists():
        report = evaluate(candidate, info, "retention_retry")
        reasons = gate(baseline, report)
        history.append(
            {
                "stage": "retention",
                "checkpoint": str(candidate),
                "report": report,
                "gate_failures": reasons,
            }
        )
        write_json(RUN / "history.json", history)
        if not reasons:
            parent = candidate
        status(accepted_checkpoint=str(parent), gate_failures=reasons)
        final = (
            report
            if not reasons
            else evaluate(parent, info, "final_retry")
        )
    else:
        final = evaluate(parent, info, "final_retry")

    conditions, errors = {}, {}
    for condition in ("stamina", "pushes", "opponent"):
        if time.time() >= STOP_WORK - 300:
            errors[condition] = "Evaluation budget exhausted"
            continue
        try:
            conditions[condition] = evaluate_condition(
                parent, info, condition
            )
        except Exception:
            errors[condition] = traceback.format_exc()

    write_json(
        RUN / "final.json",
        {
            "checkpoint": str(parent),
            "evaluation": final,
            "condition_evaluations": conditions,
            "condition_errors": errors,
            "history": history,
        },
    )
    if time.time() < STOP_WORK - 60:
        export_accepted(parent)
    status(
        phase="complete",
        accepted_checkpoint=str(parent),
        worker_pid=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Resume final evaluation only; never train",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["captures", "normal", "stamina", "pushes", "opponent"],
    )
    args = parser.parse_args()
    if args.finalize:
        finalize_existing()
        return

    parent = args.source.resolve()
    info = json.loads((RUN / "dataset.json").read_text())
    status(
        phase="starting",
        supervisor_pid=os.getpid(),
        source=str(parent),
        accepted_checkpoint=str(parent),
    )

    if (RUN / "baseline.json").exists():
        baseline = json.loads((RUN / "baseline.json").read_text())
    else:
        baseline = evaluate(parent, info, "baseline")
        write_json(RUN / "baseline.json", baseline)

    if JOB.get("startup_smoke", False):
        directory = stage_directory("smoke")
        if directory.exists():
            import shutil

            shutil.rmtree(directory)
        settings = settings_for(parent, info, "captures", panel=True)
        initial = torch.load(
            parent, map_location="cpu", weights_only=False
        )
        settings["max_iterations"] = initial["epoch"] + 3
        start_epoch = initial["epoch"]
        del initial
        prepare_stage(parent, directory, settings)
        status(
            phase="validating_training",
            stage="smoke",
            stage_directory=str(directory),
        )
        state = launch(directory, min(time.time() + 900, TRAINING_END))
        if state["epoch"] <= start_epoch + 1:
            raise RuntimeError(
                "Startup smoke test did not perform a policy update"
            )
        del state
        parent = directory / "last.ckpt"
        status(
            phase="training_validated", accepted_checkpoint=str(parent)
        )

    durations = JOB.get(
        "stage_durations_hours",
        {
            "captures": 2.5,
            "normal": 1.5,
            "stamina": 2.0,
            "pushes": 1.5,
            "opponent": 1.5,
        },
    )
    history = []

    for stage in args.stages:
        if time.time() >= TRAINING_END - 600:
            break
        if (
            stage in ("stamina", "pushes", "opponent")
            and not (RUN / f"{stage}_validated.json").exists()
        ):
            try:
                status(phase="validating", stage=stage)
                validate_condition(parent, info, stage)
            except Exception:
                status(
                    phase="stage_deferred",
                    stage=stage,
                    reason=traceback.format_exc(),
                )
                break

        directory = stage_directory(stage)
        settings = settings_for(parent, info, stage)
        prepare_stage(parent, directory, settings)
        status(
            phase="training",
            stage=stage,
            stage_directory=str(directory),
        )
        start_epoch = json.loads(
            (directory / "continuation.json").read_text()
        )["epoch"]
        state = launch(
            directory,
            min(
                time.time() + float(durations[stage]) * 3600,
                TRAINING_END,
            ),
        )
        if state["epoch"] <= start_epoch + 1:
            raise RuntimeError(
                f"Stage {stage} did not perform a policy update"
            )
        candidate = directory / "last.ckpt"
        report = evaluate(candidate, info, stage)
        reasons = gate(baseline, report)

        if (
            reasons
            and (directory / "score_based.ckpt").exists()
            and time.time() < TRAINING_END - 900
        ):
            alternative = directory / "score_based.ckpt"
            alternate_report = evaluate(
                alternative, info, f"{stage}_score"
            )
            if not gate(baseline, alternate_report):
                candidate, report, reasons = (
                    alternative,
                    alternate_report,
                    [],
                )

        if reasons and time.time() < TRAINING_END - 3600:
            recovery = stage_directory(f"{stage}_recovery")
            prepare_stage(
                candidate,
                recovery,
                settings_for(candidate, info, "normal"),
            )
            status(
                phase="consolidating",
                stage=stage,
                gate_failures=reasons,
            )
            launch(recovery, min(time.time() + 2700, TRAINING_END))
            recovered = evaluate(
                recovery / "last.ckpt", info, f"{stage}_recovery"
            )
            if not gate(baseline, recovered):
                candidate, report, reasons = (
                    recovery / "last.ckpt",
                    recovered,
                    [],
                )

        history.append(
            {
                "stage": stage,
                "checkpoint": str(candidate),
                "report": report,
                "gate_failures": reasons,
            }
        )
        write_json(RUN / "history.json", history)

        if reasons:
            status(
                phase="stage_rejected",
                stage=stage,
                gate_failures=reasons,
                accepted_checkpoint=str(parent),
            )
            break
        parent = candidate
        status(
            accepted_checkpoint=str(parent),
            phase="stage_accepted",
            stage=stage,
        )

    if time.time() < TRAINING_END - 1800:
        retention = stage_directory("retention")
        prepare_stage(
            parent, retention, settings_for(parent, info, "normal")
        )
        status(
            phase="training",
            stage="retention",
            stage_directory=str(retention),
        )
        launch(retention, TRAINING_END)
        report = evaluate(retention / "last.ckpt", info, "retention")
        reasons = gate(baseline, report)
        history.append(
            {
                "stage": "retention",
                "checkpoint": str(retention / "last.ckpt"),
                "report": report,
                "gate_failures": reasons,
            }
        )
        write_json(RUN / "history.json", history)
        if not reasons:
            parent = retention / "last.ckpt"
            status(accepted_checkpoint=str(parent))

    final = (
        evaluate(parent, info, "final")
        if time.time() < STOP_WORK - 600
        else None
    )
    conditions = {}
    for condition in ("stamina", "pushes", "opponent"):
        if (
            time.time() < STOP_WORK - 900
            and (RUN / f"{condition}_validated.json").exists()
        ):
            try:
                conditions[condition] = evaluate_condition(
                    parent, info, condition
                )
            except Exception:
                conditions[condition] = {
                    "error": traceback.format_exc()
                }

    write_json(
        RUN / "final.json",
        {
            "checkpoint": str(parent),
            "evaluation": final,
            "condition_evaluations": conditions,
            "history": history,
        },
    )
    if time.time() < STOP_WORK - 300:
        export_accepted(parent)
    status(
        phase="complete",
        accepted_checkpoint=str(parent),
        worker_pid=None,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        status(phase="needs_attention", error=traceback.format_exc())
        raise
