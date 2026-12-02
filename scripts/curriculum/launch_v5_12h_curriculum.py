"""Launch or prepare a 12-hour Mini-Brain v5 true-resume curriculum run.

This script provides a clean, repeatable CLI to:
1. Initialize the run directory (default: `results/overnight_<YYYYMMDD>_v5`).
2. Package `/home/jwylie/Dev/ProtomotionsAnimData/UnityCapture/MotionBricksMovement`
   into `combined.pt`, `panel.pt`, `regular_panel.pt`, and `dataset.json` via
   `scripts.curriculum.prepare_overnight_captures`.
3. Build the 24 opposite-facing strike pairs (`attacks.pt`, `attacks.json`) via
   `scripts.curriculum.prepare_paired_attacks`.
4. Verify source ONNX export parity (`source_export/`) and write `job.json` +
   `OPERATOR.md`.
5. Optionally launch the background supervisor (`scripts.curriculum.run_overnight_curriculum`)
   and independent hard-stop watchdog (`scripts.curriculum.overnight_watchdog`) under
   `systemd-inhibit` so the machine does not sleep during the 12-hour run.

Usage:
    # Prepare and verify all datasets, configs, and source ONNX export without starting training:
    /home/jwylie/anaconda3/envs/protomotion_isaaclab_12/bin/python scripts/curriculum/launch_v5_12h_curriculum.py --prepare-only

    # Prepare and launch the 12-hour supervised curriculum in the background:
    /home/jwylie/anaconda3/envs/protomotion_isaaclab_12/bin/python scripts/curriculum/launch_v5_12h_curriculum.py --launch
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.curriculum.continue_minibrain import sha256  # noqa: E402

DEFAULT_SOURCE = (
    ROOT / "results/overnight_20261129_v5_2000nm_retention/last.ckpt"
)
EXTENDED_ONNX_INPUT_NAMES = [
    "body_stamina",
    "collision_primitives_damage",
    "collision_primitives_extent_z",
    "collision_primitives_lin_vel",
    "collision_primitives_mass",
    "collision_primitives_pos",
    "collision_primitives_radius",
    "collision_primitives_rot",
    "collision_primitives_shape",
    "collision_primitives_valid",
    "current_dof_pos",
    "current_dof_vel",
    "current_rigid_body_ang_vel",
    "current_rigid_body_pos",
    "current_rigid_body_rot",
    "current_rigid_body_vel",
    "ground_heights",
    "historical_actions",
    "mimic_future_ang_vel",
    "mimic_future_dof_pos",
    "mimic_future_dof_vel",
    "mimic_future_pos",
    "mimic_future_rot",
    "mimic_future_vel",
]


def write_operator_doc(
    run_dir: Path,
    source: Path,
    start_unix: float,
    deadline_unix: float,
    hours: float,
    preserve_inputs: bool,
) -> None:
    tz = ZoneInfo("America/Vancouver")
    start_dt = datetime.fromtimestamp(start_unix, tz=tz)
    train_end_dt = datetime.fromtimestamp(deadline_unix - 3600, tz=tz)
    stop_work_dt = datetime.fromtimestamp(deadline_unix - 900, tz=tz)
    deadline_dt = datetime.fromtimestamp(deadline_unix, tz=tz)

    doc = f"""# Mini-Brain v5 {hours:g}-Hour True-Resume Curriculum ({run_dir.name})

## Overview & Source Checkpoint
- **Source Checkpoint:** `{source.relative_to(ROOT)}` (Mini-Brain v5 support-blended inward+outward subtree load, `46-D` per joint, full `gt_rew=0.50` + additive `gt_rel_rew=0.15` + `contact_match_rew=-0.10`).
- **True Resume Only (No Warm-Starts):** Every stage directory is prepared by `scripts/curriculum/continue_minibrain.py` so `protomotions/train_agent.py` enters `RESUME` mode (`load_training_state=True`), preserving 100% of model weights, `RunningMeanStd` statistics, `actor_optimizer` and `critic_optimizer` Adam moments (`exp_avg`, `exp_avg_sq`) and step counts, `running_reward_norm`, `adv_mean_ema`/`adv_std_ema`, and mapped hard-mining `motion_weights`.
- **Runtime Resume Audit:** Before the first rollout of every stage, `TrainingDeadline.on_fit_start` verifies bit-for-bit equality of the loaded model and both Adam states against `last.ckpt` and writes `runtime_resume_audit.json`.
- **Collider & Stamina Observations (`preserve_inputs={preserve_inputs}`):**
  - Stages 1–2 (`captures`, `normal`) run with the 5 base actor input keys.
  - Entering Stage 3 (`stamina`) losslessly extends the Main Brain (`_actor.mu`) and Critic (`_critic`) first layer (`mlp.0.weight`) by appending zero-initialized columns for `collision_primitives` (`102-D`: top-6 nearest/closing colliders x 17 features, covering ground, opponent bodies, and projectiles) and `stamina_obs` (`23-D`), while preserving all existing Adam moments and verifying forward-pass parity (`migration_parity.json`).
  - Final exported ONNX (`export/unified_pipeline.onnx`) includes all 24 fighting-mimic inputs so `OVMiniBrain` automatically activates `fight` mode (`cfg.is_fight_model() == true`) for multi-character combat and projectile evasion/impact recovery.

## Datasets
- **Base Library (`9,727` motions):** `/home/jwylie/Dev/ProtomotionsAnimData/amass_smpl_with_melee_combat.pt` (includes AMASS, `MeleeCombatBundle`, and `Kimodo/getup_facedown.motion` & `Kimodo/getup_faceup.motion` at indices `9725, 9726`).
- **Unity Captured Resets (`24` motions):** `/home/jwylie/Dev/ProtomotionsAnimData/UnityCapture/MotionBricksMovement/*.training.json` converted into `{run_dir.relative_to(ROOT)}/captures/` and appended to form `combined.pt` (`9,751` motions):
  - `18` training captures (`capture_train`).
  - `6` held-out captures (`capture_heldout`: `ForwardLeft_1p0m`, `ForwardRight_0p3m`, `BackwardLeft_0p3m`, `BackwardRight_0p6m`, `Left_0p6m`, `Right_1p0m`), excluded from training by both `exclude_motion_ids` and `0.0` sampling weight.
- **Paired Facing Attacks (`24` motions):** `{run_dir.relative_to(ROOT)}/attacks.pt` (12 strike clips oriented in opposite-facing `+X` / `-X` pairs at `0.9 m` initial root separation, managed by `PairedAttackMotionManager`).
- **Evaluation Panel (`108` motions):** `{run_dir.relative_to(ROOT)}/panel.pt` (`82` regular + `18` capture_train + `6` capture_heldout + `2` getups).

## Stage Schedule ({hours:g} Hours Total Budget)
- **Start:** `{start_dt.isoformat()}`
- **Stop Training (`TRAINING_END`):** `{train_end_dt.isoformat()}`
- **Stop Evaluation/Export (`STOP_WORK`):** `{stop_work_dt.isoformat()}`
- **Hard Deadline (`DEADLINE`):** `{deadline_dt.isoformat()}`

| Stage | Allocation | Dataset & Physical Condition | Gate Requirement |
| :--- | :---: | :--- | :--- |
| **0. Baseline & Smoke** | `~15 min` | `panel.pt` (`128` envs) baseline eval + 3-epoch true-resume smoke test | Must complete >= 2 policy updates with verified `runtime_resume_audit.json` |
| **1. `captures`** | `2.5 h` | `combined.pt` (`4096` envs, `10%` `capture_train`, `90%` `regular`, `captured_reset_manifest` active) | `regular` & `capture_heldout` failure rate <= baseline + 2%, `gt_error`/`gr_error` <= baseline + 5% |
| **2. `normal`** | `1.5 h` | `combined.pt` (`4096` envs, `5%` `capture_train`, `95%` `regular`) | Same deterministic gate |
| **3. `stamina`** | `2.0 h` | `amass_smpl_with_melee_combat.pt` (`4096` envs, `extend_inputs=True`, `randomize_body_stamina=True`, range `[0.9, 1.0]`, prob `0.5`) | Preceded by physical `strength_validation.json`; gated on `panel.pt` |
| **4. `pushes`** | `1.5 h` | `amass_smpl_with_melee_combat.pt` (`4096` envs, `PushDomainRandomizationConfig`: `0.25 m/s` every `1–3 s`, prob `0.5`) | Preceded by physical `pushes_validated.json` (`push_count > 0`); gated on `panel.pt` |
| **5. `opponent`** | `1.5 h` | `attacks.pt` (`2048` envs, `2` characters facing with `collision_primitives` active and `opponent_contact_probes=True`) | Preceded by physical `opponent_validated.json` (`opponent_contact_samples > 0`); includes automatic 45-min `opponent_recovery` consolidation on `combined.pt` if needed |
| **6. `retention`** | Remaining time until `TRAINING_END` | `combined.pt` (`4096` envs, `5%` `capture_train`, `95%` `regular`) | Consolidates all tracking and combat skills before final evaluation and ONNX export |

## Monitoring & Recovery Commands
- Inspect live status:
  ```bash
  cat {run_dir.relative_to(ROOT)}/status.json
  tail -n 40 {run_dir.relative_to(ROOT)}/supervisor.log
  ```
- Resume final evaluation/export only (without starting training):
  ```bash
  PROTOMOTIONS_CURRICULUM_RUN={run_dir} /home/jwylie/anaconda3/envs/protomotion_isaaclab_12/bin/python -m scripts.curriculum.run_overnight_curriculum {source} --finalize
  ```
"""
    (run_dir / "OPERATOR.md").write_text(doc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Parent v5 checkpoint (.ckpt) to continue from via true resume.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Curriculum run directory (default: results/overnight_<YYYYMMDD>_v5).",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=12.0,
        help="Total wall-clock budget in hours (default: 12.0).",
    )
    parser.add_argument(
        "--preserve-inputs",
        action="store_true",
        help="If set, lock original 15 ONNX inputs instead of extending with collision_primitives + stamina_obs.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare datasets, job.json, source ONNX export, and OPERATOR.md without launching training.",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch the background curriculum supervisor and watchdog after preparation.",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source}")

    tz = ZoneInfo("America/Vancouver")
    date_tag = datetime.now(tz=tz).strftime("%Y%m%d")
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir is not None
        else (ROOT / f"results/overnight_{date_tag}_v5").resolve()
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    start_unix = int(time.time())
    deadline_unix = int(start_unix + args.hours * 3600)
    eval_reserve_sec = 2700 if args.hours <= 9.0 else 3600
    stop_reserve_sec = 600 if args.hours <= 9.0 else 900
    training_end_unix = deadline_unix - eval_reserve_sec
    stop_work_unix = deadline_unix - stop_reserve_sec

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PROTOMOTIONS_CURRICULUM_RUN=str(run_dir),
        PYTHONUNBUFFERED="1",
    )

    if (
        (run_dir / "dataset.json").exists()
        and (run_dir / "combined.pt").exists()
        and (run_dir / "panel.pt").exists()
        and (run_dir / "regular_panel.pt").exists()
    ):
        print(f"[1/4] Reusing already-prepared captures and combined library in {run_dir}...")
    else:
        print(f"[1/4] Preparing Unity MotionBricks captures and combined library in {run_dir}...")
        with (run_dir / "prepare_captures.log").open("w") as log_f:
            subprocess.run(
                [sys.executable, "-m", "scripts.curriculum.prepare_overnight_captures"],
                cwd=ROOT,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    if (run_dir / "attacks.pt").exists() and (run_dir / "attacks.json").exists():
        print("[2/4] Reusing already-prepared paired attack library (attacks.pt)...")
    else:
        print("[2/4] Preparing opposite-facing paired attack library (attacks.pt)...")
        subprocess.run(
            [sys.executable, "-m", "scripts.curriculum.prepare_paired_attacks"],
            cwd=ROOT,
            env=env,
            check=True,
        )

    if (run_dir / "source_export/export_validation.json").exists():
        print(f"[3/4] Reusing already-validated source ONNX export in {run_dir / 'source_export'}...")
    else:
        print(f"[3/4] Exporting and validating source checkpoint ONNX to {run_dir / 'source_export'}...")
        with (run_dir / "source_export.log").open("w") as log_f:
            subprocess.run(
                [
                    sys.executable,
                    "deployment/export_minibrain_onnx.py",
                    "--checkpoint",
                    str(source),
                    "--output",
                    str(run_dir / "source_export"),
                ],
                cwd=ROOT,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    if args.hours <= 9.0:
        stage_durations = {
            "captures": round(2.25 * (args.hours / 8.0), 2),
            "normal": round(1.25 * (args.hours / 8.0), 2),
            "stamina": round(1.25 * (args.hours / 8.0), 2),
            "pushes": round(1.25 * (args.hours / 8.0), 2),
            "opponent": round(0.75 * (args.hours / 8.0), 2),
        }
    else:
        stage_durations = {
            "captures": 2.5,
            "normal": 1.5,
            "stamina": 2.0,
            "pushes": 1.5,
            "opponent": 1.5,
        }

    job = {
        "source": str(source),
        "source_sha256": sha256(source),
        "start_unix": start_unix,
        "training_end_unix": training_end_unix,
        "stop_work_unix": stop_work_unix,
        "deadline_unix": deadline_unix,
        "preserve_inputs": bool(args.preserve_inputs),
        "minibrain_feature_dim": 46,
        "actor_input_keys": [
            "max_coords_obs",
            "mimic_target_poses",
            "previous_actions",
            "joint_load_obs",
            "minibrain_features",
        ],
        "main_input_keys": [
            "max_coords_obs",
            "mimic_target_poses",
            "previous_actions",
            "joint_load_obs",
            "minibrain_base_cmd",
        ],
        "onnx_input_names": EXTENDED_ONNX_INPUT_NAMES,
        "expected_onnx_input_names": (
            None if args.preserve_inputs else EXTENDED_ONNX_INPUT_NAMES
        ),
        "stage_durations_hours": stage_durations,
        "startup_smoke": True,
    }
    (run_dir / "job.json").write_text(json.dumps(job, indent=2) + "\n")

    source_hashes = {
        "last.ckpt": sha256(source),
        "resolved_configs.pt": sha256(source.parent / "resolved_configs.pt"),
        "config.yaml": sha256(source.parent / "config.yaml"),
    }
    (run_dir / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n"
    )

    write_operator_doc(
        run_dir,
        source,
        start_unix,
        deadline_unix,
        args.hours,
        args.preserve_inputs,
    )
    print(f"[4/4] Wrote {run_dir / 'job.json'} and {run_dir / 'OPERATOR.md'}.")

    if not args.launch or args.prepare_only:
        print(
            json.dumps(
                {
                    "status": "prepared",
                    "run_dir": str(run_dir),
                    "source": str(source),
                    "preserve_inputs": bool(args.preserve_inputs),
                },
                indent=2,
            )
        )
        return

    if (run_dir / "status.json").exists():
        existing_status = json.loads((run_dir / "status.json").read_text())
        sup_pid = existing_status.get("supervisor_pid")
        if sup_pid and Path(f"/proc/{sup_pid}").exists():
            raise RuntimeError(
                f"Supervisor PID {sup_pid} is already running for {run_dir}"
            )

    sup_log = (run_dir / "supervisor.log").open("a")
    sup_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "scripts.curriculum.run_overnight_curriculum",
            str(source),
        ],
        cwd=ROOT,
        env=env,
        stdout=sup_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    wd_log = (run_dir / "watchdog.log").open("a")
    inhibit_bin = shutil.which("systemd-inhibit")
    wd_cmd = [sys.executable, "-m", "scripts.curriculum.overnight_watchdog"]
    if inhibit_bin:
        wd_cmd = [
            inhibit_bin,
            "--what=idle:sleep",
            "--who=ProtoMotions-v5-Overnight",
            "--why=12-hour Mini-Brain v5 curriculum training",
            *wd_cmd,
        ]
    wd_proc = subprocess.Popen(
        wd_cmd,
        cwd=ROOT,
        env=env,
        stdout=wd_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    launch_info = {
        "supervisor_pid": sup_proc.pid,
        "watchdog_launcher_pid": wd_proc.pid,
        "sleep_inhibitor_started": bool(inhibit_bin),
        "started_at": time.time(),
        "deadline_unix": deadline_unix,
    }
    (run_dir / "launch.json").write_text(
        json.dumps(launch_info, indent=2) + "\n"
    )
    print(json.dumps(launch_info, indent=2))


if __name__ == "__main__":
    main()
