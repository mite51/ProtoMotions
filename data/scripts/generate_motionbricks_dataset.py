#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch-generate SMPL training motions using MotionBricks matching Unity usage.

Generates three suites starting from a stop in fighting idle stances:
  1. `steps`: Point-to-point steps in 8 directions, multiple distances, optional turn offsets,
     with Maintain Upper Body ON and OFF.
  2. `locomotion`: Continuous movement (accelerate -> cruise -> brake -> settle) in 8 directions,
     multiple distances and speeds, while facing different directions (locked 0 deg for strafes/backpedal,
     facing travel, or angled facing), with Maintain Upper Body ON and OFF.
  3. `transitions`: Multi-leg in-motion direction changes (Left <-> Right, Forward <-> Backward,
     diagonal weaves, 90-deg cuts, and 3-leg double cuts) while maintaining or shifting facing,
     with Maintain Upper Body ON and OFF.

Usage:
  PYTHONPATH=. /home/jwylie/anaconda3/envs/protomotion_isaaclab_12/bin/python \\
      data/scripts/generate_motionbricks_dataset.py \\
      --preset standard \\
      --output-dir /home/jwylie/Dev/ProtomotionsAnimData/MotionBricksGenerated \\
      --package-pt /home/jwylie/Dev/ProtomotionsAnimData/motionbricks_generated.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protomotions.components.motion_lib import _motion_field_mapping  # noqa: E402
from protomotions.utils.baked_animation import motion_to_baked, write_baked  # noqa: E402
from protomotions.utils.motionbricks_generator import (  # noqa: E402
    IdleClip,
    LocomotionLeg,
    MotionBricksWorker,
    UnityMovementPlanner,
    load_idle_clip,
)

DEFAULT_ANIM_DATA_DIR = Path("/home/jwylie/Dev/ProtomotionsAnimData")
DEFAULT_OUTPUT_DIR = DEFAULT_ANIM_DATA_DIR / "MotionBricksGenerated"

FIGHTING_IDLES: dict[str, str] = {
    "LocoIdle01": "MeleeCombatBundle/03_Locomotion/Manny/Idles/AS_Melee_Loco_Idle_01.motion",
    "LocoIdle02": "MeleeCombatBundle/03_Locomotion/Manny/Idles/AS_Melee_Loco_Idle_02.motion",
    "StrikesIdle": "MeleeCombatBundle/01_Strikes/Manny/Basics/01_Strikes/Manny_AS_Melee_Strikes_Idle_Loop_01.motion",
    "BrawlerIdle": "MeleeCombatBundle/03_Locomotion/Manny/Idles/Expanded/AS_Melee_Loco_Brawler_Idle_Loop_01.motion",
    "CrabIdle": "MeleeCombatBundle/03_Locomotion/Manny/Idles/Expanded/AS_Melee_Loco_Crab_Idle_Loop_01.motion",
    "DrunkenIdle": "MeleeCombatBundle/03_Locomotion/Manny/Idles/Expanded/AS_Melee_Loco_Drunken_Idle_01.motion",
    "EnergeticIdle": "MeleeCombatBundle/03_Locomotion/Manny/Idles/Expanded/AS_Melee_Loco_Energetic_Idle_Loop_02.motion",
    "SurgeonIdle": "MeleeCombatBundle/03_Locomotion/Manny/Idles/Expanded/AS_Melee_Loco_Surgeon_Idle_01.motion",
}

DIRECTIONS_8: dict[str, float] = {
    "F": 0.0,
    "FL": 45.0,
    "L": 90.0,
    "BL": 135.0,
    "B": 180.0,
    "BR": -135.0,
    "R": -90.0,
    "FR": -45.0,
}

# Named multi-leg direction transitions: name -> list of direction names
TRANSITION_PATTERNS: dict[str, list[str]] = {
    "L_to_R": ["L", "R"],
    "R_to_L": ["R", "L"],
    "F_to_B": ["F", "B"],
    "B_to_F": ["B", "F"],
    "FL_to_FR": ["FL", "FR"],
    "FR_to_FL": ["FR", "FL"],
    "BL_to_BR": ["BL", "BR"],
    "BR_to_BL": ["BR", "BL"],
    "F_to_L": ["F", "L"],
    "F_to_R": ["F", "R"],
    "L_to_B": ["L", "B"],
    "R_to_B": ["R", "B"],
    "B_to_L": ["B", "L"],
    "B_to_R": ["B", "R"],
    "L_to_R_to_L": ["L", "R", "L"],
    "F_to_B_to_F": ["F", "B", "F"],
}


def fmt_float(val: float) -> str:
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p")


def build_jobs(preset: str, suites: set[str], idle_names: list[str]) -> list[dict[str, Any]]:
    """Construct the list of generation jobs for the chosen preset and suites."""
    jobs: list[dict[str, Any]] = []

    if preset == "smoke":
        active_idles = idle_names[:2]
        if "steps" in suites:
            for idle_name in active_idles[:1]:
                for dir_name in ("F", "L", "B"):
                    for guard in (True, False):
                        g_tag = "GuardOn" if guard else "GuardOff"
                        name = f"MB_Step_{idle_name}_{dir_name}_0p6m_Face0_{g_tag}"
                        jobs.append(
                            {
                                "suite": "steps",
                                "name": name,
                                "idle": idle_name,
                                "direction_deg": DIRECTIONS_8[dir_name],
                                "distance": 0.6,
                                "end_facing_deg": 0.0,
                                "maintain_upper_body": guard,
                            }
                        )
        if "locomotion" in suites:
            for idle_name in active_idles:
                for dir_name, face_mode, face_mov, face_deg in (
                    ("F", "Face0", False, 0.0),
                    ("L", "Face0", False, 0.0),
                    ("B", "Face0", False, 0.0),
                    ("L", "FaceTravel", True, 0.0),
                ):
                    for guard in (True, False):
                        g_tag = "GuardOn" if guard else "GuardOff"
                        name = f"MB_Loco_{idle_name}_{dir_name}_2m_1p5mps_{face_mode}_{g_tag}"
                        jobs.append(
                            {
                                "suite": "locomotion",
                                "name": name,
                                "idle": idle_name,
                                "legs": [
                                    LocomotionLeg(
                                        direction_deg=DIRECTIONS_8[dir_name],
                                        distance=2.0,
                                        speed=1.5,
                                        face_movement=face_mov,
                                        target_facing_deg=face_deg,
                                    )
                                ],
                                "maintain_upper_body": guard,
                            }
                        )
        if "transitions" in suites:
            for idle_name in active_idles:
                for pat_name in ("L_to_R", "F_to_B", "F_to_L"):
                    dirs = TRANSITION_PATTERNS[pat_name]
                    for guard in (True, False):
                        g_tag = "GuardOn" if guard else "GuardOff"
                        name = f"MB_Trans_{idle_name}_{pat_name}_1p2m_1p8mps_Face0_{g_tag}"
                        jobs.append(
                            {
                                "suite": "transitions",
                                "name": name,
                                "idle": idle_name,
                                "legs": [
                                    LocomotionLeg(
                                        direction_deg=DIRECTIONS_8[d],
                                        distance=1.2,
                                        speed=1.8,
                                        face_movement=False,
                                        target_facing_deg=0.0,
                                    )
                                    for d in dirs
                                ],
                                "maintain_upper_body": guard,
                            }
                        )
        return jobs

    if preset == "compact":
        active_idles = idle_names[:4]
        if "steps" in suites:
            for idle_name in active_idles:
                for dir_name, dir_deg in DIRECTIONS_8.items():
                    for dist in (0.3, 0.6, 1.0):
                        for guard in (True, False):
                            g_tag = "GuardOn" if guard else "GuardOff"
                            name = f"MB_Step_{idle_name}_{dir_name}_{fmt_float(dist)}m_Face0_{g_tag}"
                            jobs.append(
                                {
                                    "suite": "steps",
                                    "name": name,
                                    "idle": idle_name,
                                    "direction_deg": dir_deg,
                                    "distance": dist,
                                    "end_facing_deg": 0.0,
                                    "maintain_upper_body": guard,
                                }
                            )
        if "locomotion" in suites:
            for idle_name in active_idles:
                for dir_name, dir_deg in DIRECTIONS_8.items():
                    for dist, speed in ((1.5, 1.5), (2.5, 2.5)):
                        for f_tag, face_mov, face_deg in (("Face0", False, 0.0), ("FaceTravel", True, 0.0)):
                            if face_mov and dir_deg == 0.0:
                                continue
                            for guard in (True, False):
                                g_tag = "GuardOn" if guard else "GuardOff"
                                name = (
                                    f"MB_Loco_{idle_name}_{dir_name}_{fmt_float(dist)}m_"
                                    f"{fmt_float(speed)}mps_{f_tag}_{g_tag}"
                                )
                                jobs.append(
                                    {
                                        "suite": "locomotion",
                                        "name": name,
                                        "idle": idle_name,
                                        "legs": [
                                            LocomotionLeg(
                                                direction_deg=dir_deg,
                                                distance=dist,
                                                speed=speed,
                                                face_movement=face_mov,
                                                target_facing_deg=face_deg,
                                            )
                                        ],
                                        "maintain_upper_body": guard,
                                    }
                                )
        if "transitions" in suites:
            for idle_name in active_idles:
                for pat_name, dir_names in TRANSITION_PATTERNS.items():
                    for guard in (True, False):
                        g_tag = "GuardOn" if guard else "GuardOff"
                        name = f"MB_Trans_{idle_name}_{pat_name}_1p4m_1p8mps_Face0_{g_tag}"
                        legs = [
                            LocomotionLeg(
                                direction_deg=DIRECTIONS_8[d_name],
                                distance=1.4,
                                speed=1.8,
                                face_movement=False,
                                target_facing_deg=0.0,
                            )
                            for d_name in dir_names
                        ]
                        jobs.append(
                            {
                                "suite": "transitions",
                                "name": name,
                                "idle": idle_name,
                                "legs": legs,
                                "maintain_upper_body": guard,
                            }
                        )
        return jobs

    # Standard or Full preset
    is_full = preset == "full"
    step_distances = [0.3, 0.6, 1.0, 1.5] if is_full else [0.3, 0.6, 1.0]
    step_facings = [0.0, 45.0, -45.0, 90.0, -90.0] if is_full else [0.0, 45.0, -45.0]

    if "steps" in suites:
        for idle_name in idle_names:
            for dir_name, dir_deg in DIRECTIONS_8.items():
                for dist in step_distances:
                    for end_face in step_facings:
                        # For non-zero end_face, only generate on 0.6m / 1.0m in standard mode to keep grid compact
                        if not is_full and end_face != 0.0 and dist not in (0.6, 1.0):
                            continue
                        for guard in (True, False):
                            g_tag = "GuardOn" if guard else "GuardOff"
                            f_tag = f"Face{fmt_float(end_face)}"
                            name = f"MB_Step_{idle_name}_{dir_name}_{fmt_float(dist)}m_{f_tag}_{g_tag}"
                            jobs.append(
                                {
                                    "suite": "steps",
                                    "name": name,
                                    "idle": idle_name,
                                    "direction_deg": dir_deg,
                                    "distance": dist,
                                    "end_facing_deg": end_face,
                                    "maintain_upper_body": guard,
                                }
                            )

    loco_distances = [1.5, 3.0, 4.5] if is_full else [1.5, 3.0]
    loco_speeds = [1.5, 2.6]
    # Facing modes:
    # - Face0: locked at 0 deg (strafing / backing up / advancing while facing opponent)
    # - FaceTravel: turns toward travel direction
    # - FaceL45 / FaceR45: angled facing at +45 / -45 deg
    loco_facings = [
        ("Face0", False, 0.0),
        ("FaceTravel", True, 0.0),
        ("FaceL45", False, 45.0),
        ("FaceR45", False, -45.0),
    ]
    if is_full:
        loco_facings.extend(
            [
                ("FaceL90", False, 90.0),
                ("FaceR90", False, -90.0),
                ("Face180", False, 180.0),
            ]
        )

    if "locomotion" in suites:
        for idle_name in idle_names:
            for dir_name, dir_deg in DIRECTIONS_8.items():
                for dist in loco_distances:
                    for speed in loco_speeds:
                        for f_tag, face_mov, face_deg in loco_facings:
                            # Skip redundant FaceTravel when moving straight forward (0 deg)
                            if face_mov and dir_deg == 0.0:
                                continue
                            # In standard mode, run angled facings on 1.5 m/s to keep total count balanced
                            if not is_full and f_tag in ("FaceL45", "FaceR45") and speed > 2.0:
                                continue
                            for guard in (True, False):
                                g_tag = "GuardOn" if guard else "GuardOff"
                                name = (
                                    f"MB_Loco_{idle_name}_{dir_name}_{fmt_float(dist)}m_"
                                    f"{fmt_float(speed)}mps_{f_tag}_{g_tag}"
                                )
                                jobs.append(
                                    {
                                        "suite": "locomotion",
                                        "name": name,
                                        "idle": idle_name,
                                        "legs": [
                                            LocomotionLeg(
                                                direction_deg=dir_deg,
                                                distance=dist,
                                                speed=speed,
                                                face_movement=face_mov,
                                                target_facing_deg=face_deg,
                                            )
                                        ],
                                        "maintain_upper_body": guard,
                                    }
                                )

    trans_specs = [
        # (leg_dist, speed, facing_mode_tag, face_movement, leg_facings)
        (1.2, 1.6, "Face0", False, [0.0, 0.0, 0.0]),
        (1.8, 2.4, "Face0", False, [0.0, 0.0, 0.0]),
        (1.5, 1.8, "FaceTravel", True, [0.0, 0.0, 0.0]),
        (1.4, 1.8, "FaceShift45", False, [0.0, 45.0, -45.0]),
    ]
    if not is_full:
        trans_specs = trans_specs[:3]

    if "transitions" in suites:
        for idle_name in idle_names:
            for pat_name, dir_names in TRANSITION_PATTERNS.items():
                for leg_dist, speed, f_tag, face_mov, leg_facings in trans_specs:
                    for guard in (True, False):
                        g_tag = "GuardOn" if guard else "GuardOff"
                        name = (
                            f"MB_Trans_{idle_name}_{pat_name}_{fmt_float(leg_dist)}m_"
                            f"{fmt_float(speed)}mps_{f_tag}_{g_tag}"
                        )
                        legs = [
                            LocomotionLeg(
                                direction_deg=DIRECTIONS_8[d_name],
                                distance=leg_dist,
                                speed=speed,
                                face_movement=face_mov,
                                target_facing_deg=leg_facings[min(idx, len(leg_facings) - 1)],
                            )
                            for idx, d_name in enumerate(dir_names)
                        ]
                        jobs.append(
                            {
                                "suite": "transitions",
                                "name": name,
                                "idle": idle_name,
                                "legs": legs,
                                "maintain_upper_body": guard,
                            }
                        )

    return jobs


def package_motion_library(motion_entries: list[dict[str, Any]], base_dir: Path, output_pt: Path) -> None:
    """Package generated .motion files into a single ProtoMotions .pt motion library."""
    paths = [base_dir / e["file"] for e in motion_entries]
    motions = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    mapping = dict(
        _motion_field_mapping,
        lrs="local_rigid_body_rot",
        contacts="rigid_body_contacts",
    )
    library: dict[str, Any] = {}
    for key, attr in mapping.items():
        library[key] = torch.cat([m[attr] for m in motions], dim=0)

    lengths = [int(m["rigid_body_pos"].shape[0]) for m in motions]
    rates = [float(m["fps"]) for m in motions]
    weights = [float(e.get("weight", 1.0)) for e in motion_entries]

    counts = torch.tensor(lengths, dtype=torch.long)
    library["motion_num_frames"] = counts
    library["motion_lengths"] = torch.tensor(
        [(n - 1) / f for n, f in zip(lengths, rates)], dtype=torch.float32
    )
    library["motion_dt"] = torch.tensor([1.0 / f for f in rates], dtype=torch.float32)
    library["motion_weights"] = torch.tensor(weights, dtype=torch.float32)
    library["length_starts"] = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    library["motion_files"] = tuple(str(p.resolve()) for p in paths)

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(library, output_pt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--anim-data-dir",
        type=Path,
        default=DEFAULT_ANIM_DATA_DIR,
        help="Path to ProtomotionsAnimData root containing source fighting idles",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated .motion files, dataset.yaml, and manifest.json",
    )
    parser.add_argument(
        "--preset",
        choices=["smoke", "compact", "standard", "full"],
        default="compact",
        help="Grid size preset (smoke=34 clips, compact=448 clips, standard=3,136 clips, full=8,000+ clips)",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=["steps", "locomotion", "transitions", "all"],
        default=["all"],
        help="Which generation suites to include",
    )
    parser.add_argument(
        "--idles",
        nargs="+",
        default=list(FIGHTING_IDLES.keys()),
        help=f"Idle names from {list(FIGHTING_IDLES.keys())} or paths to .motion/.json files",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total clips generated in this run",
    )
    parser.add_argument(
        "--export-baked",
        action="store_true",
        help="Also export Unity _baked.json files alongside .motion files",
    )
    parser.add_argument(
        "--package-pt",
        type=Path,
        default=None,
        help="Optional path to package all generated motions into a ProtoMotions .pt library",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate clips even if the target .motion file already exists",
    )
    args = parser.parse_args()

    suites = {"steps", "locomotion", "transitions"} if "all" in args.suites else set(args.suites)

    # Load requested fighting idles
    loaded_idles: dict[str, IdleClip] = {}
    for item in args.idles:
        if item in FIGHTING_IDLES:
            idle_path = args.anim_data_dir / FIGHTING_IDLES[item]
            loaded_idles[item] = load_idle_clip(idle_path, name=item)
        else:
            p = Path(item)
            if not p.is_file():
                p = args.anim_data_dir / item
            loaded_idles[p.stem] = load_idle_clip(p, name=p.stem)

    jobs = build_jobs(args.preset, suites, list(loaded_idles.keys()))
    if args.limit is not None:
        jobs = jobs[: args.limit]

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Generating {len(jobs)} MotionBricks clips (preset={args.preset}, suites={sorted(suites)}, "
        f"idles={list(loaded_idles.keys())}) -> {out_dir}",
        flush=True,
    )

    manifest_records: list[dict[str, Any]] = []
    yaml_entries: list[dict[str, Any]] = []
    t_start = time.monotonic()

    with MotionBricksWorker() as worker:
        planner = UnityMovementPlanner(worker)
        for idx, job in enumerate(jobs):
            suite = job["suite"]
            name = job["name"]
            rel_motion = Path(suite) / f"{name}.motion"
            motion_path = out_dir / rel_motion
            motion_path.parent.mkdir(parents=True, exist_ok=True)

            idle = loaded_idles[job["idle"]]
            if motion_path.is_file() and not args.overwrite:
                saved = torch.load(motion_path, map_location="cpu", weights_only=False)
                n_frames = int(saved["rigid_body_pos"].shape[0])
                fps = float(saved["fps"])
                meta = {
                    "name": name,
                    "suite": suite,
                    "file": str(rel_motion),
                    "idle": idle.name,
                    "maintain_upper_body": job["maintain_upper_body"],
                    "frame_count": n_frames,
                    "cached": True,
                }
            else:
                if suite == "steps":
                    state, meta = planner.generate_step(
                        idle=idle,
                        direction_deg=job["direction_deg"],
                        distance=job["distance"],
                        end_facing_deg=job["end_facing_deg"],
                        maintain_upper_body=job["maintain_upper_body"],
                    )
                else:
                    state, meta = planner.generate_locomotion(
                        idle=idle,
                        legs=job["legs"],
                        maintain_upper_body=job["maintain_upper_body"],
                    )
                torch.save(state.to_dict(), motion_path)
                if args.export_baked:
                    baked_path = out_dir / suite / f"{name}_baked.json"
                    write_baked(motion_to_baked(state, name), baked_path)
                n_frames = int(state.rigid_body_pos.shape[0])
                fps = float(state.fps)
                meta["name"] = name
                meta["suite"] = suite
                meta["file"] = str(rel_motion)

            duration = round((n_frames - 1) / fps, 6)
            yaml_entries.append(
                {
                    "file": str(rel_motion),
                    "fps": fps,
                    "idx": idx,
                    "sub_motions": [{"timings": {"start": 0.0, "end": duration}}],
                    "weight": 1.0,
                }
            )
            manifest_records.append(meta)

            if (idx + 1) % 10 == 0 or (idx + 1) == len(jobs):
                elapsed = time.monotonic() - t_start
                rate = (idx + 1) / max(1e-3, elapsed)
                print(
                    f"[{idx + 1}/{len(jobs)}] {rel_motion} ({n_frames} frames, {duration:.2f}s) "
                    f"- {rate:.2f} clips/s",
                    flush=True,
                )

    dataset_yaml = out_dir / "dataset.yaml"
    dataset_yaml.write_text(yaml.safe_dump({"motions": yaml_entries}, sort_keys=False), encoding="utf-8")

    manifest_json = out_dir / "manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "preset": args.preset,
                "suites": sorted(suites),
                "idles": {k: v.source_path for k, v in loaded_idles.items()},
                "clip_count": len(manifest_records),
                "clips": manifest_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {dataset_yaml} and {manifest_json} ({len(manifest_records)} clips).", flush=True)

    if args.package_pt is not None:
        package_motion_library(yaml_entries, out_dir, args.package_pt)
        print(f"Packaged motion library to {args.package_pt}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
