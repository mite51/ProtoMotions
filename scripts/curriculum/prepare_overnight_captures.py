"""Validate and freeze captures + generated MotionBricks clips; append to packed motion tensors.

Converts the 24 Unity `MotionBricksMovement` captures from
`/home/jwylie/Dev/ProtomotionsAnimData/UnityCapture/MotionBricksMovement/*.training.json`,
loads the 560 generated MotionBricks motions from
`/home/jwylie/Dev/ProtomotionsAnimData/MotionBricksGenerated/dataset.yaml`,
appends both to `/home/jwylie/Dev/ProtomotionsAnimData/amass_smpl_with_melee_combat.pt`
(`9,727` original + `24` captures + `560` generated MotionBricks = `10,311` motions in `combined.pt`),
creates the deterministic evaluation subsets (`panel.pt` with `128` motions and
`regular_panel.pt` with `84` motions), and writes `dataset.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.scripts.convert_mimic_capture import convert  # noqa: E402
from protomotions.components.motion_lib import _motion_field_mapping  # noqa: E402
from scripts.curriculum.continue_minibrain import sha256  # noqa: E402

OUT = Path(
    os.environ.get(
        "PROTOMOTIONS_CURRICULUM_RUN",
        str(ROOT / "results/overnight_v5"),
    )
).resolve()
DATA = Path("/home/jwylie/Dev/ProtomotionsAnimData")
MB_GEN_DIR = DATA / "MotionBricksGenerated"


def select(library: dict, ids: list[int]) -> dict:
    """Slice a packed motion library dictionary to the given motion indices."""
    starts = library["length_starts"]
    counts = library["motion_num_frames"][
        torch.tensor(ids, dtype=torch.long)
    ]
    result = {}
    frames = set(
        dict(
            _motion_field_mapping,
            lrs="local_rigid_body_rot",
            contacts="rigid_body_contacts",
        )
    )
    for key, value in library.items():
        if key == "length_starts":
            continue
        if key in frames:
            result[key] = torch.cat(
                [
                    value[
                        int(starts[i]) : int(
                            starts[i] + library["motion_num_frames"][i]
                        )
                    ]
                    for i in ids
                ]
            )
        elif key == "motion_files":
            result[key] = tuple(value[i] for i in ids)
        elif isinstance(value, torch.Tensor):
            result[key] = value[torch.tensor(ids, dtype=torch.long)].clone()
        else:
            result[key] = value
    result["length_starts"] = torch.cat(
        [counts.new_zeros(1), counts.cumsum(0)[:-1]]
    )
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    examples = sorted(
        (DATA / "UnityCapture/MotionBricksMovement").glob("*.training.json")
    )
    captures_dir = OUT / "captures"
    if not (captures_dir / "captured_resets.json").exists():
        convert(captures_dir, examples)

    source = DATA / "amass_smpl_with_melee_combat.pt"
    library = torch.load(
        source, map_location="cpu", weights_only=False, mmap=True
    )
    entries = yaml.safe_load(
        (DATA / "amass_smpl_with_melee_combat.yaml").read_text()
    )["motions"]
    assert len(entries) == len(library["motion_files"])

    paths = [str((DATA / e["file"]).resolve()) for e in entries]
    assert all(Path(p).exists() for p in paths)
    for old, new in zip(library["motion_files"], paths):
        assert old.replace("\\", "/").split("/")[-1] == Path(new).name

    library["motion_files"] = tuple(paths)
    count = len(paths)

    capture_motion_paths = sorted((OUT / "captures").glob("*.motion"))
    capture_motions = [
        torch.load(p, map_location="cpu", weights_only=False)
        for p in capture_motion_paths
    ]

    mb_entries = yaml.safe_load((MB_GEN_DIR / "dataset.yaml").read_text())["motions"]
    mb_motion_paths = [(MB_GEN_DIR / e["file"]).resolve() for e in mb_entries]
    assert all(p.is_file() for p in mb_motion_paths)
    mb_motions = [
        torch.load(p, map_location="cpu", weights_only=False)
        for p in mb_motion_paths
    ]

    extra_paths = list(capture_motion_paths) + list(mb_motion_paths)
    extra_motions = capture_motions + mb_motions

    mapping = dict(
        _motion_field_mapping,
        lrs="local_rigid_body_rot",
        contacts="rigid_body_contacts",
    )
    for key, attr in mapping.items():
        library[key] = torch.cat(
            [library[key]]
            + [m[attr].to(library[key].dtype) for m in extra_motions]
        )

    lengths = [m["rigid_body_pos"].shape[0] for m in extra_motions]
    rates = [float(m["fps"]) for m in extra_motions]
    for key, extra in {
        "motion_num_frames": lengths,
        "motion_lengths": [(n - 1) / f for n, f in zip(lengths, rates)],
        "motion_dt": [1 / f for f in rates],
        "motion_weights": [1.0] * len(extra_motions),
    }.items():
        library[key] = torch.cat(
            [library[key], torch.tensor(extra, dtype=library[key].dtype)]
        )

    counts = library["motion_num_frames"]
    library["length_starts"] = torch.cat(
        [counts.new_zeros(1), counts.cumsum(0)[:-1]]
    )
    library["motion_files"] += tuple(str(p) for p in extra_paths)

    held_names = {
        "ForwardLeft_1p0m",
        "ForwardRight_0p3m",
        "BackwardLeft_0p3m",
        "BackwardRight_0p6m",
        "Left_0p6m",
        "Right_1p0m",
    }
    capture_held = [
        count + i
        for i, p in enumerate(capture_motion_paths)
        if p.stem.removeprefix("MotionBricks_") in held_names
    ]
    capture_train = [
        i
        for i in range(count, count + len(capture_motions))
        if i not in capture_held
    ]

    captures = [
        json.loads(p.read_text())
        for p in sorted((OUT / "captures").glob("*.training.json"))
    ]
    train_sources = {
        captures[i - count]["source_capture"] for i in capture_train
    }
    held_sources = {
        captures[i - count]["source_capture"] for i in capture_held
    }
    assert not (train_sources & held_sources)
    assert len(capture_held) == 6 and len(capture_train) == 18

    mb_start = count + len(capture_motions)
    mb_total = len(mb_motions)
    # Stratified 10% heldout across steps, locomotion, transitions
    mb_held = [mb_start + i for i in range(0, mb_total, 10)]
    mb_held_set = set(mb_held)
    mb_train = [
        mb_start + i for i in range(mb_total) if (mb_start + i) not in mb_held_set
    ]
    assert len(mb_held) == 56 and len(mb_train) == 504

    regular_panel = sorted(
        set(
            list(range(0, 9324, 160))
            + list(range(9324, count, 20))
            + [count - 2, count - 1]
        )
    )
    # Pick 11 motionbricks_train and 11 motionbricks_heldout evenly across the suites
    # so panel.pt has 82 + 24 + 11 + 11 = 128 motions (exact 1:1 with 128 eval envs)
    mb_train_panel = [
        mb_train[int(round(k * (len(mb_train) - 1) / 10))] for k in range(11)
    ]
    mb_held_panel = [
        mb_held[int(round(k * (len(mb_held) - 1) / 10))] for k in range(11)
    ]
    panel_ids = (
        regular_panel
        + list(range(count, count + len(capture_motions)))
        + sorted(mb_train_panel + mb_held_panel)
    )
    assert len(panel_ids) == 128, f"Expected 128 panel motions, got {len(panel_ids)}"

    torch.save(select(library, panel_ids), OUT / "panel.pt")
    torch.save(select(library, regular_panel), OUT / "regular_panel.pt")
    torch.save(library, OUT / "combined.pt")

    info = {
        "original_motion_count": count,
        "capture_motion_count": len(capture_motions),
        "motionbricks_motion_count": mb_total,
        "regular_panel": regular_panel,
        "eval_groups": {
            "regular": list(range(count)),
            "capture_train": capture_train,
            "capture_heldout": capture_held,
            "motionbricks_train": mb_train,
            "motionbricks_heldout": mb_held,
            "getups": [count - 2, count - 1],
        },
        "panel_ids": panel_ids,
        "capture_manifest": str(OUT / "captures/captured_resets.json"),
        "source_motion_file": str(source),
        "source_sha256": sha256(source),
        "motionbricks_manifest": str(MB_GEN_DIR / "manifest.json"),
        "capture_hashes": {p.name: sha256(p) for p in examples},
    }
    (OUT / "dataset.json").write_text(json.dumps(info, indent=2))
    print(
        json.dumps(
            {
                "motions": len(library["motion_files"]),
                "panel": len(panel_ids),
                "regular_panel": len(regular_panel),
                "capture_heldout": len(capture_held),
                "motionbricks_train": len(mb_train),
                "motionbricks_heldout": len(mb_held),
            }
        )
    )


if __name__ == "__main__":
    main()
