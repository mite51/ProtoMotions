"""Create opposite-facing attack references without changing joint-space motion."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from protomotions.utils.rotations import quat_mul, quat_rotate
from scripts.curriculum.prepare_overnight_captures import select


def orient_clip(clip: dict, yaw: float, root_x: float) -> dict:
    """Rotate a clip's world-frame root trajectory and velocities to face `yaw` at initial `root_x`."""
    q = clip["grs"][0, 0]
    forward = quat_rotate(
        q[None], q.new_tensor([[1.0, 0.0, 0.0]]), True
    )[0]
    angle = yaw - math.atan2(float(forward[1]), float(forward[0]))
    rot = q.new_tensor(
        [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]
    )
    origin = clip["gts"][0, 0].clone()
    origin[2] = 0.0

    for key in ("gts", "gvs", "gavs"):
        values = clip[key] - origin if key == "gts" else clip[key]
        flat = values.reshape(-1, 3)
        clip[key] = quat_rotate(
            rot.expand(len(flat), -1), flat, True
        ).reshape(values.shape)

    clip["gts"][..., 0] += root_x
    values = clip["grs"]
    clip["grs"] = quat_mul(
        rot.expand(values.numel() // 4, -1),
        values.reshape(-1, 4),
        True,
    ).reshape(values.shape)
    clip["lrs"][:, 0] = quat_mul(
        rot.expand(len(values), -1), clip["lrs"][:, 0], True
    )
    return clip


def main() -> None:
    root = Path(
        os.environ.get(
            "PROTOMOTIONS_CURRICULUM_RUN",
            str(ROOT / "results/overnight_v5"),
        )
    ).resolve()
    source = torch.load(
        root / "combined.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    candidates = [
        i
        for i, p in enumerate(source["motion_files"])
        if "/01_Strikes/" in p
        and any(x in p.lower() for x in ("jab_", "frontkick_", "cross_"))
        and "_hit_" not in p.lower()
    ]
    chosen = candidates[:12]
    assert len(chosen) >= 4
    ids = [i for i in chosen for _ in range(2)]
    attacks = select(source, ids)
    fields = ("gts", "grs", "gvs", "gavs", "lrs")

    for i, (start, count) in enumerate(
        zip(attacks["length_starts"], attacks["motion_num_frames"])
    ):
        clip = {
            key: attacks[key][start : start + count].clone()
            for key in fields
        }
        orient_clip(
            clip,
            0.0 if i % 2 == 0 else math.pi,
            -0.45 if i % 2 == 0 else 0.45,
        )
        for key in fields:
            attacks[key][start : start + count] = clip[key]

    attacks["motion_files"] = tuple(
        f"attack_{i:02d}.motion" for i in range(len(ids))
    )
    attacks["motion_weights"].fill_(1.0)
    torch.save(attacks, root / "attacks.pt")
    (root / "attacks.json").write_text(
        json.dumps(
            {
                "source_ids": ids,
                "source_files": [source["motion_files"][i] for i in ids],
                "initial_root_separation_m": 0.9,
                "orientations": "even +X, odd -X",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
