"""Checkpoint replacement that preserves the previous file on interrupted writes."""

from __future__ import annotations

from pathlib import Path
import torch


def atomic_torch_save(state: object, path: Path | str) -> None:
    """Save `state` to a sibling `.tmp` file and atomically replace `path`."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
