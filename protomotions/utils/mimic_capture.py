"""Versioned Unity capture examples and opt-in paired-state resets (COMMON coordinates)."""
import json
from dataclasses import fields
import math
from pathlib import Path

import torch

from protomotions.utils.baked_animation import FIELDS, baked_to_motion
from protomotions.simulator.base_simulator.simulator_state import ResetState


def load_example(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("version") != 1 or data.get("coordinates") != "COMMON_Z_UP_XYZW":
        raise ValueError("Unsupported training example version/coordinates")
    if data.get("scenario") != "single_character_flat_ground":
        raise ValueError("Only single-character flat-ground examples are supported")
    history = data.get("initial_history", [])
    if len(history) < 2:
        raise ValueError("Select a start with at least one preceding captured frame")
    target = baked_to_motion(data["target"])
    if target.motion_num_frames < 2:
        raise ValueError("Training window needs at least two frames")
    fps = float(target.fps)
    for i, sample in enumerate(history):
        if sample["segment"] != history[-1]["segment"]:
            raise ValueError("History crosses a capture segment")
        if not math.isfinite(sample["time"]) or (i and abs(sample["time"] - history[i-1]["time"] - 1 / fps) > 0.001):
            raise ValueError("History has a timing discontinuity")
        for key, width in (("historical_actions", 69), ("body_stamina", 23), ("ground_heights", 1)):
            values = torch.tensor(sample["inputs"][key])
            if values.shape != (width,) or not torch.isfinite(values).all():
                raise ValueError(f"Invalid captured {key}")
        stamina = torch.tensor(sample["inputs"]["body_stamina"])
        if ((stamina < 0) | (stamina > 1)).any():
            raise ValueError("Captured stamina must be in [0, 1]")
        if abs(sample["inputs"]["ground_heights"][0]) > 1e-5:
            raise ValueError("Captured ground must be flat at Z=0")
    meta = dict(data["target"]["metadata"], frame_count=len(history), motion_length=(len(history)-1)/fps)
    actual = baked_to_motion({"metadata": meta, "frames": [dict(s["actual"], time=i/fps) for i, s in enumerate(history)]})
    # Never allow missing authored state to be silently reconstructed by the bake importer.
    for frame in data["target"]["frames"] + [s["actual"] for s in history]:
        if any(frame.get(key) is None for key in FIELDS):
            raise ValueError("Capture must include all pose and velocity arrays")
        q = torch.tensor(frame["rotations"])
        if not torch.allclose(q.norm(dim=-1), torch.ones(24), atol=0.002):
            raise ValueError("Capture contains non-unit rotations")
    return data, target, actual


class CapturedResetBank:
    """Explicit manifest maps motion paths to examples. No automatic sidecar discovery."""

    def __init__(self, manifest_path, motion_lib, dt, device):
        manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if manifest.get("version") != 1:
            raise ValueError("Unsupported captured-reset manifest")
        self.entries = {}
        self.device = device
        paths = [Path(p).resolve() for p in motion_lib.motion_files]
        for entry in manifest["examples"]:
            path = (manifest_path.parent / entry["motion"]).resolve()
            if paths.count(path) != 1:
                raise ValueError(f"Captured motion must occur exactly once in the motion library: {path}")
            mid = paths.index(path)
            if mid in self.entries:
                raise ValueError("Duplicate captured motion mapping")
            data, target, actual = load_example(manifest_path.parent / entry["example"])
            if abs(1 / target.fps - dt) > 1e-6:
                raise ValueError("Capture and training policy timestep must match")
            if abs(float(motion_lib.motion_lengths[mid]) - float(target.motion_length)) > 1e-4:
                raise ValueError("Captured motion length differs from library; disable clipping")
            ids = torch.full((target.motion_num_frames,), mid, device=device, dtype=torch.long)
            times = torch.arange(target.motion_num_frames, device=device) * dt
            reference = motion_lib.get_motion_state(ids, times)
            for _, (attr, _) in FIELDS.items():
                ref_val = getattr(reference, attr)
                tgt_val = getattr(target, attr).to(device)
                if attr == "dof_pos" and motion_lib.lrs is not None:
                    # MotionLib.get_motion_state recomputes dof_pos via quat_to_exp_map(slerp(lrs));
                    # near-zero angles (< 1e-3 rad) clamp sin_theta <= 1e-5 to 0, causing ~0.0026 rad diff.
                    atol = 0.005
                else:
                    atol = 0.002
                if not torch.allclose(ref_val, tgt_val, atol=atol, rtol=1e-4):
                    raise ValueError(f"Library motion differs from captured target: {attr}; do not recenter separately")
            for field in fields(actual):
                value = getattr(actual, field.name)
                if isinstance(value, torch.Tensor):
                    setattr(actual, field.name, value.to(device))
            self.entries[mid] = (data, actual)
        if not self.entries:
            raise ValueError("Captured-reset manifest is empty")

    def mask(self, motion_ids):
        return torch.isin(motion_ids, torch.tensor(list(self.entries), device=motion_ids.device))

    def apply_states(self, states, motion_ids):
        for mid, (_, actual) in self.entries.items():
            local = (motion_ids == mid).nonzero(as_tuple=True)[0]
            if len(local):
                initial = ResetState.from_robot_state(actual[-1:])
                for field in ("root_pos", "root_rot", "root_vel", "root_ang_vel", "dof_pos", "dof_vel"):
                    getattr(states, field)[local] = getattr(initial, field)
        return states

    def restore_context(self, env, env_ids, motion_ids):
        for mid, (data, actual) in self.entries.items():
            ids = env_ids[motion_ids == mid]
            if not len(ids):
                continue
            history = data["initial_history"]
            previous = torch.tensor(history[-1]["inputs"]["historical_actions"], device=self.device)
            env._current_raw_action[ids] = previous
            env._current_processed_action[ids] = previous
            if env.state_history is not None:
                slots = env.state_history.num_history_steps + 1
                if len(history) < slots:
                    raise ValueError(f"Example needs {slots} history frames; select a later start")
                order = torch.arange(len(history)-1, len(history)-slots-1, -1, device=self.device)
                kwargs = {attr: getattr(actual, attr)[order].unsqueeze(0).expand(len(ids), -1, *shape).clone()
                          for _, (attr, shape) in FIELDS.items()}
                offset = env.respawn_root_offset[ids]
                kwargs["rigid_body_pos"] += offset[:, None, None, :]
                # Slot 1 is the previous-action observation; slot 0 becomes slot 1 next tick.
                action_indices = [len(history)-1] + [len(history)-i for i in range(1, slots)]
                actions = torch.tensor([history[i]["inputs"]["historical_actions"] for i in action_indices], device=self.device)
                env.state_history.reset_from_states(
                    env_ids=ids, **kwargs,
                    ground_heights=offset[:, 2:3].expand(-1, slots),
                    body_contacts=actual.rigid_body_contacts[order][:, env.contact_body_ids].unsqueeze(0).expand(len(ids), -1, -1),
                    actions=actions.unsqueeze(0).expand(len(ids), -1, -1),
                )
            stamina = torch.tensor(history[-1]["inputs"]["body_stamina"], device=self.device)
            if env._extended_observations_enabled:
                env.set_body_stamina(stamina.unsqueeze(0).expand(len(ids), -1), ids)
            elif not torch.allclose(stamina, torch.ones_like(stamina)):
                raise ValueError("Captured stamina requires an experiment with stamina observations")
