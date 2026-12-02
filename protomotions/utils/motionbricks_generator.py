# SPDX-License-Identifier: Apache-2.0
"""Offline MotionBricks trajectory generator matching Unity's ComboTreeMotionProvider.Movement.cs.

Drives tools/MotionBricks/generate.py over its stdin/stdout worker protocol (MB_READY / MB_CLIP)
and replicates Unity's exact conventions:
  - Starting from a stop in canonical SMPL fighting idle poses
  - Step mode (point-to-point steps with short-step guidance and >1.25 m chaining)
  - Continuous Locomotion mode (acceleration-limited velocity planning, 4-frame moving targets,
    strafe stance widening, facing control for strafes/backpedals/turns)
  - Multi-leg in-motion direction transitions (e.g. Left <-> Right, Forward <-> Backward, 90-deg cuts)
  - Two-stage stopping (locomotion braking down to <= 1.0 m/s followed by a settle into the idle pose)
  - Upper-body modes: maintain_upper_body=True (relaxUpperBody=False + LocalGuard/ApplyMovementGuard
    locking L/R_Thorax..Hand relative to Chest) vs maintain_upper_body=False (relaxUpperBody=True,
    natural arm swing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from data.smpl.smpl_joint_names import SMPL_MUJOCO_NAMES
from protomotions.simulator.base_simulator.simulator_state import (
    RobotState,
    StateConversion,
)
from protomotions.utils.baked_animation import complete_smpl_motion

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_PYTHON = ROOT / "Library/MotionBricks/venv/bin/python"
DEFAULT_WORKER_SCRIPT = ROOT / "tools/MotionBricks/generate.py"
SMPL_MJCF_PATH = ROOT / "protomotions/data/assets/mjcf/smpl_humanoid.xml"

# In SMPL_MUJOCO_NAMES order, arm chains start at index 14 (L_Thorax..L_Hand, R_Thorax..R_Hand).
ARM_START = 14
SETTLE_SPEED = 1.0  # m/s threshold before requesting final settle stop


def delta_angle_deg(current: float, target: float) -> float:
    """Shortest signed angle difference (target - current) in degrees in [-180, 180]."""
    diff = (target - current + 180.0) % 360.0 - 180.0
    return diff


def move_towards_angle_deg(current: float, target: float, max_delta: float) -> float:
    """Rotate `current` toward `target` (degrees) by at most `max_delta` degrees."""
    diff = delta_angle_deg(current, target)
    if abs(diff) <= max_delta:
        return current + diff
    return current + math.copysign(max_delta, diff)


def move_towards_vec2(current: np.ndarray, target: np.ndarray, max_delta: float) -> np.ndarray:
    """Ramp 2D vector `current` toward `target` by at most `max_delta`."""
    diff = target - current
    dist = float(np.linalg.norm(diff))
    if dist <= max_delta or dist < 1e-8:
        return target.copy()
    return current + diff * (max_delta / dist)


def load_smpl_kinematics(mjcf_path: Path = SMPL_MJCF_PATH) -> tuple[list[str], list[int], np.ndarray]:
    """Parse body names, parent indices, and rest bone offsets from smpl_humanoid.xml."""
    root = ET.parse(mjcf_path).find("worldbody/body")
    bodies = list(root.iter("body"))
    names = [b.get("name") for b in bodies]
    if names != list(SMPL_MUJOCO_NAMES):
        raise ValueError("MJCF body order does not match SMPL_MUJOCO_NAMES")
    parents = [-1] * len(bodies)
    for p, body in enumerate(bodies):
        for child in body.findall("body"):
            parents[bodies.index(child)] = p
    offsets = np.array([np.fromstring(b.get("pos"), sep=" ") for b in bodies], dtype=np.float64)
    return names, parents, offsets


def recompute_fk_positions(
    root_pos: np.ndarray,
    world_rots: np.ndarray,
    parents: list[int],
    offsets: np.ndarray,
) -> np.ndarray:
    """Rebuild [T, 24, 3] body positions from root_pos [T, 3] and world_rots [T, 24, 4] (xyzw)."""
    t_count = len(root_pos)
    mats = Rotation.from_quat(world_rots.reshape(-1, 4)).as_matrix().reshape(t_count, 24, 3, 3)
    pos = np.zeros((t_count, 24, 3), dtype=np.float64)
    pos[:, 0] = root_pos
    for i in range(1, 24):
        p = parents[i]
        pos[:, i] = pos[:, p] + (mats[:, p] @ offsets[i])
    return pos


@dataclass
class IdleClip:
    """Canonical SMPL idle clip prepared as a starting/ending pose source for MotionBricks."""

    name: str
    source_path: str | None
    fps: float
    positions: np.ndarray  # [T, 24, 3] with frame 0 pelvis XY at (0, 0)
    rotations: np.ndarray  # [T, 24, 4] xyzw world quaternions
    entry_facing_deg: float = 0.0
    start_frame: int = 0
    guard_local_quats: np.ndarray = field(init=False)  # [24, 4] local quats (used for indices 14..23)

    def __post_init__(self) -> None:
        _, parents, _ = load_smpl_kinematics()
        f = int(np.clip(self.start_frame, 0, len(self.positions) - 1))
        rots0 = Rotation.from_quat(self.rotations[f])
        local_quats = np.zeros((24, 4), dtype=np.float64)
        local_quats[:, 3] = 1.0
        for i in range(ARM_START, 24):
            p = parents[i]
            local_rot = rots0[p].inv() * rots0[i]
            local_quats[i] = local_rot.as_quat()
        self.guard_local_quats = local_quats

    def entry_pose(self, facing_deg: float | None = None, xy: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
        """Single SMPL pose dict {'root': [x, y, z], 'rotations': [[qx,qy,qz,qw] x 24]}."""
        f = int(np.clip(self.start_frame, 0, len(self.positions) - 1))
        root_z = float(self.positions[f, 0, 2])
        rots = self.rotations[f].copy()
        if facing_deg is not None:
            turn_deg = delta_angle_deg(self.entry_facing_deg, facing_deg)
            if abs(turn_deg) > 1e-6:
                turn = Rotation.from_euler("z", turn_deg, degrees=True)
                rots = (turn * Rotation.from_quat(rots)).as_quat()
        return {
            "root": [float(xy[0]), float(xy[1]), root_z],
            "rotations": np.round(rots, 6).tolist(),
        }

    def context_frames(self, hold: bool = True) -> list[dict[str, Any]]:
        """Four context poses in SMPL clip space with the newest pelvis XY at (0, 0)."""
        if hold or len(self.positions) < 4:
            pose = self.entry_pose(facing_deg=self.entry_facing_deg, xy=(0.0, 0.0))
            return [pose, pose, pose, pose]
        f = int(np.clip(self.start_frame, 0, max(0, len(self.positions) - 4)))
        window_pos = self.positions[f : f + 4].copy()
        window_rot = self.rotations[f : f + 4].copy()
        newest_xy = window_pos[-1, 0, :2].copy()
        frames = []
        for k in range(4):
            root = window_pos[k, 0].copy()
            root[:2] -= newest_xy
            frames.append(
                {
                    "root": np.round(root, 6).tolist(),
                    "rotations": np.round(window_rot[k], 6).tolist(),
                }
            )
        return frames


def load_idle_clip(
    path: str | Path,
    name: str | None = None,
    start_frame: int = 0,
    entry_facing_deg: float = 0.0,
) -> IdleClip:
    """Load a canonical SMPL .motion or _baked.json clip as an IdleClip."""
    p = Path(path)
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        fps = float(data["metadata"]["sample_rate"])
        pos = np.array([f["positions"] for f in data["frames"]], dtype=np.float64)
        rot = np.array([f["rotations"] for f in data["frames"]], dtype=np.float64)
    else:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        fps = float(raw["fps"])
        pos = raw["rigid_body_pos"].detach().cpu().numpy().astype(np.float64)
        rot = raw["rigid_body_rot"].detach().cpu().numpy().astype(np.float64)
    f = int(np.clip(start_frame, 0, len(pos) - 1))
    origin_xy = pos[f, 0, :2].copy()
    pos = pos.copy()
    pos[:, :, :2] -= origin_xy[None, None, :]
    clip_name = name or p.stem
    return IdleClip(
        name=clip_name,
        source_path=str(p),
        fps=fps,
        positions=pos,
        rotations=rot,
        entry_facing_deg=entry_facing_deg,
        start_frame=f,
    )


def apply_movement_guard(
    positions: np.ndarray,
    rotations: np.ndarray,
    guard_local_quats: np.ndarray,
    parents: list[int],
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-apply held arm rotations (indices 14..23) relative to Chest (11), matching ApplyMovementGuard."""
    pos = positions.copy()
    rot = rotations.copy()
    for i in range(ARM_START, 24):
        p = parents[i]
        parent_rot = Rotation.from_quat(rot[:, p])
        local_rot = Rotation.from_quat(guard_local_quats[i])
        world_rot = parent_rot * local_rot
        rot[:, i] = world_rot.as_quat()
        pos[:, i] = pos[:, p] + parent_rot.apply(offsets[i])
    return pos, rot


def join_segments(
    prev_pos: np.ndarray,
    prev_rot: np.ndarray,
    next_pos: np.ndarray,
    next_rot: np.ndarray,
    parents: list[int],
    offsets: np.ndarray,
    join_frames: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate next segment to prev[-1]'s XY and smoothly blend over `join_frames` (0.10 s at 30 Hz)."""
    shifted_pos = next_pos.copy()
    xy_offset = prev_pos[-1, 0, :2] - shifted_pos[0, 0, :2]
    shifted_pos[:, :, :2] += xy_offset[None, None, :]
    blended_rot = next_rot.copy()

    n_next = len(shifted_pos)
    actual_join = min(join_frames, n_next - 1)
    if actual_join > 0:
        # Compute rotational discrepancy at frame 0 and fade it out over `actual_join` frames
        r_prev = Rotation.from_quat(prev_rot[-1])  # 24 rotations
        r_next0 = Rotation.from_quat(blended_rot[0])  # 24 rotations
        r_err0 = r_prev * r_next0.inv()
        pos_err0 = prev_pos[-1, 0] - shifted_pos[0, 0]

        for f in range(actual_join + 1):
            u = f / float(actual_join)
            # Smoothstep fade from 1.0 (full correction at frame 0) to 0.0 (no correction at actual_join)
            fade = 1.0 - (u * u * (3.0 - 2.0 * u))
            shifted_pos[f, 0] += fade * pos_err0
            for b in range(24):
                slerp = Slerp([0.0, 1.0], Rotation.concatenate([Rotation.identity(), r_err0[b]]))
                corr = slerp([fade])[0]
                blended_rot[f, b] = (corr * Rotation.from_quat(blended_rot[f, b])).as_quat()

        shifted_pos[: actual_join + 1] = recompute_fk_positions(
            shifted_pos[: actual_join + 1, 0],
            blended_rot[: actual_join + 1],
            parents,
            offsets,
        )

    # Frame 0 of `next` is at the same timestamp as `prev[-1]`, so concatenate `next[1:]`
    full_pos = np.concatenate([prev_pos, shifted_pos[1:]], axis=0)
    full_rot = np.concatenate([prev_rot, blended_rot[1:]], axis=0)
    return full_pos, full_rot


class MotionBricksWorker:
    """Persistent client for tools/MotionBricks/generate.py using the MB_READY / MB_CLIP protocol."""

    def __init__(
        self,
        python_exe: str | Path | None = None,
        script_path: str | Path | None = None,
    ) -> None:
        self.python_exe = Path(
            python_exe
            or os.environ.get("MOTIONBRICKS_PYTHON", str(DEFAULT_WORKER_PYTHON))
        )
        self.script_path = Path(script_path or DEFAULT_WORKER_SCRIPT)
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.python_exe.is_file():
            raise FileNotFoundError(f"MotionBricks Python not found: {self.python_exe}")
        if not self.script_path.is_file():
            raise FileNotFoundError(f"MotionBricks generate.py not found: {self.script_path}")

        self._proc = subprocess.Popen(
            [str(self.python_exe), "-u", str(self.script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MotionBricks worker exited before MB_READY:\n{stderr}")
            if line.strip() == "MB_READY":
                break

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        while True:
            reply = self._proc.stdout.readline()
            if not reply:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MotionBricks worker closed stdout unexpectedly:\n{stderr}")
            reply = reply.strip()
            if reply.startswith("MB_CLIP "):
                return json.loads(reply[8:])
            if reply.startswith("MB_ERROR "):
                raise RuntimeError(f"MotionBricks worker error: {reply[9:]}")

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> "MotionBricksWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


@dataclass(frozen=True)
class LocomotionLeg:
    """One movement leg in a continuous locomotion or transition trajectory.

    Attributes:
        direction_deg: World travel direction in degrees relative to initial facing (+X = 0, +Y/Left = 90,
            -Y/Right = -90, -X/Backward = 180).
        distance: Desired travel distance in metres for this leg.
        speed: Desired locomotion speed in m/s (e.g. 1.5 for walk, 2.8 for jog/run).
        face_movement: If True, turn character facing toward the travel velocity at `turn_rate_deg`.
            If False, turn/hold character facing at `target_facing_deg` (for strafes, backing up, angled guards).
        target_facing_deg: Target facing yaw in degrees when `face_movement` is False.
    """

    direction_deg: float
    distance: float
    speed: float = 1.5
    face_movement: bool = False
    target_facing_deg: float = 0.0


def _extract_pos_rot(baked_clip: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    frames = baked_clip["frames"]
    pos = np.array([f["positions"] for f in frames], dtype=np.float64)
    rot = np.array([f["rotations"] for f in frames], dtype=np.float64)
    return pos, rot


def _build_history_from_arrays(pos: np.ndarray, rot: np.ndarray, end_idx: int) -> list[dict[str, Any]]:
    """Build 4 context poses ending at `end_idx` (inclusive), with XY relative to `pos[end_idx, 0, :2]`."""
    idxs = [max(0, end_idx - 3 + j) for j in range(4)]
    origin_xy = pos[end_idx, 0, :2].copy()
    frames = []
    for k in idxs:
        root = pos[k, 0].copy()
        root[:2] -= origin_xy
        frames.append(
            {
                "root": np.round(root, 6).tolist(),
                "rotations": np.round(rot[k], 6).tolist(),
            }
        )
    return frames


class UnityMovementPlanner:
    """Generates SMPL reference trajectories matching ComboTreeMotionProvider.Movement.cs."""

    def __init__(self, worker: MotionBricksWorker, rate: float = 30.0) -> None:
        self.worker = worker
        self.rate = float(rate)
        self.names, self.parents, self.offsets = load_smpl_kinematics()

    def _finalize_state(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        idle: IdleClip,
        maintain_upper_body: bool,
        preroll_frames: int = 0,
        postroll_frames: int = 0,
    ) -> RobotState:
        """Apply optional upper-body guard, add optional pre/post-roll, and compute full RobotState."""
        if preroll_frames > 0:
            pre_pos = np.repeat(pos[:1], preroll_frames, axis=0)
            pre_rot = np.repeat(rot[:1], preroll_frames, axis=0)
            pos = np.concatenate([pre_pos, pos], axis=0)
            rot = np.concatenate([pre_rot, rot], axis=0)
        if postroll_frames > 0:
            post_pos = np.repeat(pos[-1:], postroll_frames, axis=0)
            post_rot = np.repeat(rot[-1:], postroll_frames, axis=0)
            pos = np.concatenate([pos, post_pos], axis=0)
            rot = np.concatenate([rot, post_rot], axis=0)

        if maintain_upper_body:
            pos, rot = apply_movement_guard(
                pos, rot, idle.guard_local_quats, self.parents, self.offsets
            )

        # Ensure exact FK consistency across all bodies
        pos = recompute_fk_positions(pos[:, 0], rot, self.parents, self.offsets)
        # Zero initial pelvis XY
        pos[:, :, :2] -= pos[0, 0, :2].copy()

        state = RobotState(
            rigid_body_pos=torch.tensor(pos, dtype=torch.float32),
            rigid_body_rot=torch.tensor(rot, dtype=torch.float32),
            state_conversion=StateConversion.COMMON,
            fps=self.rate,
        )
        return complete_smpl_motion(state)

    def generate_step(
        self,
        idle: IdleClip,
        direction_deg: float,
        distance: float,
        *,
        end_facing_deg: float | None = None,
        maintain_upper_body: bool = True,
        foot_lift: float = 0.10,
        foot_inflate: float = 0.20,
        count: int | None = None,
        hold_context: bool = True,
        preroll_frames: int = 4,
        postroll_frames: int = 4,
    ) -> tuple[RobotState, dict[str, Any]]:
        """Generate a MotionBricks Step clip matching RequestMovement() in ComboTreeMotionProvider.Movement.cs."""
        if count is None:
            # Matches Unity's 24 frames @ 0.3m, 31 frames @ 0.6m, 41 frames @ 1.0m
            duration = 0.5 + distance / 1.2
            count = max(24, int(round(duration * self.rate)) + 1)

        angle_rad = math.radians(idle.entry_facing_deg + direction_deg)
        target_x = distance * math.cos(angle_rad)
        target_y = distance * math.sin(angle_rad)
        final_facing = idle.entry_facing_deg if end_facing_deg is None else end_facing_deg

        frames = idle.context_frames(hold=hold_context)
        end_pose = idle.entry_pose(facing_deg=final_facing, xy=(target_x, target_y))

        payload = {
            "x": round(target_x, 6),
            "y": round(target_y, 6),
            "frames": frames,
            "recovery": None,
            "side": None,
            "movement": {
                "count": int(count),
                "rate": self.rate,
                "endPose": end_pose,
                "catchStep": False,
                "footLift": float(foot_lift),
                "footInflate": float(foot_inflate),
                "settle": False,
            },
        }
        baked = self.worker.request(payload)
        pos, rot = _extract_pos_rot(baked)

        # Blend frame 0 smoothly from the exact starting idle pose over 3 frames (0.10 s)
        start_f = int(np.clip(idle.start_frame, 0, len(idle.positions) - 1))
        init_pos = idle.positions[start_f : start_f + 1].copy()
        init_rot = idle.rotations[start_f : start_f + 1].copy()
        pos, rot = join_segments(init_pos, init_rot, pos, rot, self.parents, self.offsets, join_frames=3)

        state = self._finalize_state(
            pos,
            rot,
            idle,
            maintain_upper_body=maintain_upper_body,
            preroll_frames=preroll_frames,
            postroll_frames=postroll_frames,
        )
        meta = {
            "mode": "step",
            "idle": idle.name,
            "direction_deg": direction_deg,
            "distance_m": distance,
            "end_facing_deg": final_facing,
            "maintain_upper_body": maintain_upper_body,
            "frame_count": int( len(state.rigid_body_pos) ),
        }
        return state, meta

    def generate_locomotion(
        self,
        idle: IdleClip,
        legs: list[LocomotionLeg],
        *,
        maintain_upper_body: bool = True,
        acceleration: float = 3.0,
        turn_rate_deg: float = 240.0,
        horizon_s: float = 1.2,
        replan_s: float = 0.6,
        foot_lift: float = 0.05,
        strafe_stance: float = 0.08,
        foot_inflate: float = 0.20,
        hold_context: bool = True,
        stop_at_end: bool = True,
        preroll_frames: int = 4,
        postroll_frames: int = 4,
    ) -> tuple[RobotState, dict[str, Any]]:
        """Generate a single- or multi-leg locomotion trajectory with acceleration ramping and settle stop."""
        if not legs:
            raise ValueError("At least one LocomotionLeg is required")

        horizon_frames = int(np.clip(round(horizon_s * self.rate), 24, 64))
        # Align horizon_frames to a multiple of 4 (4 frames per token in MotionBricks)
        horizon_frames = int(np.clip(round(horizon_frames / 4) * 4, 24, 64))
        replan_frames = int(np.clip(round(replan_s * self.rate), 8, horizon_frames - 1))

        start_f = int(np.clip(idle.start_frame, 0, len(idle.positions) - 1))
        traj_pos = idle.positions[start_f : start_f + 1].copy()
        traj_rot = idle.rotations[start_f : start_f + 1].copy()

        history = idle.context_frames(hold=hold_context)
        command_vel = np.zeros(2, dtype=np.float64)
        facing_deg = float(idle.entry_facing_deg)
        segment_records: list[dict[str, Any]] = []

        def run_locomotion_segment(
            desired_vel: np.ndarray,
            face_movement: bool,
            target_facing_deg: float,
            seg_frames: int,
            advance_frames: int,
        ) -> float:
            nonlocal traj_pos, traj_rot, history, command_vel, facing_deg
            seg_frames = int(np.clip(round(seg_frames / 4) * 4, 24, 64))
            duration = (seg_frames - 1) / self.rate

            # PlanVelocity with acceleration limit (ComboTreeMotionProvider.Movement.cs lines 584-589)
            v0 = command_vel.copy()
            v_end = move_towards_vec2(v0, desired_vel, acceleration * duration)
            dv_norm = float(np.linalg.norm(desired_vel - v0))
            reach = dv_norm / acceleration if acceleration > 1e-6 else 0.0
            if reach < duration:
                travel_world = (v0 + desired_vel) * (0.5 * reach) + desired_vel * (duration - reach)
            else:
                travel_world = (v0 + v_end) * (0.5 * duration)

            turn_limit = turn_rate_deg * (seg_frames / self.rate)
            if face_movement:
                if np.linalg.norm(v_end) > 0.15:
                    move_yaw = math.degrees(math.atan2(v_end[1], v_end[0]))
                    turn = float(np.clip(delta_angle_deg(facing_deg, move_yaw), -turn_limit, turn_limit))
                else:
                    turn = 0.0
            else:
                turn = float(np.clip(delta_angle_deg(facing_deg, target_facing_deg), -turn_limit, turn_limit))

            turn_rot = Rotation.from_euler("z", turn, degrees=True)
            goal = []
            for j in range(4):
                root_xy = travel_world + v_end * (j / self.rate)
                root_z = float(history[j]["root"][2])
                hist_rots = Rotation.from_quat(history[j]["rotations"])
                turned_rots = (turn_rot * hist_rots).as_quat()
                goal.append(
                    {
                        "root": [round(float(root_xy[0]), 6), round(float(root_xy[1]), 6), round(root_z, 6)],
                        "rotations": np.round(turned_rots, 6).tolist(),
                    }
                )

            clip_facing_rad = math.radians(delta_angle_deg(0.0, facing_deg + turn))
            payload = {
                "x": round(float(travel_world[0]), 6),
                "y": round(float(travel_world[1]), 6),
                "frames": history,
                "recovery": None,
                "side": None,
                "movement": {
                    "mode": "locomotion",
                    "count": seg_frames,
                    "rate": self.rate,
                    "target": goal,
                    "footLift": float(foot_lift),
                    "relaxUpperBody": not maintain_upper_body,
                    "facing": round(clip_facing_rad, 6),
                    "strafeStance": float(strafe_stance),
                    "footInflate": float(foot_inflate),
                    "gait": None,
                },
            }
            baked = self.worker.request(payload)
            seg_pos, seg_rot = _extract_pos_rot(baked)

            advance = int(np.clip(advance_frames, 4, len(seg_pos) - 1))
            kept_pos = seg_pos[: advance + 1]
            kept_rot = seg_rot[: advance + 1]

            prev_xy = traj_pos[-1, 0, :2].copy()
            traj_pos, traj_rot = join_segments(
                traj_pos, traj_rot, kept_pos, kept_rot, self.parents, self.offsets, join_frames=6
            )
            new_xy = traj_pos[-1, 0, :2].copy()
            delta_xy = new_xy - prev_xy
            step_dist = float(np.linalg.norm(delta_xy))
            dir_norm = float(np.linalg.norm(desired_vel))
            along_dist = (
                float(np.dot(delta_xy, desired_vel / dir_norm))
                if dir_norm > 1e-6
                else step_dist
            )

            # Advance command_vel and facing_deg over the played duration (advance / rate)
            played_dt = advance / self.rate
            command_vel = move_towards_vec2(v0, desired_vel, acceleration * played_dt)
            if face_movement:
                if np.linalg.norm(command_vel) > 0.15:
                    move_yaw = math.degrees(math.atan2(command_vel[1], command_vel[0]))
                    facing_deg = move_towards_angle_deg(facing_deg, move_yaw, turn_rate_deg * played_dt)
            else:
                facing_deg = move_towards_angle_deg(facing_deg, target_facing_deg, turn_rate_deg * played_dt)

            history = _build_history_from_arrays(traj_pos, traj_rot, len(traj_pos) - 1)
            segment_records.append(
                {
                    "kind": "locomotion",
                    "seg_frames": seg_frames,
                    "advance_frames": advance,
                    "step_dist_m": round(step_dist, 4),
                    "along_dist_m": round(along_dist, 4),
                    "facing_deg": round(facing_deg, 2),
                }
            )
            return max(0.0, along_dist)

        # Execute each requested leg
        for leg_idx, leg in enumerate(legs):
            is_last_leg = leg_idx == len(legs) - 1
            dir_rad = math.radians(idle.entry_facing_deg + leg.direction_deg)
            desired_vel = np.array([math.cos(dir_rad), math.sin(dir_rad)], dtype=np.float64) * leg.speed

            # If transitioning from an opposing velocity (angle > 90 deg), first brake to the turn apex
            # so a single segment's target does not fold back onto the starting pelvis XY.
            if float(np.dot(command_vel, desired_vel)) < -0.1:
                cur_speed = float(np.linalg.norm(command_vel))
                brake_adv = int(np.clip(math.ceil((cur_speed / acceleration) * self.rate), 10, replan_frames))
                run_locomotion_segment(
                    desired_vel=np.zeros(2, dtype=np.float64),
                    face_movement=leg.face_movement,
                    target_facing_deg=leg.target_facing_deg,
                    seg_frames=28,
                    advance_frames=brake_adv,
                )

            traveled = 0.0
            max_iters = max(2, int(math.ceil(leg.distance / max(0.15, leg.speed * replan_s))) + 6)
            for iter_idx in range(max_iters):
                cur_speed = float(np.linalg.norm(command_vel))
                stop_lead = (cur_speed * cur_speed) / (2.0 * acceleration) if (stop_at_end and is_last_leg and iter_idx > 0) else 0.0
                remaining = leg.distance - stop_lead - traveled
                if remaining <= 0.05:
                    break
                # Estimate how many frames to advance in this step
                avg_speed = max(0.35, 0.5 * (cur_speed + leg.speed))
                needed_frames = int(round((remaining / avg_speed) * self.rate))
                advance = min(replan_frames, max(8, needed_frames))
                step_dist = run_locomotion_segment(
                    desired_vel=desired_vel,
                    face_movement=leg.face_movement,
                    target_facing_deg=leg.target_facing_deg,
                    seg_frames=horizon_frames,
                    advance_frames=advance,
                )
                traveled += step_dist
                if step_dist < 1e-3:
                    break

        if stop_at_end:
            # Stage 1: Brake through locomotion segments until speed <= SETTLE_SPEED (1.0 m/s)
            brake_guards = 0
            while float(np.linalg.norm(command_vel)) > SETTLE_SPEED and brake_guards < 6:
                brake_guards += 1
                excess = float(np.linalg.norm(command_vel)) - SETTLE_SPEED
                brake_advance = int(np.clip(math.ceil((excess / acceleration) * self.rate), 8, replan_frames))
                last_leg = legs[-1]
                run_locomotion_segment(
                    desired_vel=np.zeros(2, dtype=np.float64),
                    face_movement=last_leg.face_movement,
                    target_facing_deg=last_leg.target_facing_deg,
                    seg_frames=24,
                    advance_frames=brake_advance,
                )

            # Stage 2: Request settle into the fighting idle pose turned to `facing_deg`
            if len(traj_pos) >= 4:
                measured_vel = (traj_pos[-1, 0, :2] - traj_pos[-4, 0, :2]) / (3.0 / self.rate)
            else:
                measured_vel = command_vel.copy()
            speed = float(np.linalg.norm(measured_vel))
            carry_dist = min(speed * speed / (2.0 * acceleration), 1.5)
            carry_xy = (measured_vel / speed) * carry_dist if speed > 1e-3 else np.zeros(2, dtype=np.float64)
            settle_count = int(math.ceil((max(0.5, speed / acceleration) + 0.35) * self.rate))
            settle_count = int(np.clip(settle_count, 16, 45))

            end_pose = idle.entry_pose(
                facing_deg=facing_deg,
                xy=(float(carry_xy[0]), float(carry_xy[1])),
            )
            settle_payload = {
                "x": round(float(carry_xy[0]), 6),
                "y": round(float(carry_xy[1]), 6),
                "frames": history,
                "recovery": None,
                "side": None,
                "movement": {
                    "count": settle_count,
                    "rate": self.rate,
                    "endPose": end_pose,
                    "catchStep": False,
                    "footLift": 0.0,
                    "footInflate": 0.0,
                    "settle": True,
                },
            }
            baked_stop = self.worker.request(settle_payload)
            stop_pos, stop_rot = _extract_pos_rot(baked_stop)
            traj_pos, traj_rot = join_segments(
                traj_pos, traj_rot, stop_pos, stop_rot, self.parents, self.offsets, join_frames=3
            )
            segment_records.append(
                {
                    "kind": "settle",
                    "seg_frames": settle_count,
                    "carry_dist_m": round(carry_dist, 4),
                    "facing_deg": round(facing_deg, 2),
                }
            )

        state = self._finalize_state(
            traj_pos,
            traj_rot,
            idle,
            maintain_upper_body=maintain_upper_body,
            preroll_frames=preroll_frames,
            postroll_frames=postroll_frames,
        )
        meta = {
            "mode": "locomotion" if len(legs) == 1 else "transition",
            "idle": idle.name,
            "legs": [
                {
                    "direction_deg": leg.direction_deg,
                    "distance_m": leg.distance,
                    "speed_mps": leg.speed,
                    "face_movement": leg.face_movement,
                    "target_facing_deg": leg.target_facing_deg,
                }
                for leg in legs
            ],
            "maintain_upper_body": maintain_upper_body,
            "segments": segment_records,
            "frame_count": int(len(state.rigid_body_pos)),
        }
        return state, meta
