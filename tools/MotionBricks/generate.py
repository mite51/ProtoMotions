"""Local SOMA step generator. Use --sample PATH to bake a standalone Unity reference."""
import argparse
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

PROJECT = Path(__file__).resolve().parents[2]
CACHE = PROJECT / "Library/MotionBricks"
RUNTIME = Path(__file__).resolve().parent / "vendor"
sys.pycache_prefix = str(CACHE / "pycache")
sys.path.insert(0, str(RUNTIME))
wp.config.kernel_cache_dir = str(CACHE / "warp")

from motionbricks.io.bvh import load_bvh  # noqa: E402
from motionbricks.io.usd import load_skeleton_from_usd  # noqa: E402
from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file  # noqa: E402
from motionbricks.model.soma.contract import SOMA_N1_FP32_ONNX_PATH  # noqa: E402
from motionbricks.model.soma.engine import MotionBricksSOMAEngine  # noqa: E402
from motionbricks.model.config import MotionBricksInferenceConfig  # noqa: E402

# Hips, spine and neck chains differ between SOMA and SMPL. Knuckles inherit the wrist.
BONES = {"Pelvis": "Hips", "Torso": "Spine1", "Spine": "Spine2", "Chest": "Chest",
         "Neck": "Neck1", "Head": "Head"}
for side, prefix in (("L_", "Left"), ("R_", "Right")):
    for target, source in zip(("Hip", "Knee", "Ankle", "Toe", "Thorax", "Shoulder",
                               "Elbow", "Wrist", "Hand"),
                              ("Leg", "Shin", "Foot", "ToeBase", "Shoulder", "Arm",
                               "ForeArm", "Hand", "Hand"), strict=True):
        BONES[side + target] = prefix + source

# SOMA +Z forward, +X left, +Y up -> MJCF +X forward, +Y left, +Z up.
BASIS = np.eye(3)[[2, 0, 1]]


def world_pose(local, parents):
    matrices = Rotation.from_quat(local[..., 3:].reshape(-1, 4)).as_matrix().reshape(*local.shape[:2], 3, 3)
    positions = local[..., :3].astype(float).copy()
    for i, p in enumerate(parents):
        if p >= 0:
            positions[:, i] = positions[:, p] + (matrices[:, p] @ positions[:, i, :, None])[..., 0]
            matrices[:, i] = matrices[:, p] @ matrices[:, i]
    return positions, matrices


class Retarget:
    def __init__(self, skeleton):
        mjcf = PROJECT / "Assets/Physics/smpl_humanoid.xml"
        if not mjcf.is_file():
            mjcf = PROJECT / "protomotions/data/assets/mjcf/smpl_humanoid.xml"
        root = ET.parse(mjcf).find("worldbody/body")
        bodies = list(root.iter("body"))
        self.names = [b.get("name") for b in bodies]
        self.parents = [-1] * len(bodies)
        for p, body in enumerate(bodies):
            for child in body.findall("body"):
                self.parents[bodies.index(child)] = p
        self.offsets = np.array([np.fromstring(b.get("pos"), sep=" ") for b in bodies])
        self.foot_geoms = {
            b.get("name"): [np.fromstring(b.find("geom").get(key), sep=" ") for key in ("pos", "size")]
            for b in bodies if b.get("name").endswith(("Toe", "Ankle"))
        }
        self.ids = [skeleton.joint_names.index(BONES[name]) for name in self.names]
        self.source_parents = skeleton.parent_indices.numpy()
        pos, rot = world_pose(skeleton.reference_local_transforms.numpy()[None], self.source_parents)
        self.rest_inv = rot[0, self.ids].transpose(0, 2, 1)
        # Match each long bone's anatomical direction in the SOMA bind pose (arms lowered)
        # to its direction in the SMPL bind pose (arms out).
        self.bind = np.tile(np.eye(3), (len(bodies), 1, 1))
        for side in ("L_", "R_"):
            for a, b in (("Shoulder", "Elbow"), ("Elbow", "Wrist"), ("Hip", "Knee"),
                         ("Knee", "Ankle"), ("Ankle", "Toe")):
                i, j = (self.names.index(side + n) for n in (a, b))
                src = BASIS @ (pos[0, self.ids[j]] - pos[0, self.ids[i]])
                dst = self.offsets[j]
                self.bind[i] = Rotation.align_vectors([src / np.linalg.norm(src)],
                                                       [dst / np.linalg.norm(dst)])[0].as_matrix()
            wrist = self.names.index(side + "Wrist")
            self.bind[wrist:wrist + 2] = self.bind[self.names.index(side + "Elbow")]

    def from_physics(self, frames, idle_pose, hip_height_offset):
        """Invert the SMPL retarget on the measured joints. Input XY is relative to the last pelvis."""
        roots = np.array([frame["root"] for frame in frames], dtype=float)
        quats = np.array([frame["rotations"] for frame in frames], dtype=float)
        if roots.shape != (4, 3) or quats.shape != (4, 24, 4):
            raise ValueError("Expected four physical SMPL poses in policy order.")
        if not np.isfinite(roots).all() or not np.isfinite(quats).all():
            raise ValueError("Nonfinite physical recovery pose.")
        smpl = Rotation.from_quat(quats.reshape(-1, 4)).as_matrix().reshape(4, 24, 3, 3)
        desired = BASIS.T @ smpl @ self.bind.transpose(0, 2, 1) @ BASIS @ self.rest_inv.transpose(0, 2, 1)
        poses = np.repeat(idle_pose[None], 4, axis=0)
        roots[:, 2] += hip_height_offset
        poses[:, 0, :3] = roots @ BASIS
        # Extra SOMA spine, face and finger joints retain their local idle rotation.
        # The two SMPL knuckles share a SOMA wrist, whose orientation comes from the wrist itself.
        mapped = {j: i for i, j in enumerate(self.ids) if not self.names[i].endswith("_Hand")}
        world = np.empty((4, len(self.source_parents), 3, 3))
        for j, parent in enumerate(self.source_parents):
            parent_rot = np.eye(3) if parent < 0 else world[:, parent]
            if j in mapped:
                world[:, j] = desired[:, mapped[j]]
                local = np.swapaxes(parent_rot, -1, -2) @ world[:, j]
                poses[:, j, 3:] = Rotation.from_matrix(local).as_quat()
            else:
                world[:, j] = parent_rot @ Rotation.from_quat(poses[:, j, 3:]).as_matrix()
        return poses

    def foot_gap(self, pos, rot, offsets=None, inflate=0.):
        """Per-frame clearance between the left and right foot boxes (metres, character scale).

        The largest separating-axis gap over all four ankle/toe box pairs: a lower bound on the true distance that is
        exact for face-to-face contact. Negative is the penetration depth.
        offsets: optional [frames, 2, 3] translation of the left and right foot, to test a correction before applying it.
        inflate: grow every box by this fraction of its size on all sides except the inner one (the side facing the other
            foot), whose face stays put. Toe, heel, outer side and top get margin; feet passing inner side to inner
            side, as in a forward walk, do not.
        """
        boxes = []
        for index, side in enumerate(("L_", "R_")):
            feet = []
            for name in ("Ankle", "Toe"):
                j = self.names.index(side + name)
                center, half = self.foot_geoms[side + name]
                if inflate > 0:
                    # Body-local +Y is the character's left: the left foot's inner side is -Y, the right foot's +Y.
                    outward = 1. if index == 0 else -1.
                    center = center + np.array([0., outward * half[1] * inflate, 0.])
                    half = half * (1. + inflate)
                centre = pos[:, j] + rot[:, j] @ center
                if offsets is not None:
                    centre = centre + offsets[:, index]
                feet.append((centre, rot[:, j] * half[None, None, :]))  # columns: half axes
            boxes.append(feet)
        sep = np.full(len(pos), np.inf)
        for ca, ha in boxes[0]:
            for cb, hb in boxes[1]:
                ua, ub = ha / np.linalg.norm(ha, axis=1, keepdims=True), hb / np.linalg.norm(hb, axis=1, keepdims=True)
                axes = [ua[:, :, k] for k in range(3)] + [ub[:, :, k] for k in range(3)]
                axes += [np.cross(ua[:, :, i], ub[:, :, k]) for i in range(3) for k in range(3)]
                best = np.full(len(pos), -np.inf)
                for axis in axes:
                    length = np.linalg.norm(axis, axis=1)
                    valid = length > 1e-6
                    axis = axis / np.where(valid, length, 1.)[:, None]
                    ra = np.abs(np.einsum("fi,fij->fj", axis, ha)).sum(axis=1)
                    rb = np.abs(np.einsum("fi,fij->fj", axis, hb)).sum(axis=1)
                    gap = np.abs(np.einsum("fi,fi->f", axis, cb - ca)) - ra - rb
                    best = np.where(valid, np.maximum(best, gap), best)
                sep = np.minimum(sep, best)
        return sep

    def separate_feet(self, pos, rot, contacts, inflate, facing=None):
        """Keep the inflated foot boxes (see foot_gap) from touching, steering the foot that moves.

        The whole planned clip is known before it plays, so every swing is checked against the other foot over its
        full path, not extrapolated from the current velocity, and corrected from liftoff:
        - A swing that would pass too close detours sideways to its own path (perpendicular to the liftoff-to-landing
          direction, on the side away from the other foot), along an arc that starts at liftoff, peaks near the
          closest approach and returns by landing. A strafing foot therefore goes around the planted foot, in front
          of or behind it, instead of being pushed back the way it came.
        - A foot that would land too close to the other planted foot lands farther from it, and keeps that offset
          for its whole stance, so planted feet never slide.
        Frame 0 is never moved, so the clip still starts at the measured pose. A forward walk, whose feet pass close
        side by side but well apart front to back, is not touched.
        contacts: predicted [frames, 4] contacts (left heel, left toe, right heel, right toe), 0..1.
        """
        n = len(pos)
        offsets = np.zeros((n, 2, 3))
        if n < 3 or self.foot_gap(pos, rot, inflate=inflate).min() >= 0.:
            return
        if facing is None:
            heading = rot[:, 0, :2, 0].mean(axis=0)
            facing = np.arctan2(heading[1], heading[0])
        forward = np.array([np.cos(facing), np.sin(facing), 0.])
        up = np.array([0., 0., 1.])
        legs = [[self.names.index(side + name) for name in ("Hip", "Knee", "Ankle", "Toe")] for side in ("L_", "R_")]
        midfoot = np.stack([pos[:, [ankle, toe]].mean(axis=1) for _, _, ankle, toe in legs], axis=1)
        midfoot[..., 2] = 0.
        support = np.clip(np.stack([contacts[:, :2].max(axis=1), contacts[:, 2:].max(axis=1)], axis=1), 0., 1.)
        padded = np.pad(support, ((1, 1), (0, 0)), mode="edge")
        planted = (padded[:-2] + 2 * support + padded[2:]) / 4 > .5
        phases = []
        for side in range(2):
            for a, b in np.flatnonzero(np.diff(np.r_[False, planted[:, side], False])).reshape(-1, 2):
                phases.append((a, 0, side, a, b))  # stance
            for a, b in np.flatnonzero(np.diff(np.r_[True, planted[:, side], True])).reshape(-1, 2):
                phases.append((a, 1, side, a, b))  # swing

        def clearance(frames):
            return self.foot_gap(pos[frames], rot[frames], offsets[frames], inflate)

        def smallest(frames, side, shape, direction, limit=.12):
            """Smallest amplitude of shape * direction on this foot that keeps the boxes apart over these frames."""
            def clear(amplitude):
                saved = offsets[frames, side].copy()
                offsets[frames, side] += amplitude * shape[:, None] * direction
                ok = clearance(frames).min() >= 0.
                offsets[frames, side] = saved
                return ok
            if clear(0.):
                return 0.
            if not clear(limit):
                return limit
            low, high = 0., limit
            for _ in range(10):
                mid = .5 * (low + high)
                if clear(mid):
                    high = mid
                else:
                    low = mid
            return high

        def smoothstep(x):
            x = np.clip(x, 0., 1.)
            return x * x * (3. - 2. * x)

        def away_from_other(frames, side, own_offset):
            other = 1 - side
            away = ((midfoot[frames, side] + own_offset) - (midfoot[frames, other] + offsets[frames, other])).mean(axis=0)
            away[2] = 0.
            if np.linalg.norm(away) < 1e-3:
                away = np.cross(up, forward) * (1. if side == 0 else -1.)
            return away / np.linalg.norm(away)

        # In time order: stances settle where a foot lands, then swings blend between their stances and detour.
        for _, kind, side, a, b in sorted(phases):
            other = 1 - side
            frames = np.arange(a, b)
            if kind == 0:
                if a == 0:
                    continue  # the stance the clip starts in stays where it is
                # Arrive with the landing offset the swing chose; correct only if still too close in double support.
                offsets[a:b, side] = offsets[a - 1, side]
                both = frames[planted[frames, other]]
                if len(both) == 0 or clearance(both).min() >= 0.:
                    continue
                away = away_from_other(both, side, offsets[both, side])
                offsets[a:b, side] += smallest(both, side, np.ones(len(both)), away) * away
                continue
            # Swing: blend from the offset it lifts off with to the one it lands with. The landing is checked ahead
            # of time, over the end of the swing and the first frames on the ground: if the foot would come down
            # too close to the other foot (planted or just lifting), it lands farther from it. A sideways detour
            # can't fix a landing, and would balloon trying.
            before = offsets[a - 1, side].copy() if a > 0 else np.zeros(3)
            after = before.copy()
            # Corrections go sideways to the swing's own travel (liftoff to landing), on the side away from the
            # other foot. A foot that barely travels is moved straight away from the other foot instead.
            lift, land = max(a - 1, 0), min(b, n - 1)
            travel = midfoot[land, side] - midfoot[lift, side]

            def sideways(check, own_offset):
                if np.linalg.norm(travel) < .02:
                    return away_from_other(check, side, own_offset)
                normal = np.cross(up, travel / np.linalg.norm(travel))
                towards = ((midfoot[check, side] + own_offset) - (midfoot[check, other] + offsets[check, other])).mean(axis=0)
                side_of_path = normal @ towards
                if abs(side_of_path) < .01:
                    side_of_path = normal @ forward  # straight through the other foot: pass in front of it
                return normal * (1. if side_of_path >= 0 else -1.)

            if b < n:
                tail = max(2, round(.3 * (b - a)))
                landing = np.arange(max(a, b - tail), min(n, b + tail))
                if len(landing):
                    saved = offsets[landing, side].copy()
                    offsets[landing, side] = before
                    if clearance(landing).min() < 0.:
                        # Prefer landing staggered beside the other foot (sideways to the travel, so the step keeps its
                        # length). When the feet are in line that costs a foot length plus the gap, so a diagonal, or
                        # landing short (straight away from the other foot), is used when it needs far less offset.
                        perpendicular = sideways(landing, before)
                        straight = away_from_other(landing, side, before)
                        diagonal = perpendicular + straight
                        diagonal = diagonal / np.linalg.norm(diagonal) if np.linalg.norm(diagonal) > 1e-3 else perpendicular
                        hold = np.ones(len(landing))
                        options = [(smallest(landing, side, hold, d) * cost, smallest(landing, side, hold, d), d)
                                   for d, cost in ((perpendicular, 1.), (diagonal, 1.4), (straight, 2.5))]
                        _, amplitude, away = min(options, key=lambda option: option[0])
                        after = before + amplitude * away
                    offsets[landing, side] = saved
            # Reach the landing offset by the start of the checked tail, then hold it into the stance.
            t = (frames - a + 1) / max(b - tail - a + 1, 1) if b < n else (frames - a + 1) / (b - a + 1)
            offsets[a:b, side] = before + smoothstep(t)[:, None] * (after - before)
            if a == 0:
                offsets[0, side] = 0.
            gaps = clearance(frames)
            if gaps.min() >= 0.:
                continue
            # Detour sideways to the swing's own travel, away from the other foot at the closest approach.
            closest = frames[np.argmin(gaps)]
            normal = sideways(np.array([closest]), offsets[[closest], side])
            # Arc from liftoff to landing that peaks at the closest approach, kept inside the middle of the swing so
            # it never jumps at either end. A swing still under way when the clip ends keeps its detour to the end.
            if b < n:
                peak = float(np.clip(closest, a + .25 * (b - a), a + .75 * (b - a)))
                fall = smoothstep((b - frames) / max(b - peak, 1.))
            else:
                peak = float(max(closest, a + .25 * (b - a)))
                fall = np.ones(len(frames))
            rise = smoothstep((frames - (a - 1)) / max(peak - (a - 1), 1.))
            shape = np.where(frames <= peak, rise, fall)
            if a == 0:
                shape[0] = 0.
            offsets[a:b, side] += smallest(frames, side, shape, normal) * shape[:, None] * normal
        offsets[0] = 0.
        for side in range(2):
            for frame in range(1, n):
                if np.linalg.norm(offsets[frame, side]) > 1e-4:
                    self.place_ankle(pos, rot, frame, legs[side], offsets[frame, side].copy(), clamp_reach=True)

    def natural_knees(self, pos, rot):
        """Give each knee SMPL's own frontal alignment, keeping every ankle where it was and every foot's orientation.

        SMPL's rest legs are not straight: the thigh slants out and the shin back in, a built-in knock-knee of about 7
        degrees. Matching SOMA's straighter bone directions therefore needs the SMPL knee to hold several degrees of
        sideways (thigh-frame x) rotation, which SMPL motion, and the tracking policy, rarely has. Here that sideways
        component is removed, the bend is re-solved so the hip-to-ankle distance is unchanged, and the thigh is turned
        by the smallest rotation that brings the ankle back onto its planned position.
        """
        frames = len(pos)
        for side in ("L_", "R_"):
            hip, knee, ankle, toe = (self.names.index(side + name) for name in ("Hip", "Knee", "Ankle", "Toe"))
            thigh, shin = self.offsets[knee], self.offsets[ankle]
            reach = np.linalg.norm(pos[:, ankle] - pos[:, hip], axis=1)
            bend = Rotation.from_matrix(np.swapaxes(rot[:, hip], -1, -2) @ rot[:, knee]).as_rotvec()

            def span(flexion):
                local = Rotation.from_rotvec(np.stack([np.zeros_like(flexion), flexion, bend[:, 2]], axis=-1)).as_matrix()
                return np.linalg.norm(thigh + local @ shin, axis=-1)

            # Re-solve the flexion so the leg still spans hip to ankle: a coarse then a fine search near the old value.
            flexion = bend[:, 1].copy()
            for width, steps in ((np.radians(25.), 101), (np.radians(.6), 61)):
                trial = flexion[:, None] + np.linspace(-width, width, steps)[None, :]
                lengths = np.stack([span(trial[:, j]) for j in range(steps)], axis=1)
                flexion = trial[np.arange(frames), np.argmin(np.abs(lengths - reach[:, None]), axis=1)]
            local = Rotation.from_rotvec(np.stack([np.zeros(frames), flexion, bend[:, 2]], axis=-1)).as_matrix()
            # Turn the thigh by the smallest rotation that points the new leg at the planned ankle.
            leg = np.einsum("fij,fj->fi", rot[:, hip], thigh + local @ shin)
            goal = pos[:, ankle] - pos[:, hip]
            axis = np.cross(leg, goal)
            sine = np.linalg.norm(axis, axis=1)
            angle = np.arctan2(sine, (leg * goal).sum(1))
            axis = np.where(sine[:, None] > 1e-9, axis / np.maximum(sine, 1e-9)[:, None], 0.)
            rot[:, hip] = Rotation.from_rotvec(axis * angle[:, None]).as_matrix() @ rot[:, hip]
            rot[:, knee] = rot[:, hip] @ local
            pos[:, knee] = pos[:, hip] + rot[:, hip] @ thigh
            pos[:, ankle] = pos[:, knee] + rot[:, knee] @ shin
            pos[:, toe] = pos[:, ankle] + rot[:, ankle] @ self.offsets[toe]

    def lift_swing_feet(self, pos, rot, rate, lift):
        """Add clearance during single-foot travel, bending the existing two-link leg in its knee plane."""
        legs = [[self.names.index(side + name) for name in ("Hip", "Knee", "Ankle", "Toe")]
                for side in ("L_", "R_")]
        # Smooth travel of the midfoot so small contact jitters don't produce extra steps.
        xy = np.stack([pos[:, [ankle, toe], :2].mean(axis=1) for _, _, ankle, toe in legs], axis=1)
        speed = np.linalg.norm(np.gradient(xy, axis=0), axis=-1) * rate
        padded = np.pad(speed, ((1, 1), (0, 0)), mode="edge")
        speed = (padded[:-2] + 2 * speed + padded[2:]) / 4
        for side, (hip, knee, ankle, toe) in enumerate(legs):
            moving = (speed[:, side] > .12) & (speed[:, side] > speed[:, 1 - side] + .06)
            edges = np.flatnonzero(np.diff(np.r_[False, moving, False]))
            for start, stop in edges.reshape(-1, 2):
                if stop - start < 3:
                    continue
                stride = xy[start:stop, side] - xy[start, side]
                travel = np.max(np.linalg.norm(stride, axis=1))
                if travel < .035:
                    continue
                # Ease up and down within the swing. Short shuffles get a proportionately smaller arc.
                arc = min(lift, .55 * travel) * np.sin(np.linspace(0, np.pi, stop - start)) ** 2
                for frame in range(start + 1, stop - 1):
                    delta = np.array([0., 0., arc[frame - start]])
                    self.place_ankle(pos, rot, frame, (hip, knee, ankle, toe), delta)

    @staticmethod
    def place_ankle(pos, rot, frame, leg, delta, clamp_reach=False):
        hip, knee, ankle, toe = leg
        joints = pos[frame]
        upper = joints[knee] - joints[hip]
        lower = joints[ankle] - joints[knee]
        reach = joints[ankle] + delta - joints[hip]
        distance = np.linalg.norm(reach)
        a, b = np.linalg.norm(upper), np.linalg.norm(lower)
        if distance < 1e-6:
            return
        axis = reach / distance
        if not abs(a - b) < distance < a + b:
            if not clamp_reach:
                return
            distance = np.clip(distance, abs(a - b) + 1e-6, a + b - 1e-6)
            reach = axis * distance
            delta = reach - upper - lower
        # Use the original bend plane. A straight knee bends toward the fighter's forward axis.
        old_axis = (upper + lower) / np.linalg.norm(upper + lower)
        bend = upper - old_axis * (upper @ old_axis)
        if np.linalg.norm(bend) < .015:
            bend = rot[frame, hip, :, 0]
        bend = bend - axis * (bend @ axis)
        bend_length = np.linalg.norm(bend)
        if bend_length < 1e-6:
            return
        along = (distance ** 2 + a ** 2 - b ** 2) / (2 * distance)
        new_upper = axis * along + bend * (np.sqrt(max(0., a ** 2 - along ** 2)) / bend_length)
        for joint, old, new in ((hip, upper, new_upper), (knee, lower, reach - new_upper)):
            cross = np.cross(old, new)
            length = np.linalg.norm(cross)
            if length > 1e-9:
                turn = Rotation.from_rotvec(cross * (np.arctan2(length, old @ new) / length))
                rot[frame, joint] = turn.as_matrix() @ rot[frame, joint]
        joints[knee] = joints[hip] + new_upper
        joints[[ankle, toe]] += delta

    def short_step(self, pos, rot, lift, weight):
        """Guide the generated legs through two transfers with one supporting foot at a time."""
        legs = [[self.names.index(side + name) for name in ("Hip", "Knee", "Ankle", "Toe")]
                for side in ("L_", "R_")]
        midfeet = np.stack([pos[:, [ankle, toe]].mean(axis=1) for _, _, ankle, toe in legs], axis=1)
        travel = pos[-1, 0, :2] - pos[0, 0, :2]
        stride = np.linalg.norm(travel)
        if stride < .01 or len(pos) < 5:
            return
        # Step outward with the leading foot. An already lifted foot finishes its swing first.
        across = midfeet[0, 0, :2] - midfeet[0, 1, :2]
        soles = []
        for _, _, ankle, toe in legs:
            bottoms = []
            for joint in (ankle, toe):
                center, half = self.foot_geoms[self.names[joint]]
                vertical = rot[:, joint, 2]
                bottoms.append(pos[:, joint, 2] + vertical @ center - np.abs(vertical) @ half)
            soles.append(np.minimum(*bottoms))
        height_difference = soles[0][0] - soles[1][0]
        if abs(height_difference) > .025:
            lead = 0 if height_difference > 0 else 1
        else:
            lead = 0 if across @ travel >= 0 else 1
        lateral = across / max(np.linalg.norm(across), 1e-6)
        t = np.linspace(0., 1., len(pos))
        phases = [np.clip((t - (.05 if side == lead else .50)) / .45, 0., 1.) for side in range(2)]
        swings = [np.sin(np.pi * phase) ** 2 for phase in phases]
        shift = weight * min(.055, stride * .2)
        pos[:, :, :2] += (shift * (swings[1] - swings[0])[:, None] * lateral)[:, None, :]
        lower = .25 * shift * (swings[0] + swings[1])
        pos[:, :, 2] -= lower[:, None]
        for side, leg in enumerate(legs):
            phase = phases[side]
            progress = phase ** 2 * (3 - 2 * phase)
            _, _, ankle, toe = leg
            contact = midfeet[0, side, :2] + progress[:, None] * (midfeet[-1, side, :2] - midfeet[0, side, :2])
            clearance = soles[side][0] + progress * (soles[side][-1] - soles[side][0])
            clearance += swings[side] * min(.045 + lift, stride * .6)
            delta = np.zeros((len(t), 3))
            delta[:, :2] = contact - pos[:, [ankle, toe], :2].mean(axis=1)
            # Account for the pelvis shift when finding the bottom of the rotated foot boxes.
            delta[:, 2] = clearance - (soles[side] - lower)
            for frame in range(1, len(t) - 1):
                self.place_ankle(pos, rot, frame, leg, weight * delta[frame], clamp_reach=True)

    def bake(self, poses, height_offset=None, rate=30, foot_lift=0., short_step_weight=0., facing=None,
             contacts=None, foot_inflate=0.):
        source_pos, source_rot = world_pose(poses, self.source_parents)
        rot = BASIS @ source_rot[:, self.ids] @ self.rest_inv @ BASIS.T @ self.bind
        pos = np.zeros(rot.shape[:2] + (3,))
        pos[:, 0] = source_pos[:, 0] @ BASIS.T
        pos[:, 0, :2] -= pos[0, 0, :2].copy()
        for i, p in enumerate(self.parents[1:], 1):
            pos[:, i] = pos[:, p] + (rot[:, p] @ self.offsets[i])
        self.natural_knees(pos, rot)
        if foot_inflate > 0 and contacts is not None:
            self.separate_feet(pos, rot, contacts, foot_inflate, facing)
        if foot_lift > 0 and short_step_weight < 1:
            self.lift_swing_feet(pos, rot, rate, foot_lift * (1 - short_step_weight))
        if short_step_weight > 0:
            self.short_step(pos, rot, foot_lift, short_step_weight)
        local = rot.copy()
        for i, p in enumerate(self.parents[1:], 1):
            local[:, i] = rot[:, p].transpose(0, 2, 1) @ rot[:, i]
        if height_offset is None:
            # Calibrate from the standing idle. Recovery segments can begin and end lying down.
            floor = []
            for name, (center, half) in self.foot_geoms.items():
                i = self.names.index(name)
                axis = rot[0, i, 2]
                floor.append(pos[0, i, 2] + axis @ center - abs(axis) @ half)
            height_offset = min(floor)
        pos[..., 2] -= height_offset

        def velocity(matrices):
            delta = matrices[1:] @ matrices[:-1].transpose(0, 1, 3, 2)
            v = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(*delta.shape[:2], 3) * rate
            return np.concatenate([v, np.zeros_like(v[:1])])

        n = len(poses)
        def export(a):
            return a.round(6).tolist()
        fields = dict(positions=pos, rotations=Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(n, -1, 4),
                      velocities=np.diff(pos, axis=0, append=pos[-1:]) * rate, angular_velocities=velocity(rot),
                      dof_pos=Rotation.from_matrix(local[:, 1:].reshape(-1, 3, 3)).as_rotvec().reshape(n, 69),
                      dof_vel=velocity(local[:, 1:]).reshape(n, 69))
        return dict(metadata=dict(clip_name="MotionBricks step", sample_rate=rate, frame_count=n,
                                  motion_length=(n-1)/rate, bone_names=self.names),
                    frames=[dict(time=i/rate, **{k: export(v[i]) for k, v in fields.items()}) for i in range(n)])


def widen_stance(goal, parents, forward, legs, width, leg_length):
    """Spread the target feet apart by `width` metres in total, opening each hip about the body's forward axis.

    goal: SOMA poses [n, joints, 7]. forward: unit SOMA vector. legs: (hip, foot) joint pairs, left then right.
    Only the hip and foot joints change: the feet keep their world orientation, so they stay flat, and the hips
    lower by the height the opened legs lose, so the feet stay on the floor.
    """
    if width <= 0:
        return goal
    theta = float(np.arcsin(min(.4, .5 * width / leg_length)))
    _, world = world_pose(goal, parents)
    goal = goal.copy()
    # A positive turn about forward swings a hanging leg toward the character's left.
    for (hip, foot), sign in zip(legs, (1., -1.), strict=True):
        turn = Rotation.from_rotvec(forward * (sign * theta)).as_matrix()
        # The hip and everything below it turn together; the foot's own world orientation is restored.
        goal[:, hip, 3:] = Rotation.from_matrix(np.swapaxes(world[:, parents[hip]], -1, -2) @ turn @ world[:, hip]).as_quat()
        goal[:, foot, 3:] = Rotation.from_matrix(np.swapaxes(turn @ world[:, parents[foot]], -1, -2) @ world[:, foot]).as_quat()
    goal[:, 0, 1] -= leg_length * (1. - np.cos(theta))
    return goal


def resample_poses(poses, indices):
    """Interpolate local translations and shortest-arc quaternions at fractional frame indices."""
    lo = np.floor(indices).astype(int)
    a, b = poses[lo], poses[np.minimum(lo + 1, len(poses) - 1)]
    t = (indices - lo)[:, None, None]
    xyz = (1 - t) * a[..., :3] + t * b[..., :3]
    qa, qb = a[..., 3:], b[..., 3:]
    qb = np.where((qa * qb).sum(axis=-1, keepdims=True) < 0, -qb, qb)
    q = (1 - t) * qa + t * qb
    return np.concatenate((xyz, q / np.linalg.norm(q, axis=-1, keepdims=True)), axis=-1).astype(np.float32)


def resample_contacts(contacts, indices):
    """Linearly interpolate per-frame foot contacts at fractional frame indices."""
    lo = np.floor(indices).astype(int)
    hi = np.minimum(lo + 1, len(contacts) - 1)
    t = (indices - lo)[:, None]
    return (1 - t) * contacts[lo] + t * contacts[hi]


def faceup_landmarks(data, mapper, idle_pose, hip_offset):
    # Source frame numbers mark changes of support in the working 24 Hz get-up.
    # Four nearby poses condition the motion through each landmark, including its velocity.
    guided_rise = []
    rate = data["metadata"]["sample_rate"]
    origin = np.array(data["frames"][0]["positions"][0][:2])
    for index, label in ((20, "Set shoulders"), (32, "Prepare elbows"), (41, "Brace forearms"), (49, "Tuck knees"),
                         (58, "Press through hands"), (68, "Shift hips toward feet"),
                         (76, "Transfer weight to feet"), (86, "Extend legs"), (100, "Stand")):
        window = data["frames"][index:index + 4]
        anchors = []
        for frame in window:
            root = np.array(frame["positions"][0])
            root[:2] -= origin
            anchors.append(dict(root=root, rotations=frame["rotations"]))
        token = mapper.from_physics(anchors, idle_pose, hip_offset)
        token = resample_poses(token, np.arange(4) * rate / 30)
        guided_rise.append((round(index * 30 / rate), label, token))
    return guided_rise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    skeleton = load_skeleton_from_usd(get_asset_file("human", "soma_base_skel_minimal_no_root.usd"),
                                      SOMA_SKELETON_PRIM_PATH)
    idle = load_bvh(str(RUNTIME / "assets/motions/soma/locomotion/idle/idle_loop_001__A268.bvh"), skeleton)
    mapper = Retarget(skeleton)
    # SOMA joints from the first spine joint up (spine, neck, head, arms, hands): the upper body.
    torso = skeleton.joint_names.index(BONES["Torso"])
    upper_body = np.zeros(len(mapper.source_parents), dtype=bool)
    for _ in range(2):  # twice, in case a child is listed before its parent
        for j, parent in enumerate(mapper.source_parents):
            upper_body[j] = j == torso or (parent >= 0 and upper_body[parent])
    # SOMA arm chains (thorax down to the fingers): the part a held upper body keeps in a walk.
    thoraxes = {skeleton.joint_names.index(BONES[side + "Thorax"]) for side in ("L_", "R_")}
    arms = np.zeros(len(mapper.source_parents), dtype=bool)
    for _ in range(2):
        for j, parent in enumerate(mapper.source_parents):
            arms[j] = j in thoraxes or (parent >= 0 and arms[parent])
    with MotionBricksSOMAEngine(SOMA_N1_FP32_ONNX_PATH, cache_dir=CACHE / "plans") as engine, wp.ScopedStream(engine.stream):
        context = engine.create_input(skeleton)
        target = engine.create_input(skeleton)
        output = engine.create_output(skeleton)
        idle_frame = wp.empty_like(skeleton.reference_local_transforms)
        idle.sample(0., idle_frame, stream=engine.stream)
        idle_pose = idle_frame.numpy()
        idle_pose[0, [0, 2]] = 0
        # Idle hips orientation and the idle's heading about SOMA +Y (0 = facing +Z, i.e. MJCF +X), for canonical
        # targets. The hips joint's own axes are not the body's: its local +Z points to the character's left in the
        # rest pose. So the forward is measured through the rest pose (rest faces world +Z).
        idle_hips = Rotation.from_quat(idle_pose[0, 3:])
        _, rest_world = world_pose(skeleton.reference_local_transforms.numpy()[None], mapper.source_parents)
        rest_hips = Rotation.from_matrix(rest_world[0, 0])
        idle_forward = (idle_hips * rest_hips.inv()).apply([0., 0., 1.])
        idle_hips_yaw = float(np.arctan2(idle_forward[0], idle_forward[2]))
        # Hip and foot joints per side (left, right), and the idle leg length from hip to ankle, for strafe stances.
        stance_legs = [tuple(skeleton.joint_names.index(BONES[side + name]) for name in ("Hip", "Ankle"))
                       for side in ("L_", "R_")]
        idle_world_pos, _ = world_pose(idle_pose[None], mapper.source_parents)
        leg_length = float(np.linalg.norm(idle_world_pos[0, stance_legs[0][0]] - idle_world_pos[0, stance_legs[0][1]]))

        stand_config = MotionBricksInferenceConfig(allowed_token_counts=(16,))
        short_config = MotionBricksInferenceConfig(allowed_token_counts=(6, 7, 8))
        locomotion_configs = {}
        # The SOMA and SMPL standing hips have different heights above their foot boxes.
        idle_smpl = mapper.bake(np.repeat(idle_pose[None], 2, axis=0))
        hip_offset = idle_pose[0, 1] - idle_smpl["frames"][0]["positions"][0][2]
        ground_poses = {}
        rise_guides = {}
        guided_rise = []
        for side in ("faceup", "facedown"):
            template = PROJECT / f"Assets/BakedAnimations/getup_{side}.json"
            if not template.is_file():
                continue
            data = json.loads(template.read_text(encoding="utf-8-sig"))
            if data["metadata"]["bone_names"] != mapper.names:
                raise ValueError(f"Unexpected body order in {template}")
            first = data["frames"][0]
            # Use the matching floor pose to settle the physical fighter before measuring the rise.
            guide = dict(root=[0, 0, max(.10, first["positions"][0][2])], rotations=first["rotations"])
            ground_poses[side] = mapper.from_physics([guide] * 4, idle_pose, hip_offset)[-1]
            if side == "faceup":
                guided_rise = faceup_landmarks(data, mapper, idle_pose, hip_offset)
                continue
            support = next(f for f in data["frames"] if f["positions"][0][2] >= .36)
            support_frame = dict(root=support["positions"][0], rotations=support["rotations"])
            rise_guides[side] = mapper.from_physics([support_frame] * 4, idle_pose, hip_offset)[-1]

        latest = {}

        def segment(history, goal, config=None):
            context.update_from_poses(wp.array(history, dtype=wp.transform), stream=engine.stream)
            target.update_from_poses(wp.array(goal, dtype=wp.transform), stream=engine.stream)
            engine.generate_animation(context, target, output, config=config)
            engine.synchronize()
            # Predicted foot contacts of the latest segment (left heel, left toe, right heel, right toe).
            latest["contacts"] = output.foot_contacts.numpy()[:output.num_frames]
            return output.poses[:output.num_frames].numpy()

        def generate(x, y, frames=None, recovery=None, side=None, movement=None):
            if not np.isfinite([x, y]).all() or (movement is None and np.hypot(x, y) > 4):
                raise ValueError("Target must be within four metres of the reference.")
            goal = (ground_poses[side] if recovery == "settle" else idle_pose).copy()
            goal[0, [2, 0]] += (x, y)
            history = (np.repeat(idle_pose[None], 4, 0) if frames is None else
                       mapper.from_physics(frames, idle_pose, hip_offset))
            if movement is not None and movement.get("mode") == "locomotion":
                # Continuous walk/run segment. Four target poses spaced by the desired velocity: the motion
                # arrives at the first one still moving. A fixed token count keeps the segment at the
                # requested duration, so the speed comes from the distance instead of time stretching.
                goal = mapper.from_physics(movement["target"], idle_pose, hip_offset)
                if movement.get("facing") is not None:
                    # Canonical target body. A target shaped like the measured body feeds tracking errors back
                    # into the next segment (hunch, hip twist, knee and foot twist compound every replan), so
                    # only the root position and velocity come from the measurement. The hips are the idle hips
                    # turned to the requested facing, at idle height; legs, spine, neck and head are the idle's. The
                    # measured arms are kept only when they are being held (the spine stays canonical either way,
                    # so the generated walk can lean and counter-rotate against the hips).
                    canonical = ~arms if not movement.get("relaxUpperBody") else np.ones_like(arms)
                    canonical[0] = False
                    goal[:, canonical, 3:] = idle_pose[canonical, 3:]
                    turn = Rotation.from_rotvec([0., float(movement["facing"]) - idle_hips_yaw, 0.])
                    goal[:, 0, 3:] = (turn * idle_hips).as_quat()
                    goal[:, 0, 1] = idle_pose[0, 1]
                    gait = movement.get("gait")
                    weight = float(np.clip(gait.get("weight", 0.), 0., 1.)) if gait else 0.
                    if weight > 0:
                        # Gait reference: four consecutive poses of a walk/jog/run clip at the stride phase this
                        # segment should end on, already turned to the facing. A standing idle target moving at speed
                        # reads as a fast walk; the clip's legs, spine and arm swing make the model plan that gait.
                        # It is a fixed authored pose, so it doesn't feed tracking errors back either. Held arms stay.
                        styled = mapper.from_physics(gait["poses"], idle_pose, hip_offset)
                        blend = np.ones_like(arms) if movement.get("relaxUpperBody") else ~arms
                        a, b = goal[:, blend, 3:], styled[:, blend, 3:]
                        b = np.where((a * b).sum(axis=-1, keepdims=True) < 0, -b, b)
                        mixed = (1 - weight) * a + weight * b
                        goal[:, blend, 3:] = mixed / np.linalg.norm(mixed, axis=-1, keepdims=True)
                        goal[:, 0, 1] = (1 - weight) * goal[:, 0, 1] + weight * styled[:, 0, 1]
                    # Strafing: a wider target stance, so sideways steps don't bring the feet together.
                    # Scaled by how sideways the target travel is to the facing (0 forward/back, 1 pure strafe).
                    facing = float(movement["facing"])
                    travel = np.array(movement["target"][-1]["root"][:2], float) - np.array(movement["target"][0]["root"][:2], float)
                    length = np.linalg.norm(travel)
                    sideways = abs(np.sin(np.arctan2(travel[1], travel[0]) - facing)) if length > 1e-3 else 0.
                    width = float(np.clip(movement.get("strafeStance", 0.), 0., .25)) * sideways
                    goal = widen_stance(goal, mapper.source_parents, np.array([np.sin(facing), 0., np.cos(facing)]),
                                        stance_legs, width, leg_length)
                elif movement.get("relaxUpperBody"):
                    # Relaxed upright upper body (the idle's local joint rotations): the model then walks with a
                    # natural arm swing instead of steering every segment into the measured guard.
                    goal[:, upper_body, 3:] = idle_pose[upper_body, 3:]
                count = int(movement["count"])
                tokens = int(np.clip(round(count / 4), 6, 16))
                config = locomotion_configs.setdefault(tokens, MotionBricksInferenceConfig(allowed_token_counts=(tokens,)))
                motion = segment(history, goal, config)
                contacts = latest["contacts"]
                if len(motion) != count:
                    indices = np.linspace(0, len(motion) - 1, count)
                    motion = resample_poses(motion, indices)
                    contacts = resample_contacts(contacts, indices)
                lift = float(np.clip(movement.get("footLift", 0.), 0., .15))
                inflate = float(np.clip(movement.get("footInflate", 0.), 0., .5))
                return mapper.bake(motion, height_offset=hip_offset, rate=movement["rate"], foot_lift=lift,
                                   facing=movement.get("facing"), contacts=contacts, foot_inflate=inflate)
            if movement is not None:
                end = movement["endPose"]
                goal = mapper.from_physics([end] * 4, idle_pose, hip_offset)[-1]
                step_count = max(1, int(np.ceil(np.hypot(x, y) / 1.25)))
                start = history[-1, 0, :3].copy()
                pieces, contact_pieces = [], []
                for i in range(1, step_count + 1):
                    waypoint = goal.copy()
                    waypoint[0, :3] = start + (goal[0, :3] - start) * (i / step_count)
                    part = segment(history, waypoint, short_config if movement.get("catchStep") else None)
                    pieces.append(part if i == 1 else part[1:])
                    contact_pieces.append(latest["contacts"] if i == 1 else latest["contacts"][1:])
                    history = part[-4:]
                motion = np.concatenate(pieces)
                indices = np.linspace(0, len(motion) - 1, movement["count"])
                poses = resample_poses(motion, indices)
                contacts = resample_contacts(np.concatenate(contact_pieces), indices)
                settle = movement.get("catchStep") or movement.get("settle")
                lift = 0. if settle else np.clip(movement.get("footLift", 0.), 0., .15)
                distance = np.hypot(x, y)
                weight = np.clip((.55 - distance) / .15, 0., 1.)
                # Short-step guidance assumes a step from standing; braking out of momentum skips it.
                weight = 0. if settle else weight ** 2 * (3 - 2 * weight)
                # Short-step guidance places both feet itself, so the foot guard fades out as it takes over.
                inflate = 0. if settle else float(np.clip(movement.get("footInflate", 0.), 0., .5)) * (1. - weight)
                return mapper.bake(poses, height_offset=hip_offset, rate=movement["rate"], foot_lift=lift,
                                   short_step_weight=weight, contacts=contacts, foot_inflate=inflate)
            if recovery == "stand" and side == "faceup":
                pieces = []
                stages = []
                end_tick = 0
                for landmark_tick, label, token in guided_rise:
                    generated = segment(history, token, short_config)
                    ticks = landmark_tick - end_tick
                    part = resample_poses(generated, np.linspace(0, len(generated) - 1, ticks + 1))
                    pieces.append(part if not pieces else part[1:])
                    end_tick = landmark_tick
                    stages.append(dict(end=end_tick / 30, label=label))
                    history = part[-4:]
                clip = mapper.bake(np.concatenate(pieces), height_offset=hip_offset)
                clip["supportStages"] = stages
                return clip
            if recovery == "stand":
                # The model has a 58-frame horizon. Generate through a low support pose so
                # getting the feet under the body and extending the legs have separate windows.
                first = segment(history, rise_guides[side], stand_config)
                second = segment(first[-4:], goal, stand_config)
                poses = np.concatenate((first, second[1:]))
            else:
                poses = segment(history, goal, short_config if recovery == "balance" else None)
            return mapper.bake(poses, height_offset=hip_offset if frames is not None else None)

        sample = generate(0.75, 0)
        if args.sample:
            args.sample.write_text(json.dumps(sample, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            return
        print("MB_READY", flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                response = generate(request["x"], request["y"], request.get("frames"), request.get("recovery"), request.get("side"), request.get("movement"))
                print("MB_CLIP " + json.dumps(response, allow_nan=False, separators=(",", ":")), flush=True)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                print("MB_ERROR " + str(exc), flush=True)


if __name__ == "__main__":
    main()

