"""Assign opposite-facing variants of attack clips to the two character slots."""

from __future__ import annotations

from protomotions.envs.motion_manager.mimic_motion_manager import (
    MimicMotionManager,
)


class PairedAttackMotionManager(MimicMotionManager):
    """Motion manager for 2-character facing combat training (`attacks.pt`).

    `attacks.pt` stores each strike clip as a consecutive pair `(2*k, 2*k + 1)`:
    - Even index `2*k`: Character 0 placed at `x = -0.45 m`, facing `+X` (`yaw = 0`).
    - Odd index `2*k + 1`: Character 1 placed at `x = +0.45 m`, facing `-X` (`yaw = pi`).

    When resetting character slots `env_ids`, this manager pairs character slot `0`
    (even `env_id`) with the even clip and character slot `1` (odd `env_id`) with
    the corresponding odd clip so the two characters face and strike each other.
    """

    def sample_motions(self, env_ids, new_motion_ids=None) -> None:
        if new_motion_ids is None:
            new_motion_ids = self.sample_n_motion_ids(len(env_ids))
        else:
            new_motion_ids = new_motion_ids.clone()
            random = new_motion_ids < 0
            new_motion_ids[random] = self.sample_n_motion_ids(
                int(random.sum())
            )

        new_motion_ids = (new_motion_ids // 2) * 2 + (env_ids % 2)
        if self.motion_lib.num_motions() % 2:
            raise ValueError(
                "Paired attack library must contain complete orientation pairs"
            )
        super().sample_motions(env_ids, new_motion_ids)
