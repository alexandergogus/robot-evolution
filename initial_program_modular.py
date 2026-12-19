from __future__ import annotations

from skill_composer import PickPlaceComposer
from skills.common import HAND_ORIENTATION_WXYZ, PickPlaceConfig


# EVOLVE-BLOCK-START
# These task-level controller parameters remain available to OpenEvolve.
APPROACH_HEIGHT = 0.12
GRASP_OFFSET = -0.0171
LIFT_HEIGHT = 0.14
RELEASE_OFFSET = -0.0171
MOVE_STEPS = 300
GRIPPER_STEPS = 150
WAIT_STEPS = 0
HAND_ORIENTATION = HAND_ORIENTATION_WXYZ
# EVOLVE-BLOCK-END


def solve(robot, task=None):
    config = PickPlaceConfig(
        approach_height=APPROACH_HEIGHT,
        grasp_offset=GRASP_OFFSET,
        lift_height=LIFT_HEIGHT,
        release_offset=RELEASE_OFFSET,
        move_steps=MOVE_STEPS,
        gripper_steps=GRIPPER_STEPS,
        wait_steps=WAIT_STEPS,
        orientation_wxyz=HAND_ORIENTATION,
    )
    return PickPlaceComposer(config=config, min_success_rate=0.8).solve(robot, task=task)
