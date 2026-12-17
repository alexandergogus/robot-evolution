
from __future__ import annotations

import numpy as np


# EVOLVE-BLOCK-START
#
# Evolution instructions:
# The entire high-level robot policy is evolvable.
#
# Required entry point:
#     solve(robot, task=None)
#
# Available robot API:
#     robot.get_observation()
#     robot.move_ee(position, steps=500, orientation_wxyz=None)
#     robot.set_gripper(opened, steps=250)
#     robot.wait(steps=100)
#
# The observation contains:
#     source_position
#     target_position
#
# Keep the solve(robot, task=None) interface.
# Use only the public robot API.
# Return a dictionary containing the success field.
#
# The evaluator independently measures physical task success.
#

APPROACH_HEIGHT = 0.12
GRASP_OFFSET = -0.0171
LIFT_HEIGHT = 0.14
RELEASE_OFFSET = -0.0171

MOVE_STEPS = 500
GRIPPER_STEPS = 250
WAIT_STEPS = 180

HAND_ORIENTATION_WXYZ = (0.0, 0.7071067811865476, 0.7071067811865476, 0.0)


def build_waypoints(source_position, target_position):
    # source_position and target_position are (x, y, z) iterables.
    sx, sy, sz = source_position
    tx, ty, tz = target_position
    return [
        [sx, sy, sz + APPROACH_HEIGHT],
        [sx, sy, sz + GRASP_OFFSET],
        [sx, sy, sz + LIFT_HEIGHT],
        [tx, ty, tz + LIFT_HEIGHT],
        [tx, ty, tz + RELEASE_OFFSET],
    ]


def solve(robot, task=None):
    task = task or {}

    observation = robot.get_observation()

    waypoints = build_waypoints(
        observation["source_position"],
        observation["target_position"],
    )

    robot.set_gripper(
        opened=True,
        steps=GRIPPER_STEPS,
    )

    for index, waypoint in enumerate(waypoints):

        reached = robot.move_ee(
            waypoint,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION_WXYZ,
        )

        if not reached:
            return {
                "success": False,
                "failed_waypoint": index,
            }

        if index == 1:
            robot.set_gripper(
                opened=False,
                steps=GRIPPER_STEPS,
            )
            robot.wait(steps=30)  # let fingers settle on the cube

        elif index == 4:
            robot.set_gripper(
                opened=True,
                steps=GRIPPER_STEPS,
            )
            robot.wait(steps=30)  # let the cube settle after release

    robot.wait(steps=WAIT_STEPS)

    return {
        "success": True,
        "task_family": task.get("family", "pick_place"),
    }

# EVOLVE-BLOCK-END
