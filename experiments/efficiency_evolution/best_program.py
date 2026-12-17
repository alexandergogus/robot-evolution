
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

MOVE_STEPS = 300  # faster moves – still enough for accurate positioning
GRIPPER_STEPS = 150  # quicker open/close actions
WAIT_STEPS = 0  # no unnecessary pause after the task

HAND_ORIENTATION_WXYZ = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]


def build_waypoints(source_position, target_position):
    source = np.asarray(source_position, dtype=np.float64)
    target = np.asarray(target_position, dtype=np.float64)

    return [
        source + np.array([0.0, 0.0, APPROACH_HEIGHT]),
        source + np.array([0.0, 0.0, GRASP_OFFSET]),
        source + np.array([0.0, 0.0, LIFT_HEIGHT]),
        target + np.array([0.0, 0.0, LIFT_HEIGHT]),
        target + np.array([0.0, 0.0, RELEASE_OFFSET]),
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
            waypoint.tolist(),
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

        elif index == 4:
            robot.set_gripper(
                opened=True,
                steps=GRIPPER_STEPS,
            )

    # Removed final wait to improve overall efficiency.
    # robot.wait(steps=WAIT_STEPS)

    return {
        "success": True,
        "task_family": task.get("family", "pick_place"),
    }

# EVOLVE-BLOCK-END
