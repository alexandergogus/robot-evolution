from __future__ import annotations

from typing import Any

import numpy as np

from skills.common import PickPlaceConfig, move_to


def execute(
    robot: Any,
    goal_position: Any,
    config: PickPlaceConfig,
) -> dict[str, Any]:
    goal = np.asarray(goal_position, dtype=np.float64)
    if goal.shape != (3,):
        raise ValueError("goal_position must have shape (3,)")

    target = goal.copy()
    target[2] += config.release_offset

    success = move_to(robot, target, config)

    if success:
        robot.set_gripper(True, steps=config.gripper_steps)
        if config.wait_steps > 0:
            robot.wait(steps=config.wait_steps)

    return {
        "skill": "place",
        "success": success,
        "target_position": target.tolist(),
    }