from __future__ import annotations

from typing import Any

import numpy as np

from skills.common import PickPlaceConfig, move_to


def execute(
    robot: Any,
    object_position: Any,
    config: PickPlaceConfig,
) -> dict[str, Any]:
    source = np.asarray(object_position, dtype=np.float64)
    if source.shape != (3,):
        raise ValueError("object_position must have shape (3,)")

    target = source.copy()
    target[2] += config.grasp_offset

    success = move_to(robot, target, config)

    if success:
        robot.set_gripper(False, steps=config.gripper_steps)
        if config.wait_steps > 0:
            robot.wait(steps=config.wait_steps)

    return {
        "skill": "grasp",
        "success": success,
        "target_position": target.tolist(),
    }