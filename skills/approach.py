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

    robot.set_gripper(True, steps=config.gripper_steps)

    target = source.copy()
    target[2] += config.approach_height

    success = move_to(robot, target, config)

    return {
        "skill": "approach",
        "success": success,
        "target_position": target.tolist(),
    }