from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from skills.common import PickPlaceConfig, move_to
from skill_composer import PickPlaceComposer

# This identity is fixed for this experiment.
SKILL_NAME = "place_object"

SKILL_MODULES = {
    "approach_object": "skills.approach",
    "grasp_object": "skills.grasp",
    "lift_object": "skills.lift",
    "transport_object": "skills.transport",
    "place_object": "skills.place",
}

# EVOLVE-BLOCK-START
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

# EVOLVE-BLOCK-END


def solve(robot: Any, task=None):
    """Inject exactly one candidate skill into the normal composer."""
    module = importlib.import_module(SKILL_MODULES[SKILL_NAME])
    original_execute = module.execute

    try:
        module.execute = execute
        composer = PickPlaceComposer(min_success_rate=0.8)
        return composer.solve(robot, task=task)
    finally:
        module.execute = original_execute
