from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

HAND_ORIENTATION_WXYZ = (
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
)


@dataclass(frozen=True)
class PickPlaceConfig:
    approach_height: float = 0.12
    grasp_offset: float = -0.0171
    lift_height: float = 0.14
    release_offset: float = -0.0171
    move_steps: int = 300
    gripper_steps: int = 150
    wait_steps: int = 0
    orientation_wxyz: tuple[float, float, float, float] = HAND_ORIENTATION_WXYZ


def move_to(robot: Any, position: Any, config: PickPlaceConfig) -> bool:
    """Use the project's public Cartesian robot API."""
    target = np.asarray(position, dtype=np.float64)
    if target.shape != (3,):
        raise ValueError(f"Expected a 3D target position, got shape {target.shape}")
    return bool(
        robot.move_ee(
            target.tolist(),
            steps=config.move_steps,
            orientation_wxyz=list(config.orientation_wxyz),
        )
    )
