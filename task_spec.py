from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskSpec:
    family: str = "pick_place"
    robot: str = "franka_emika_panda"
    simulator: str = "mujoco-4.1.0"
    control_api: str = "panda-cartesian-ik-v1"
    source_role: str = "source_cube"
    target_role: str = "target_pad"
    attributes: dict[str, Any] = field(default_factory=dict)

    def reuse_key(self) -> tuple[str, ...]:
        # Colours, positions and other instance-level parameters are intentionally
        # excluded: they should not require a different program if the task family
        # and robot-control interface are unchanged.
        return (
            self.family,
            self.robot,
            self.simulator,
            self.control_api,
            self.source_role,
            self.target_role,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
