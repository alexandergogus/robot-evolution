from __future__ import annotations

from typing import Any

from skill_library import SkillLibrary

REQUIRED_PICK_PLACE_SKILLS = (
    "approach_object",
    "grasp_object",
    "lift_object",
    "transport_object",
    "place_object",
)


class SkillSelectionError(RuntimeError):
    pass


class SkillSelector:
    def __init__(self, library: SkillLibrary, min_success_rate: float = 0.8) -> None:
        if not 0.0 <= min_success_rate <= 1.0:
            raise ValueError("min_success_rate must be in [0, 1]")
        self.library = library
        self.min_success_rate = float(min_success_rate)

    def select(self, task_family: str = "pick_place") -> list[dict[str, Any]]:
        selected = []
        missing = []
        for name in REQUIRED_PICK_PLACE_SKILLS:
            record = self.library.retrieve(
                name=name,
                task_family=task_family,
                min_success_rate=self.min_success_rate,
            )
            if record is None:
                missing.append(name)
            else:
                selected.append(record)
        if missing:
            raise SkillSelectionError(
                "No validated executable implementation for: " + ", ".join(missing)
                + ". Run register_skills.py after validating the skill modules."
            )
        return selected
