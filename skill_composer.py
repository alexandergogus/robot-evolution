from __future__ import annotations

import importlib
from typing import Any

from skill_library import SkillLibrary
from skills.common import PickPlaceConfig
from skill_selector import REQUIRED_PICK_PLACE_SKILLS, SkillSelector


class SkillCompositionError(RuntimeError):
    pass


class PickPlaceComposer:
    """Compose selected, hash-validated skill implementations in task order."""

    def __init__(
        self,
        config: PickPlaceConfig | None = None,
        library: SkillLibrary | None = None,
        min_success_rate: float = 0.8,
    ) -> None:
        self.config = config or PickPlaceConfig()
        self.library = library or SkillLibrary()
        self.selector = SkillSelector(self.library, min_success_rate=min_success_rate)

    @staticmethod
    def _load_execute(record: dict[str, Any]):
        module_name = record.get("module")
        if not isinstance(module_name, str) or not module_name.startswith("skills."):
            raise SkillCompositionError(f"Invalid skill module in registry: {module_name!r}")
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise SkillCompositionError(f"Cannot import {module_name}: {exc}") from exc
        function_name = record.get("entrypoint", "execute")
        function = getattr(module, function_name, None)
        if not callable(function):
            raise SkillCompositionError(
                f"Skill {record.get('name')} has no callable {function_name}() in {module_name}"
            )
        return function

    def solve(self, robot: Any, task: dict[str, Any] | None = None) -> dict[str, Any]:
        task = task or {}
        task_family = task.get("family", "pick_place")
        observation = robot.get_observation()
        if "source_position" not in observation or "target_position" not in observation:
            raise KeyError(
                "The current debug robot API must provide source_position and target_position."
            )

        records = self.selector.select(task_family=task_family)
        records_by_name = {record["name"]: record for record in records}
        if set(records_by_name) != set(REQUIRED_PICK_PLACE_SKILLS):
            raise SkillCompositionError("Selected skill set does not match the task requirements")

        positions = {
            "approach_object": observation["source_position"],
            "grasp_object": observation["source_position"],
            "lift_object": observation["source_position"],
            "transport_object": observation["target_position"],
            "place_object": observation["target_position"],
        }
        completed: list[str] = []
        for index, name in enumerate(REQUIRED_PICK_PLACE_SKILLS):
            record = records_by_name[name]
            execute = self._load_execute(record)
            try:
                result = execute(robot, positions[name], self.config)
            except Exception as exc:
                return {
                    "success": False,
                    "failed_skill": name,
                    "failed_waypoint": index,
                    "completed_skills": completed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "task_family": task_family,
                }
            if not isinstance(result, dict) or not bool(result.get("success", False)):
                return {
                    "success": False,
                    "failed_skill": name,
                    "failed_waypoint": index,
                    "completed_skills": completed,
                    "skill_result": result,
                    "task_family": task_family,
                }
            completed.append(name)

        return {
            "success": True,
            "completed_skills": completed,
            "skill_ids": {name: records_by_name[name]["skill_id"] for name in REQUIRED_PICK_PLACE_SKILLS},
            "task_family": task_family,
        }
