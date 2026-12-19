from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SKILLS_ROOT = (PROJECT_ROOT / "skills").resolve()

SKILL_SPECS: dict[str, dict[str, Any]] = {
    "approach_object": {
        "module": "skills.approach",
        "description": "Open the gripper and move above the source object.",
        "preconditions": ["source pose estimate is available", "robot is in a reachable configuration"],
        "effects": ["end effector is above source object", "gripper is open"],
        "parameters": ["object_position", "approach_height"],
    },
    "grasp_object": {
        "module": "skills.grasp",
        "description": "Descend to the grasp pose and close the gripper.",
        "preconditions": ["end effector is above source object", "gripper is open"],
        "effects": ["gripper is commanded closed at grasp pose"],
        "parameters": ["object_position", "grasp_offset"],
    },
    "lift_object": {
        "module": "skills.lift",
        "description": "Lift the grasped object vertically.",
        "preconditions": ["object is grasped"],
        "effects": ["object is lifted above the table"],
        "parameters": ["object_position", "lift_height"],
    },
    "transport_object": {
        "module": "skills.transport",
        "description": "Transport the grasped object above the target region.",
        "preconditions": ["object is lifted"],
        "effects": ["object is above target region"],
        "parameters": ["target_position", "lift_height"],
    },
    "place_object": {
        "module": "skills.place",
        "description": "Lower the object and open the gripper.",
        "preconditions": ["object is above target region"],
        "effects": ["gripper is commanded open at target pose"],
        "parameters": ["target_position", "release_offset"],
    },
}


class SkillLibrary:
    """Persistent registry of separately implemented and validated skills."""

    def __init__(self, root: str | Path = "skill_library") -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if not self.index_path.exists():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read skill index: {self.index_path}") from exc
        if not isinstance(data, list):
            raise RuntimeError("Skill index must contain a JSON list")
        return data

    def _write(self, records: list[dict[str, Any]]) -> None:
        temporary = self.index_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.index_path)

    @staticmethod
    def _hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _safe_skill_path(source_path: str | Path) -> Path:
        source = Path(source_path).resolve()
        try:
            source.relative_to(SKILLS_ROOT)
        except ValueError as exc:
            raise ValueError(f"Skill implementation must be inside {SKILLS_ROOT}: {source}") from exc
        if not source.is_file() or source.suffix != ".py":
            raise FileNotFoundError(f"Skill source must be an existing .py file: {source}")
        return source

    def register(
        self,
        name: str,
        source_path: str | Path,
        success_rate: float,
        metrics: dict[str, Any],
        task_family: str = "pick_place",
    ) -> str:
        if name not in SKILL_SPECS:
            raise KeyError(f"Unknown skill name: {name}")
        source = self._safe_skill_path(source_path)
        success_rate = float(success_rate)
        if not 0.0 <= success_rate <= 1.0:
            raise ValueError("success_rate must be in [0, 1]")

        spec = SKILL_SPECS[name]
        expected_path = (PROJECT_ROOT / (spec["module"].replace(".", "/") + ".py")).resolve()
        if source != expected_path:
            raise ValueError(
                f"Wrong source file for {name}: expected {expected_path.name}, got {source.name}"
            )

        digest = self._hash(source)
        skill_id = hashlib.sha256(
            f"{name}:{task_family}:{digest}".encode("utf-8")
        ).hexdigest()[:16]
        record = {
            "skill_id": skill_id,
            "name": name,
            "task_family": task_family,
            "module": spec["module"],
            "entrypoint": "execute",
            "source_path": str(source),
            "sha256": digest,
            "success_rate": success_rate,
            "metrics": metrics,
            "description": spec["description"],
            "preconditions": spec["preconditions"],
            "effects": spec["effects"],
            "parameters": spec["parameters"],
        }
        records = [r for r in self._read() if r.get("skill_id") != skill_id]
        records.append(record)
        self._write(records)
        return skill_id

    def retrieve(
        self,
        name: str,
        task_family: str = "pick_place",
        min_success_rate: float = 0.8,
    ) -> dict[str, Any] | None:
        spec = SKILL_SPECS.get(name)
        if spec is None:
            raise KeyError(f"Unknown skill name: {name}")
        candidates: list[dict[str, Any]] = []
        for record in self._read():
            if record.get("name") != name or record.get("task_family") != task_family:
                continue
            if record.get("module") != spec["module"] or record.get("entrypoint") != "execute":
                continue  # Ignore legacy metadata-only registrations.
            try:
                source = self._safe_skill_path(record["source_path"])
            except (KeyError, ValueError, FileNotFoundError):
                continue
            if source != (PROJECT_ROOT / (spec["module"].replace(".", "/") + ".py")).resolve():
                continue
            if self._hash(source) != record.get("sha256"):
                continue  # Never execute a skill that changed after validation.
            if float(record.get("success_rate", 0.0)) < min_success_rate:
                continue
            candidates.append(record)
        if not candidates:
            return None
        return max(candidates, key=lambda r: (float(r["success_rate"]), len(r.get("metrics", {}).get("validation_seeds", []))))

    def list_skills(self) -> list[dict[str, Any]]:
        return self._read()
