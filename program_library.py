from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from task_spec import TaskSpec


class ProgramLibrary:
    """Persistent library of validated programs, grouped by task structure."""

    def __init__(self, root: str | Path = "program_library") -> None:
        self.root = Path(root)
        self.programs_dir = self.root / "programs"
        self.index_path = self.root / "index.json"
        self.programs_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read program library: {self.index_path}") from exc
        if not isinstance(data, list):
            raise RuntimeError("Program library index must contain a JSON list")
        return data

    def _write(self, records: list[dict[str, Any]]) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def register(
        self,
        program_path: str | Path,
        task: TaskSpec,
        metrics: dict[str, Any],
    ) -> str:
        source = Path(program_path)
        if not source.is_file():
            raise FileNotFoundError(source)

        success_rate = float(metrics.get("success_rate", 0.0))
        if not 0.0 <= success_rate <= 1.0:
            raise ValueError(f"success_rate must be in [0, 1], got {success_rate}")

        key = task.reuse_key()
        code = source.read_bytes()
        program_id = hashlib.sha256(code + repr(key).encode()).hexdigest()[:16]
        destination = self.programs_dir / f"{program_id}.py"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)

        record = {
            "program_id": program_id,
            "program_path": str(destination.resolve()),
            "task": task.to_dict(),
            "reuse_key": list(key),
            "success_rate": success_rate,
            "metrics": metrics,
        }
        records = [r for r in self._read() if r.get("program_id") != program_id]
        records.append(record)
        self._write(records)
        return program_id

    def find(
        self,
        task: TaskSpec,
        min_success_rate: float = 0.8,
    ) -> dict[str, Any] | None:
        requested_key = list(task.reuse_key())
        candidates = [
            record
            for record in self._read()
            if record.get("reuse_key") == requested_key
            and float(record.get("success_rate", 0.0)) >= min_success_rate
            and Path(record.get("program_path", "")).is_file()
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: float(item.get("success_rate", 0.0)))
