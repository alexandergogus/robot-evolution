
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SKILL_MODULES = {
    "approach_object": "skills.approach",
    "grasp_object": "skills.grasp",
    "lift_object": "skills.lift",
    "transport_object": "skills.transport",
    "place_object": "skills.place",
}


def prepare_candidate(skill_name: str) -> Path:
    if skill_name not in SKILL_MODULES:
        raise ValueError(f"Unknown skill: {skill_name}")

    module_name = SKILL_MODULES[skill_name]
    source_path = ROOT / (module_name.replace(".", "/") + ".py")
    source = source_path.read_text(encoding="utf-8")

    tree = ast.parse(source)
    execute_node = next(
        (
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "execute"
        ),
        None,
    )

    if execute_node is None:
        raise RuntimeError(f"No execute() found in {source_path}")

    execute_source = ast.get_source_segment(source, execute_node)
    if not execute_source:
        raise RuntimeError(f"Cannot extract execute() from {source_path}")

    header = f'''from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from skills.common import PickPlaceConfig, move_to
from skill_composer import PickPlaceComposer

# This identity is fixed for this experiment.
SKILL_NAME = "{skill_name}"

SKILL_MODULES = {{
    "approach_object": "skills.approach",
    "grasp_object": "skills.grasp",
    "lift_object": "skills.lift",
    "transport_object": "skills.transport",
    "place_object": "skills.place",
}}

# EVOLVE-BLOCK-START
'''
    # Evolve only this skill's execute() implementation.
    # Preserve the function signature: execute(robot, position, config).
    # Use the public robot API and skills.common helpers.
    # Do not modify SKILL_NAME, SKILL_MODULES, or solve().
    # Return a dictionary containing a boolean "success" field.
    # Keep the implementation focused on the assigned skill.
    footer = '''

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
'''

    output_dir = ROOT / "evolution_candidates"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"initial_{skill_name}.py"
    output_path.write_text(
        header + execute_source + footer,
        encoding="utf-8",
    )

    return output_path


def main():
    for skill_name in SKILL_MODULES:
        path = prepare_candidate(skill_name)
        print(f"Prepared {skill_name}: {path}")


if __name__ == "__main__":
    main()
