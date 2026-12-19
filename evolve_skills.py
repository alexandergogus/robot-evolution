
from __future__ import annotations

import argparse

import json
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from evaluator import evaluate


SKILLS = {
    "approach": "initial_approach_object.py",
    "grasp": "initial_grasp_object.py",
    "lift": "initial_lift_object.py",
    "transport": "initial_transport_object.py",
    "place": "initial_place_object.py",
}

BASELINE_SCORE = 0.9358549973701026


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", choices=SKILLS, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    try:
        from openevolve import run_evolution
    except ImportError as exc:
        raise SystemExit(
            "OpenEvolve is not installed. Run: pip install openevolve"
        ) from exc

    initial_program = ROOT / "evolution_candidates" / SKILLS[args.skill]

    if not initial_program.exists():
        raise FileNotFoundError(initial_program)

    output_dir = ROOT / "openevolve_skill_runs" / args.skill
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Skill: {args.skill}")
    print(f"Initial candidate: {initial_program}")
    print(f"Iterations: {args.iterations}")
    print(f"Output: {output_dir}")
    print(f"Baseline score: {BASELINE_SCORE:.6f}")

    result = run_evolution(
        initial_program=str(initial_program),
        evaluator=str(ROOT / "evaluator.py"),
        config=str(ROOT / "config.yaml"),
        iterations=args.iterations,
        output_dir=str(output_dir),
        cleanup=False,
    )

    print(f"\nOpenEvolve best score: {result.best_score:.6f}")
    print(f"OpenEvolve metrics: {json.dumps(result.metrics, indent=2)}")

    if not result.best_code:
        print("No best program was returned.")
        return

    best_path = output_dir / "best_program.py"
    best_path.write_text(result.best_code, encoding="utf-8")

    print("\nValidating best candidate...")
    metrics = evaluate(str(best_path))

    print(json.dumps(metrics, indent=2))

    score = float(metrics.get("combined_score", 0.0))
    success = float(metrics.get("success_rate", 0.0))

    if success >= 1.0 and score > BASELINE_SCORE:
        print("\nImprovement over baseline detected.")
        print("Candidate saved. Original skill was not modified.")
    else:
        print("\nNo validated improvement over baseline.")
        print("Original skill was not modified.")


if __name__ == "__main__":
    main()
