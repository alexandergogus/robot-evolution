from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from evaluator import evaluate
from program_library import ProgramLibrary
from task_spec import TaskSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--reuse-threshold", type=float, default=0.8)
    parser.add_argument("--source-color", default="red")
    parser.add_argument("--target-color", default="green")
    parser.add_argument("--force-evolve", action="store_true")
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help="Ignore program library and start from initial_program.py.",
    )
    parser.add_argument("--output-dir", default="openevolve_output")
    args = parser.parse_args()

    task = TaskSpec(attributes={"source_color": args.source_color, "target_color": args.target_color})
    os.environ["ROBOT_EVOLVE_TASK_SPEC"] = json.dumps(
        task.to_dict(),
        ensure_ascii=False,
    )
    library = ProgramLibrary(ROOT / "program_library")
    cached = library.find(task, min_success_rate=args.reuse_threshold)
    if args.fresh_start:
        cached = None
        print("Fresh start: ignoring program library.")

    if cached is not None and not args.force_evolve:
        print(f"Found reusable program: {cached['program_id']}")
        metrics = evaluate(cached["program_path"])
        print(json.dumps(metrics, indent=2))
        if float(metrics.get("success_rate", 0.0)) >= args.reuse_threshold:
            print("Reusing the validated program; evolution skipped.")
            return
        print("Cached program failed validation; evolving from it.")
        initial_program = cached["program_path"]
    elif cached is not None:
        initial_program = cached["program_path"]
    else:
        initial_program = str(ROOT / "initial_program.py")

    try:
        from openevolve import run_evolution
    except ImportError as exc:
        raise SystemExit("OpenEvolve is not installed. Run: pip install openevolve") from exc

    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_evolution(
        initial_program=initial_program,
        evaluator=str(ROOT / "evaluator.py"),
        config=str(ROOT / "config.yaml"),
        iterations=args.iterations,
        output_dir=str(output_dir),
        cleanup=False,
    )

    print(f"Best score: {result.best_score:.4f}")
    print(f"Metrics: {json.dumps(result.metrics, indent=2)}")

    if result.best_code:
        best_path = output_dir / "best_program.py"
        best_path.write_text(result.best_code, encoding="utf-8")
        final_metrics = evaluate(str(best_path))
        print(f"Final validation: {json.dumps(final_metrics, indent=2)}")
        if float(final_metrics.get("success_rate", 0.0)) >= args.reuse_threshold:
            program_id = library.register(best_path, task, final_metrics)
            print(f"Saved reusable program: {program_id}")
        else:
            print("The program was not added to the library: validation threshold not reached.")


if __name__ == "__main__":
    main()
