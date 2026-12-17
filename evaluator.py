from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mujoco_env import OracleRobotAPI, PandaPickPlaceEnv


MOVEMENT_DEADBAND_METERS = 0.002
SIMULATION_STEP_SCALE = 5700.0


def _load_candidate(program_path: str | Path):
    """Load a candidate controller and check its required entry point."""
    path = Path(program_path).resolve()
    spec = importlib.util.spec_from_file_location("evolved_robot_program", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load candidate program: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "solve", None)):
        raise AttributeError("Candidate must expose solve(robot, task=None)")
    return module


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _mean(items: list[dict[str, float]], key: str, default: float = 0.0) -> float:
    values = [item[key] for item in items if key in item and math.isfinite(item[key])]
    return float(sum(values) / len(values)) if values else float(default)


def _load_task_spec() -> dict[str, Any]:
    """Load the complete task specification passed by evolve.py."""
    raw = os.getenv("ROBOT_EVOLVE_TASK_SPEC", "").strip()

    if not raw:
        return {"family": "pick_place"}

    try:
        task = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid ROBOT_EVOLVE_TASK_SPEC JSON") from exc

    if not isinstance(task, dict):
        raise TypeError("Task specification must be a JSON object")

    return task


def evaluate(program_path: str | Path) -> dict[str, Any]:
    """Evaluate a controller and expose physical manipulation diagnostics.

    The score is 85% physical task success and 15% positive displacement progress.
    A 2 mm deadband prevents tiny numerical/contact drift from being rewarded.
    Grasp/lift/contact diagnostics are reported separately and do not masquerade
    as successful placement.
    """
    started = time.perf_counter()

    try:
        module = _load_candidate(program_path)
        task_payload = _load_task_spec()

        raw_seeds = os.getenv("ROBOT_EVOLVE_EVAL_SEEDS", "0,1,2")
        seeds = [int(item.strip()) for item in raw_seeds.split(",") if item.strip()]
        if not seeds:
            raise ValueError("ROBOT_EVOLVE_EVAL_SEEDS must contain at least one seed")

        episodes: list[dict[str, float]] = []
        errors: list[str] = []
        diagnostic_episodes: list[dict[str, Any]] = []

        for seed in seeds:
            env: PandaPickPlaceEnv | None = None
            try:
                env = PandaPickPlaceEnv()
                env.reset(seed=seed)
                initial = np.asarray(env.source_position, dtype=float)
                target = np.asarray(env.target_position, dtype=float)
                initial_distance = float(np.linalg.norm(initial[:2] - target[:2]))

                robot = OracleRobotAPI(env)
                controller_result = module.solve(robot, task=task_payload)
                measured = env.metrics()

                final_distance = float(measured["goal_distance"])
                raw_progress_m = initial_distance - final_distance
                rewarded_progress_m = max(0.0, raw_progress_m - MOVEMENT_DEADBAND_METERS)
                positive_progress = (
                    rewarded_progress_m / initial_distance if initial_distance > 1e-9 else 0.0
                )

                controller_reported = 0.0
                controller_success = 0.0
                failed_waypoint = -1.0
                if isinstance(controller_result, dict):
                    if "success" in controller_result:
                        controller_reported = 1.0
                        controller_success = float(bool(controller_result["success"]))
                    try:
                        failed_waypoint = float(controller_result.get("failed_waypoint", -1))
                    except (TypeError, ValueError):
                        failed_waypoint = -1.0

                episode = {
                    "success": float(measured["success"]),
                    "simulation_steps": float(measured["simulation_steps"]),
                    "goal_distance": final_distance,
                    "initial_goal_distance": initial_distance,
                    "goal_progress": raw_progress_m / initial_distance if initial_distance > 1e-9 else 0.0,
                    "positive_goal_progress": _clip(positive_progress, 0.0, 1.0),
                    "mean_height_error": float(measured["height_error"]),
                    "cube_speed": float(measured["cube_speed"]),
                    "max_cube_height": float(measured["max_cube_height"]),
                    "max_cube_lift": float(measured["max_cube_lift"]),
                    "max_goal_progress": float(measured["max_goal_progress"]),
                    "max_elevated_goal_progress": float(measured["max_elevated_goal_progress"]),
                    "elevated_sample_count": float(measured["elevated_sample_count"]),
                    "left_finger_contact_frames": float(measured["left_finger_contact_frames"]),
                    "right_finger_contact_frames": float(measured["right_finger_contact_frames"]),
                    "both_finger_contact_frames": float(measured["both_finger_contact_frames"]),
                    "any_finger_contact_frames": float(measured["any_finger_contact_frames"]),
                    "grasp_contact_detected": float(measured["grasp_contact_detected"]),
                    "cube_lift_detected": float(measured["cube_lift_detected"]),
                    "final_gripper_width_estimate": float(measured["final_gripper_width_estimate"]),
                    "controller_reported": controller_reported,
                    "controller_success": controller_success,
                    "failed_waypoint": failed_waypoint,
                    "execution_error": 0.0,
                }
                for index in range(5):
                    episode[f"waypoint_{index}_reached"] = float(measured[f"waypoint_{index}_reached"])
                    episode[f"waypoint_{index}_tcp_error"] = float(measured[f"waypoint_{index}_tcp_error"])
                    episode[f"waypoint_{index}_cube_height"] = float(measured[f"waypoint_{index}_cube_height"])
                    episode[f"waypoint_{index}_cube_goal_distance"] = float(
                        measured[f"waypoint_{index}_cube_goal_distance"]
                    )
                    episode[f"waypoint_{index}_orientation_error_rad"] = float(
                        measured.get(f"waypoint_{index}_orientation_error_rad", -1.0)
                    )
                episodes.append(episode)
                diagnostic_episodes.append(
                    {"seed": seed, **env.diagnostics()}
                )

            except Exception as exc:
                errors.append(f"seed={seed}: {type(exc).__name__}: {exc}")
                failure_episode = {
                    "success": 0.0,
                    "simulation_steps": 10000.0,
                    "goal_distance": 1.0,
                    "initial_goal_distance": 1.0,
                    "goal_progress": 0.0,
                    "positive_goal_progress": 0.0,
                    "mean_height_error": 1.0,
                    "cube_speed": 1.0,
                    "max_cube_height": 0.0,
                    "max_cube_lift": 0.0,
                    "max_goal_progress": 0.0,
                    "max_elevated_goal_progress": 0.0,
                    "elevated_sample_count": 0.0,
                    "left_finger_contact_frames": 0.0,
                    "right_finger_contact_frames": 0.0,
                    "both_finger_contact_frames": 0.0,
                    "any_finger_contact_frames": 0.0,
                    "grasp_contact_detected": 0.0,
                    "final_gripper_width_estimate": 0.0,
                    "controller_reported": 0.0,
                    "controller_success": 0.0,
                    "failed_waypoint": -1.0,
                    "execution_error": 1.0,
                }
                for index in range(5):
                    failure_episode[f"waypoint_{index}_reached"] = 0.0
                    failure_episode[f"waypoint_{index}_tcp_error"] = -1.0
                    failure_episode[f"waypoint_{index}_cube_height"] = -1.0
                    failure_episode[f"waypoint_{index}_cube_goal_distance"] = -1.0
                    failure_episode[f"waypoint_{index}_orientation_error_rad"] = -1.0
                episodes.append(failure_episode)
                if env is not None:
                    diagnostic_episodes.append(
                        {"seed": seed, "error": f"{type(exc).__name__}: {exc}", **env.diagnostics()}
                    )
            finally:
                if env is not None:
                    env.close()

        episode_count = len(episodes)
        success_rate = _mean(episodes, "success")
        mean_distance = _mean(episodes, "goal_distance")
        mean_initial_distance = _mean(episodes, "initial_goal_distance")
        mean_progress = _mean(episodes, "goal_progress")
        mean_positive_progress = _mean(episodes, "positive_goal_progress")
        mean_simulation_steps = _mean(episodes, "simulation_steps", default=10000.0,)

        efficiency_score = math.exp(-mean_simulation_steps / SIMULATION_STEP_SCALE)

        combined_score = (0.80 * success_rate + 0.10 * mean_positive_progress + 0.10 * efficiency_score)

        reported = [episode for episode in episodes if episode["controller_reported"] > 0.0]
        controller_success_rate = _mean(reported, "controller_success") if reported else 0.0
        failed_waypoints = [
            int(episode["failed_waypoint"])
            for episode in episodes
            if int(episode["failed_waypoint"]) in range(5)
        ]

        result: dict[str, Any] = {
            "combined_score": float(_clip(combined_score, 0.0, 1.0)),
            "success_rate": float(success_rate),
            "negative_goal_distance": float(-mean_distance),
            "mean_goal_distance": float(mean_distance),
            "mean_initial_goal_distance": float(mean_initial_distance),
            "mean_goal_progress": float(mean_progress),
            "mean_positive_goal_progress": float(mean_positive_progress),
            "mean_height_error": _mean(episodes, "mean_height_error"),
            "mean_cube_speed": _mean(episodes, "cube_speed"),
            "mean_max_cube_height": _mean(episodes, "max_cube_height"),
            "mean_max_cube_lift": _mean(episodes, "max_cube_lift"),
            "mean_max_goal_progress": _mean(episodes, "max_goal_progress"),
            "mean_max_elevated_goal_progress": _mean(episodes, "max_elevated_goal_progress"),
            "grasp_contact_rate": _mean(episodes, "grasp_contact_detected"),
            "cube_lift_detected_rate": _mean(episodes, "cube_lift_detected"),
            "mean_left_finger_contact_frames": _mean(episodes, "left_finger_contact_frames"),
            "mean_right_finger_contact_frames": _mean(episodes, "right_finger_contact_frames"),
            "mean_both_finger_contact_frames": _mean(episodes, "both_finger_contact_frames"),
            "mean_any_finger_contact_frames": _mean(episodes, "any_finger_contact_frames"),
            "mean_final_gripper_width_estimate": _mean(episodes, "final_gripper_width_estimate"),
            "controller_success_rate": float(controller_success_rate),
            "mean_failed_waypoint": (
                float(sum(failed_waypoints) / len(failed_waypoints)) if failed_waypoints else -1.0
            ),
            "episodes": float(episode_count),
            "error_count": float(len(errors)),
            "evaluation_seconds": float(time.perf_counter() - started),
            "mean_simulation_steps": _mean(episodes, "simulation_steps"),
            "efficiency_score": float(efficiency_score),
        }

        for index in range(5):
            result[f"waypoint_{index}_reached_rate"] = _mean(
                episodes, f"waypoint_{index}_reached"
            )
            tcp_errors = [
                episode[f"waypoint_{index}_tcp_error"]
                for episode in episodes
                if episode[f"waypoint_{index}_tcp_error"] >= 0.0
            ]
            result[f"waypoint_{index}_mean_tcp_error"] = (
                float(sum(tcp_errors) / len(tcp_errors)) if tcp_errors else -1.0
            )
            waypoint_heights = [
                episode[f"waypoint_{index}_cube_height"]
                for episode in episodes
                if episode[f"waypoint_{index}_cube_height"] >= 0.0
            ]
            waypoint_distances = [
                episode[f"waypoint_{index}_cube_goal_distance"]
                for episode in episodes
                if episode[f"waypoint_{index}_cube_goal_distance"] >= 0.0
            ]
            result[f"waypoint_{index}_mean_cube_height"] = (
                float(sum(waypoint_heights) / len(waypoint_heights))
                if waypoint_heights else -1.0
            )
            result[f"waypoint_{index}_mean_cube_goal_distance"] = (
                float(sum(waypoint_distances) / len(waypoint_distances))
                if waypoint_distances else -1.0
            )
            orientation_errors = [
                episode[f"waypoint_{index}_orientation_error_rad"]
                for episode in episodes
                if episode[f"waypoint_{index}_orientation_error_rad"] >= 0.0
            ]
            result[f"waypoint_{index}_mean_orientation_error_rad"] = (
                float(sum(orientation_errors) / len(orientation_errors))
                if orientation_errors else -1.0
            )

        for index in range(5):
            result[f"failed_waypoint_{index}_count"] = float(failed_waypoints.count(index))

        if errors:
            result["error_details"] = " | ".join(errors)[:1500]

        # Full per-action traces are optional so normal evolutionary runs do not
        # write a large JSON file for every candidate evaluation.
        if os.getenv("ROBOT_EVOLVE_SAVE_DIAGNOSTICS", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }:
            diagnostics_path = ROOT / "openevolve_output" / "diagnostics" / "last_evaluation.json"
            diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostics_path.write_text(
                json.dumps(
                    {
                        "program": str(Path(program_path).resolve()),
                        "task": task_payload,
                        "summary": result,
                        "episodes": diagnostic_episodes,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return result

    except Exception as exc:
        return {
            "combined_score": 0.0,
            "success_rate": 0.0,
            "error_count": 1.0,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
            "evaluation_seconds": float(time.perf_counter() - started),
        }
