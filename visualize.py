from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

from mujoco_env import OracleRobotAPI, PandaPickPlaceEnv


ROOT = Path(__file__).resolve().parent


def load_controller(path: Path):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Controller not found: {path}")

    spec = importlib.util.spec_from_file_location("visualized_robot_controller", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load controller: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not callable(getattr(module, "solve", None)):
        raise AttributeError("Controller must define solve(robot, task=None).")

    return module


def make_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.48, 0.00, 0.30]
    camera.distance = 1.35
    camera.azimuth = 135
    camera.elevation = -25
    return camera


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Panda pick-and-place controller in MuJoCo and save an MP4."
    )
    parser.add_argument(
        "--program",
        default="initial_program_modular.py",
        help="Controller Python file (default: initial_program_modular.py)",
    )
    parser.add_argument("--seed", type=int, default=8, help="Environment random seed.")
    parser.add_argument("--output", default="videos/panda_pick_place.mp4", help="Output MP4 path.")
    parser.add_argument("--fps", type=int, default=30, help="Video frames per second.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Record the video without opening the interactive MuJoCo window.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Do not throttle simulation to real time (video is still recorded at the requested FPS).",
    )
    args = parser.parse_args()

    controller_path = (ROOT / args.program).resolve()
    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    controller = load_controller(controller_path)
    env = PandaPickPlaceEnv()
    viewer = None
    renderer = None
    writer = None

    original_mj_step = mujoco.mj_step
    physics_steps = 0
    next_video_time = 0.0
    start_wall = 0.0
    simulation_start = 0.0
    camera = make_camera(env.model)

    try:
        env.reset(seed=args.seed)
        simulation_start = float(env.data.time)
        start_wall = time.perf_counter()

        renderer = mujoco.Renderer(
            env.model,
            height=args.height,
            width=args.width,
        )
        writer = imageio.get_writer(
            str(output_path),
            format="FFMPEG",
            fps=args.fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=2,
            ffmpeg_params=[
                "-movflags", "+faststart",
                "-preset", "medium",
            ],
        )

        if not args.no_viewer:
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
            viewer.sync()

        print(f"Controller: {controller_path.name}")
        print(f"Seed: {args.seed}")
        print(f"Recording to: {output_path}")
        print("Running simulation...")

        def hooked_mj_step(model: mujoco.MjModel, data: mujoco.MjData, nstep: int = 1) -> None:
            nonlocal physics_steps, next_video_time

            # Preserve the normal MuJoCo stepping semantics, while exposing
            # intermediate states for live display and video recording.
            for _ in range(nstep):
                original_mj_step(model, data)
                physics_steps += 1

                if model is not env.model or data is not env.data:
                    continue

                sim_elapsed = float(data.time - simulation_start)

                # Record at the requested video frame rate, independently of
                # how many simulation steps a controller action requests.
                if sim_elapsed + 1e-9 >= next_video_time:
                    renderer.update_scene(data, camera=camera)
                    frame = renderer.render()
                    writer.append_data(np.asarray(frame, dtype=np.uint8))
                    next_video_time += 1.0 / args.fps

                # Refresh the interactive viewer periodically rather than on
                # every physics step (which would make the simulation sluggish).
                if viewer is not None and physics_steps % 10 == 0:
                    viewer.sync()

                # Optional wall-clock pacing makes the live animation easier
                # to follow. The recorded MP4 always uses simulation time.
                if not args.fast and physics_steps % 10 == 0:
                    target_wall = start_wall + sim_elapsed
                    delay = target_wall - time.perf_counter()
                    if delay > 0:
                        time.sleep(min(delay, 0.02))

        mujoco.mj_step = hooked_mj_step
        robot = OracleRobotAPI(env)

        result: dict[str, Any] = controller.solve(
            robot,
            task={"family": "pick_place", "visualization": True},
        )

        # Capture a final frame so the saved video includes the settled result.
        renderer.update_scene(env.data, camera=camera)
        writer.append_data(np.asarray(renderer.render(), dtype=np.uint8))

        metrics = env.metrics()
        print("\nController result:")
        print(result)
        print("\nEnvironment metrics:")
        for key in ("success", "goal_distance", "cube_height", "simulation_steps"):
            if key in metrics:
                print(f"  {key}: {metrics[key]}")

        print(f"\nPhysics steps observed: {physics_steps}")
        print(f"Video saved: {output_path}")

        if viewer is not None:
            print("Close the MuJoCo viewer window to finish.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)

    finally:
        # Restore MuJoCo's global function even if the controller raises.
        mujoco.mj_step = original_mj_step

        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == "__main__":
    main()
