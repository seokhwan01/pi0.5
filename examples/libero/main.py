from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import math
import os
import pathlib
import sys
import time

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

if __package__:
    from .router_trace import RouterTrace
else:
    from router_trace import RouterTrace

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task
    task_ids: tuple[int, ...] | None = None  # Subset of benchmark task IDs to evaluate
    results_path: str | None = None  # Optional JSON containing successes and trials per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos
    save_videos: bool = True  # Disable for large batches of continual-learning rollouts
    live_preview: bool = False  # Show the base and wrist cameras in a desktop window
    router_trace_dir: str | None = None  # Write DMPEL CSVs and show the router panel during live preview

    seed: int = 7  # Random Seed (for reproducibility)


@contextlib.contextmanager
def _live_preview():
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("Live preview needs a desktop display. Disable --args.live-preview for headless evaluation.")

    import cv2

    title = "LIBERO live preview   (Q or Esc to hide)"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    window_size = None
    visible = True

    def close():
        nonlocal visible
        if visible:
            visible = False
            with contextlib.suppress(cv2.error):
                cv2.destroyWindow(title)

    def poll():
        if not visible:
            return
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            close()
            return
        try:
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                close()
        except cv2.error:
            close()

    def show(base_image, wrist_image, panel=None):
        nonlocal window_size
        if not visible:
            return
        if panel is None:
            image = np.concatenate((base_image, wrist_image), axis=1)
            size = (896, 448)
        else:
            side = panel.shape[0] // 2
            cameras = np.vstack([cv2.resize(view, (side, side)) for view in (base_image, wrist_image)])
            image = np.hstack([cameras, panel])
            size = (image.shape[1], image.shape[0])
        if window_size != size:
            cv2.resizeWindow(title, *size)
            window_size = size
        cv2.imshow(title, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        poll()

    try:
        yield show, poll
    finally:
        close()


def eval_libero(args: Args) -> None:
    if args.live_preview:
        with _live_preview() as (show, poll), concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            _eval_libero(args, preview=show, poll_preview=poll, executor=executor)
    else:
        _eval_libero(args)


def _infer_with_preview(executor, infer, observation, poll_preview):
    pending = executor.submit(infer, observation)
    start = time.monotonic()
    next_update = start + 15
    while not concurrent.futures.wait((pending,), timeout=0.05).done:
        poll_preview()
        now = time.monotonic()
        if now >= next_update:
            logging.info("Waiting for policy inference (%.0fs elapsed)", now - start)
            next_update = now + 15
    return pending.result()


def _eval_libero(args: Args, *, preview=None, poll_preview=None, executor=None) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    task_ids = list(range(task_suite.n_tasks)) if args.task_ids is None else list(args.task_ids)
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(i not in range(task_suite.n_tasks) for i in task_ids):
        raise ValueError("Task IDs must be unique and within the selected suite")
    if args.num_trials_per_task <= 0:
        raise ValueError("num_trials_per_task must be positive")
    logging.info(f"Task suite: {args.task_suite_name}")

    if args.save_videos:
        pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    norm_task_id = server_metadata.get("norm_task_id")
    if norm_task_id is not None and task_ids != [norm_task_id]:
        raise ValueError(
            f"The server is using task {norm_task_id} normalization. Evaluate only with --args.task-ids {norm_task_id}."
        )

    # Start evaluation
    total_episodes, total_successes = 0, 0
    task_results = []
    first_request = True
    for task_id in tqdm.tqdm(task_ids):
        # Get task
        task = task_suite.get_task(task_id)
        trace = RouterTrace(args.router_trace_dir, server_metadata, task_id) if args.router_trace_dir else None

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)
        if args.num_trials_per_task > len(initial_states):
            raise ValueError(f"Task {task_id} has only {len(initial_states)} initial states")

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            done = False
            replay_images = []
            panel = trace.panel(episode_idx) if trace is not None and preview is not None else None

            logging.info(f"Starting episode {task_episodes + 1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    if args.save_videos:
                        replay_images.append(img)
                    if preview is not None and (trace is None or action_plan or not trace.samples):
                        preview(img, wrist_img, panel)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                        }

                        # Query model to get action
                        if first_request:
                            logging.info("Sending first policy request")
                            start = time.monotonic()
                        if executor is None:
                            result = client.infer(element)
                        else:
                            result = _infer_with_preview(executor, client.infer, element, poll_preview)
                        if first_request:
                            logging.info("First policy response received in %.1fs", time.monotonic() - start)
                            first_request = False
                        if trace is not None:
                            trace.record(result, t - args.num_steps_wait)
                            if preview is not None:
                                panel = trace.panel(episode_idx)
                                preview(img, wrist_img, panel)
                        action_chunk = result["actions"]
                        assert len(action_chunk) >= args.replan_steps, (
                            f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        )
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    if args.results_path is not None or trace is not None:
                        raise RuntimeError(f"Rollout aborted at task {task_id}, episode {episode_idx}") from e
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            if trace is not None:
                trace.finish_episode(episode_idx, done)

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            if replay_images:
                imageio.mimwrite(
                    pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_{episode_idx:03d}_{suffix}.mp4",
                    [np.asarray(x) for x in replay_images],
                    fps=10,
                )

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        env.close()
        task_results.append(
            {
                "task_id": task_id,
                "successes": task_successes,
                "trials": task_episodes,
                "success_rate": task_successes / task_episodes,
            }
        )

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")
    if args.results_path is not None:
        path = pathlib.Path(args.results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "suite": args.task_suite_name,
            "evaluation": {
                "seed": args.seed,
                "resize_size": args.resize_size,
                "replan_steps": args.replan_steps,
                "num_steps_wait": args.num_steps_wait,
                "max_steps": max_steps,
            },
            "tasks": task_results,
        }
        if (stage_norm_task_id := server_metadata.get("stage_norm_task_id")) is not None:
            result["stage_norm_task_id"] = stage_norm_task_id
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(json.dumps(result, indent=2) + "\n")
        tmp_path.replace(path)


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
