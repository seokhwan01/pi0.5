"""Evaluate LIBERO checkpoints with a fresh policy server for each task."""

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import shlex
import subprocess
import tempfile
import time

from summarize_libero10_cl import read_stage_results
from summarize_libero10_cl import write_report

ROOT = Path(__file__).resolve().parents[1]
LIBERO_ENV = ROOT / "examples/libero/.venv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True, help="SSH destination or an alias from ~/.ssh/config")
    parser.add_argument("--remote-root", required=True, help="OpenPI checkout on the GPU server")
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--checkpoint", help="Final checkpoint path on the GPU server")
    checkpoints.add_argument("--checkpoints", nargs="+", help="Final checkpoints in training-stage order")
    parser.add_argument("--output", type=Path, help="Local JSON file for one checkpoint")
    parser.add_argument("--output-dir", type=Path, help="Local results directory for --checkpoints")
    parser.add_argument("--plan", type=Path, help="Local LIBERO training plan for --checkpoints")
    parser.add_argument("--method", help="Method label for the triangle report (defaults to the policy config)")
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--port", default=18023, type=int, help="Local and remote SSH tunnel port")
    parser.add_argument("--policy-config", default="pi05_libero_seq_lora")
    parser.add_argument("--suite", default="libero_10", choices=("libero_10", "libero_goal"))
    parser.add_argument("--task-ids", type=int, nargs="+", help="Defaults to the checkpoint's learned task order")
    parser.add_argument("--trials-per-task", default=50, type=int)
    parser.add_argument("--seed", default=7, type=int)
    parser.add_argument("--startup-timeout", default=300, type=int, help="Seconds to wait for each policy server")
    parser.add_argument("--idle-timeout", default=600, type=int, help="Seconds without rollout log output")
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--live-preview", action="store_true", help="Show both cameras on the local desktop")
    parser.add_argument(
        "--router-trace", action="store_true", help="Save DMPEL routing CSVs and show weights with --live-preview"
    )
    parser.add_argument(
        "--router-weights", help='Override multimodal DMPEL coefficients in Expert order, e.g. "vision=2,0 action=0,1"'
    )
    parser.add_argument("--pre-replay-router", action="store_true", help="Use the router saved before replay.")
    args = parser.parse_args()
    if args.checkpoints:
        if args.output_dir is None or args.plan is None or args.output is not None or args.task_ids is not None:
            parser.error("--checkpoints requires --output-dir and --plan, and reads task IDs from the checkpoints")
        if len(args.checkpoints) > 10:
            parser.error("Specify at most ten training-stage checkpoints")
    elif args.output is None or any(value is not None for value in (args.output_dir, args.plan, args.method)):
        parser.error("--checkpoint requires --output; --output-dir, --plan, and --method are for --checkpoints")
    if args.router_weights is not None and args.policy_config != "pi05_libero_dmpel_multimodal":
        parser.error("--router-weights requires --policy-config pi05_libero_dmpel_multimodal")
    if args.pre_replay_router and args.policy_config != "pi05_libero_dmpel_multimodal":
        parser.error("--pre-replay-router requires --policy-config pi05_libero_dmpel_multimodal")
    if args.router_trace and args.policy_config not in ("pi05_libero_dmpel_multimodal", "pi05_libero_dmpel"):
        parser.error("--router-trace requires a DMPEL --policy-config")
    if (
        not 1 <= args.port <= 65535
        or args.gpu < 0
        or min(args.trials_per_task, args.startup_timeout, args.idle_timeout) <= 0
    ):
        parser.error("Specify a valid port and GPU index, positive trial count, and positive timeouts")
    if any(not PurePosixPath(path).name.isdigit() for path in args.checkpoints or [args.checkpoint]):
        parser.error("Checkpoint paths must end with a numeric JAX checkpoint step, such as 9999")
    return args


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextlib.contextmanager
def ssh_connection(args):
    with tempfile.TemporaryDirectory(prefix="openpi-eval-") as directory:
        socket = str(Path(directory) / "ssh")
        tunnel = f"127.0.0.1:{args.port}:127.0.0.1:{args.port}"
        master = subprocess.Popen(
            [
                "ssh",
                "-M",
                "-S",
                socket,
                "-o",
                "ControlPersist=no",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ConnectTimeout=8",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-N",
                "-L",
                tunnel,
                "--",
                args.ssh_host,
            ],
        )
        try:
            deadline = time.monotonic() + 90
            while True:
                if master.poll() is not None:
                    raise RuntimeError(
                        f"SSH exited with code {master.returncode}. Check authentication and port {args.port}."
                    )
                check = subprocess.run(
                    ["ssh", "-S", socket, "-O", "check", "--", args.ssh_host],
                    capture_output=True,
                    timeout=8,
                    check=False,
                )
                if check.returncode == 0:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("SSH connection did not become ready")
                time.sleep(0.5)
            yield ["ssh", "-T", "-S", socket, "-o", "BatchMode=yes", "--", args.ssh_host]
        finally:
            stop(master)


def checkpoint_tasks(args, ssh):
    checkpoint = PurePosixPath(args.checkpoint)
    marker = checkpoint.parent / "completed.json"
    command = f"cd {shlex.quote(args.remote_root)} && cat -- {shlex.quote(str(marker))}"
    result = subprocess.run([*ssh, command], capture_output=True, text=True, timeout=30, check=False)
    if result.returncode:
        raise RuntimeError(f"Could not read the checkpoint completion record {marker}: {result.stderr.strip()}")
    metadata = json.loads(result.stdout)
    if metadata.get("checkpoint_step") != int(checkpoint.name) or metadata.get("policy_config") != args.policy_config:
        raise ValueError("Checkpoint step or policy config does not match its completion record")
    learned = metadata["seen_suite_task_ids"]
    selected = args.task_ids or learned
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(task not in learned or task not in range(10) for task in selected)
    ):
        raise ValueError(f"Choose distinct task IDs from the checkpoint's learned tasks {learned}")
    return selected, metadata.get("plan_hash")


def remote_server_command(args, task_id):
    router_weights = getattr(args, "router_weights", None)
    serve = shlex.join(
        [
            "env",
            f"CUDA_VISIBLE_DEVICES={args.gpu}",
            "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            ".venv/bin/python",
            "-u",
            "scripts/serve_policy.py",
            "--port",
            str(args.port),
            "policy:checkpoint",
            "--policy.config",
            args.policy_config,
            "--policy.dir",
            args.checkpoint,
            "--policy.norm-task-id",
            str(task_id),
            *(["--policy.router-trace"] if args.router_trace else []),
            *(["--policy.router-weights", router_weights] if router_weights is not None else []),
            *(["--policy.pre-replay-router"] if getattr(args, "pre_replay_router", False) else []),
        ]
    )
    # Hold the remote server while this SSH channel's stdin is open. EOF cleans up the exact child we started.
    command = f"""cd {shlex.quote(args.remote_root)} || exit 1
{serve} &
server_pid=$!
trap 'kill -TERM "$server_pid" 2>/dev/null; wait "$server_pid" 2>/dev/null' EXIT
trap 'exit 130' HUP INT TERM
while kill -0 "$server_pid" 2>/dev/null; do
    IFS= read -r -t 1 ignored
    if [ "$?" -eq 1 ]; then
        exit 0
    fi
done
trap - EXIT
wait "$server_pid"
"""
    return shlex.join(["bash", "-c", command])


def evaluate_task(args, ssh, task_id, path):
    server_log = path.with_suffix(".server.log")
    client_log = path.with_suffix(".client.log")
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ENV / "libero-config"))
    client_command = [
        str(LIBERO_ENV / "bin/python"),
        "-u",
        "examples/libero/main.py",
        "--args.host",
        "127.0.0.1",
        "--args.port",
        str(args.port),
        "--args.task-suite-name",
        args.suite,
        "--args.task-ids",
        str(task_id),
        "--args.num-trials-per-task",
        str(args.trials_per_task),
        "--args.seed",
        str(args.seed),
        "--args.results-path",
        str(path),
    ]
    if args.live_preview:
        client_command.append("--args.live-preview")
    if args.router_trace:
        client_command.extend(["--args.router-trace-dir", str(path.parent / "router")])
    if args.save_videos:
        client_command.extend(["--args.video-out-path", str(path.with_name(f"videos_{task_id:02d}"))])
    else:
        client_command.append("--args.no-save-videos")

    print(f"Task {task_id}: starting policy on GPU {args.gpu}. Rollout log: {client_log}", flush=True)
    with server_log.open("w") as log:
        server = subprocess.Popen(
            [*ssh, remote_server_command(args, task_id)], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while f"server listening on 0.0.0.0:{args.port}" not in server_log.read_text(errors="replace"):
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Policy server failed to start for task {task_id}. See {server_log}")
                time.sleep(0.5)

            with client_log.open("w") as output:
                client = subprocess.Popen(client_command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                try:
                    while client.poll() is None:
                        if server.poll() is not None:
                            raise RuntimeError(f"Policy server stopped during task {task_id}. See {server_log}")
                        if time.time() - client_log.stat().st_mtime > args.idle_timeout:
                            raise TimeoutError(f"No rollout log output for task {task_id}. See {client_log}")
                        time.sleep(1)
                    if client.returncode:
                        raise RuntimeError(f"Evaluation exited with code {client.returncode}. See {client_log}")
                finally:
                    stop(client)
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                stop(server)


def run(args, *, existing_ssh=None):
    if not (LIBERO_ENV / "bin/python").is_file():
        raise FileNotFoundError(f"Prepare the local LIBERO environment at {LIBERO_ENV} first")
    output = args.output.resolve()
    work_dir = output.with_name(f"{output.stem}_details")
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        connection = ssh_connection(args) if existing_ssh is None else contextlib.nullcontext(existing_ssh)
        with connection as ssh:
            tasks, plan_hash = checkpoint_tasks(args, ssh)
            manifest = {
                "ssh_host": args.ssh_host,
                "remote_root": args.remote_root,
                "checkpoint": args.checkpoint,
                "policy_config": args.policy_config,
                "suite": args.suite,
                "task_ids": tasks,
                "plan_hash": plan_hash,
                "seed": args.seed,
                "trials_per_task": args.trials_per_task,
                "save_videos": args.save_videos,
                "normalization": "evaluation_task",
            }
            if args.router_trace:
                manifest["router_trace"] = True
                print(f"DMPEL routing CSVs: {work_dir / 'router'}", flush=True)
            if (router_weights := getattr(args, "router_weights", None)) is not None:
                manifest["router_weights"] = router_weights
            if getattr(args, "pre_replay_router", False):
                manifest["pre_replay_router"] = True
            manifest_path = work_dir / "run.json"
            if manifest_path.is_file():
                if json.loads(manifest_path.read_text()) != manifest:
                    raise ValueError(f"Evaluation settings differ from {manifest_path}. Choose a different --output.")
            elif output.exists():
                raise FileExistsError(f"Output already exists: {output}. Choose a different --output.")
            else:
                write_json(manifest_path, manifest)

            settings = None
            rows = []
            for task_id in tasks:
                path = work_dir / f"task_{task_id:02d}.json"
                if not path.is_file():
                    evaluate_task(args, ssh, task_id, path)
                rates, trials, evaluation = read_stage_results(path, [task_id], args.suite)
                if trials != args.trials_per_task or evaluation is None or evaluation.get("seed") != args.seed:
                    raise ValueError(f"{path}: rollout count or seed differs from the requested settings")
                if settings is None:
                    settings = evaluation
                elif settings != evaluation:
                    raise ValueError(f"{path}: rollout settings differ from the previous task")
                successes = round(rates[0] * trials)
                rows.append({"task_id": task_id, "successes": successes, "trials": trials, "success_rate": rates[0]})
                print(f"Task {task_id}: {successes}/{trials}", flush=True)

            write_json(
                output, {"suite": args.suite, "evaluation": settings, "normalization": "evaluation_task", "tasks": rows}
            )
            print(f"Saved {sum(row['successes'] for row in rows)}/{sum(row['trials'] for row in rows)} to {output}")


def run_triangle(args):
    plan = json.loads(args.plan.read_text())
    order = [task["suite_task_id"] for task in plan["tasks"]]
    if plan.get("suite") != args.suite or sorted(order) != list(range(10)):
        raise ValueError(f"{args.plan}: expected a {args.suite} plan with ten distinct task IDs")

    with ssh_connection(args) as ssh:
        for stage, checkpoint in enumerate(args.checkpoints):
            cell = argparse.Namespace(**(vars(args) | {"checkpoint": checkpoint}))
            tasks, _ = checkpoint_tasks(cell, ssh)
            if tasks != order[: stage + 1]:
                raise ValueError(f"{checkpoint}: learned task order {tasks} differs from the plan at stage {stage}")
            cell.output = args.output_dir / f"task_{stage:02d}.json"
            run(cell, existing_ssh=ssh)
    write_report(args.plan, args.output_dir, args.output_dir, len(args.checkpoints), args.method or args.policy_config)


if __name__ == "__main__":
    try:
        args = parse_args()
        if args.checkpoints:
            run_triangle(args)
        else:
            run(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from None
