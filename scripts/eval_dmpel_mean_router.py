"""Evaluate a DMPEL success matrix using each task's saved pre-replay mean coefficients."""

import argparse
import json
import math
from pathlib import Path
from pathlib import PurePosixPath
import shlex
import subprocess
from types import SimpleNamespace

import eval_libero_per_task as evaluate
from summarize_libero10_cl import write_report

GROUPS = ("vision", "language", "action", "projection")
POLICY_CONFIG = "pi05_libero_dmpel_multimodal"

# Read only the saved coefficient arrays on the server, with no GPU or model loading.
READ_RECORDS = """
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

run, plan_path, stages = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
raw = plan_path.read_bytes()
plan_hash = hashlib.sha256(raw).hexdigest()
plan = json.loads(raw)
order = [task["suite_task_id"] for task in plan["tasks"]]
records = []
for stage in range(stages):
    directory = run / f"task_{stage:02d}"
    marker = json.loads((directory / "completed.json").read_text())
    if marker["seen_suite_task_ids"] != order[:stage + 1] or marker["plan_hash"] != plan_hash:
        raise ValueError(f"Training plan differs from {directory}/completed.json")
    with np.load(directory / "dmpel_coefficients.npz", allow_pickle=False) as record:
        weights = record["coefficients"]
        if weights.ndim != 3 or weights.shape[1:] != (4, stage + 1) or not len(weights):
            raise ValueError(f"Invalid coefficient shape at stage {stage}: {weights.shape}")
        if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 2):
            raise ValueError(f"Invalid coefficients at stage {stage}")
        records.append({
            "task_id": order[stage],
            "count": len(weights),
            "mean": weights.mean(axis=0, dtype=np.float64).tolist(),
            "checkpoint_step": marker["checkpoint_step"],
        })
print(json.dumps({"plan": plan, "plan_hash": plan_hash, "records": records}))
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", default="yina_server")
    parser.add_argument("--remote-root", default="/home/yina/seokhwan/openpi")
    parser.add_argument("--run-dir", required=True, help="Training run directory relative to --remote-root")
    parser.add_argument("--plan", default="data/libero10_paper_order_quantile_plan/plan.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stages", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--port", type=int, default=18026)
    parser.add_argument("--trials-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--idle-timeout", type=int, default=600)
    parser.add_argument("--live-preview", action="store_true")
    parser.add_argument("--save-videos", action="store_true")
    args = parser.parse_args()
    if args.ssh_host in ("yina_server", "yina-server") and args.gpu not in (6, 7):
        parser.error("Use GPU 6 or 7 on yina_server")
    if (
        args.gpu < 0
        or not 1 <= args.port <= 65535
        or min(args.trials_per_task, args.startup_timeout, args.idle_timeout) <= 0
    ):
        parser.error("Invalid GPU, port, rollout count, or timeout")
    return args


def coefficients_spec(record, expert_count):
    """Use all saved mean coefficients and zero-fill experts added in later stages."""
    parts = []
    for group, values in zip(GROUPS, record["mean"], strict=True):
        if (
            not values
            or len(values) > expert_count
            or any(not math.isfinite(value) or not 0 <= value <= 2 for value in values)
        ):
            raise ValueError(f"Invalid saved coefficients for task {record['task_id']}")
        padded = values + [0.0] * (expert_count - len(values))
        parts.append(group + "=" + ",".join(format(value, ".12g") for value in padded))
    return " ".join(parts)


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OPENBLAS_NUM_THREADS=1",
            ".venv/bin/python",
            "-c",
            READ_RECORDS,
            args.run_dir,
            args.plan,
            str(args.stages),
        ]
    )
    with evaluate.ssh_connection(args) as ssh:
        raw = subprocess.check_output(
            [*ssh, f"cd {shlex.quote(args.remote_root)} && {command}"], text=True, timeout=120
        )
        records = json.loads(raw)
        plan = records["plan"]
        suite = plan["suite"]
        teachers = records["records"]
        settings = {
            **records,
            "ssh_host": args.ssh_host,
            "remote_root": args.remote_root,
            "run_dir": args.run_dir,
            "trials_per_task": args.trials_per_task,
            "seed": args.seed,
            "save_videos": args.save_videos,
            "routing": "fixed_pre_replay_mean",
        }
        manifest = output / "run.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != settings:
                raise ValueError("Evaluation settings differ from saved run.json; choose another output directory")
        else:
            evaluate.write_json(manifest, settings)
        evaluate.write_json(output / "plan.json", plan)

        for stage, record in enumerate(teachers):
            directory = output / f"stage_{stage:02d}"
            directory.mkdir(exist_ok=True)
            checkpoint = str(PurePosixPath(args.run_dir) / f"task_{stage:02d}" / str(record["checkpoint_step"]))
            rows = []
            evaluation_settings = None
            for teacher in teachers[: stage + 1]:
                task_id = teacher["task_id"]
                weights = coefficients_spec(teacher, stage + 1)
                cell = SimpleNamespace(
                    **vars(args),
                    checkpoint=checkpoint,
                    suite=suite,
                    task_ids=[task_id],
                    policy_config=POLICY_CONFIG,
                    router_trace=True,
                    router_weights=weights,
                    output=directory / f"task_{task_id:02d}.json",
                )
                print(f"Stage {stage:02d}, task {task_id}: {weights}", flush=True)
                evaluate.run(cell, existing_ssh=ssh)
                result = json.loads(cell.output.read_text())
                if evaluation_settings is None:
                    evaluation_settings = result["evaluation"]
                elif evaluation_settings != result["evaluation"]:
                    raise ValueError(f"Evaluation settings differ at stage {stage}")
                rows.extend(result["tasks"])
            evaluate.write_json(
                output / f"task_{stage:02d}.json",
                {
                    "suite": suite,
                    "evaluation": evaluation_settings,
                    "normalization": "evaluation_task",
                    "tasks": rows,
                },
            )
        write_report(output / "plan.json", output, output, args.stages, "Pi0.5 + DMPEL fixed pre-replay mean routing")


if __name__ == "__main__":
    try:
        run(parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from None
