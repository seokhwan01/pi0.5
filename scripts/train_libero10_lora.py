"""Train Pi0.5 SeqLoRA, experience replay, or DMPEL on LIBERO-10."""

import argparse
import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from filelock import FileLock
import numpy as np

from openpi.shared import normalize
from openpi.training.libero_cl import PER_TASK_NORMALIZATION_MODES
from openpi.training.libero_cl import PER_TASK_QUANTILE
from openpi.training.libero_cl import load_plan
from openpi.training.libero_er import REPLAY_SAMPLES_PER_TASK
from openpi.training.libero_er import load_replay_prefix
from openpi.training.libero_er import select_replay_indices
from openpi.training.libero_er import select_replay_indices_by_percent

CONFIG_NAME = "pi05_libero_seq_lora"
DMPEL_CONFIG_NAME = "pi05_libero_dmpel"
MULTIMODAL_CONFIG_NAME = "pi05_libero_dmpel_multimodal"
ASSET_ID = "physical-intelligence/libero"
BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--base-params", default=BASE_PARAMS, help="JAX params directory for pi05_base.")
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps-per-task", type=int, default=10_000)
    parser.add_argument(
        "--batch-size",
        type=int,
        help=(
            "Current samples per update. New ER runs add the same number of replay samples after task 00. "
            "Resume old ER runs with their original total batch size. "
            "Defaults to 16 for multimodal DMPEL, 8 for legacy DMPEL, 1 otherwise."
        ),
    )
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument(
        "--replay-2pct",
        dest="replay_samples_per_task",
        action="store_const",
        const=REPLAY_SAMPLES_PER_TASK,
        help="Store 100 samples per prior task for experience replay.",
    )
    replay.add_argument(
        "--replay-10pct",
        dest="replay_percent",
        action="store_const",
        const=10,
        help="Store 10%% of each prior task's actual samples, rounded down; mix current and replay evenly.",
    )
    replay.add_argument(
        "--replay-samples-per-task",
        type=int,
        help="Store a fixed number of samples per prior task; mix current and replay evenly.",
    )
    replay.add_argument("--dmpel", action="store_true", help="Train routed LoRA experts with coefficient replay.")
    replay.add_argument(
        "--dmpel-multimodal",
        action="store_true",
        help="Frozen Pi0.5 with routed vision Q/V, Gemma attention and FFN, and action projections.",
    )
    parser.add_argument("--dmpel-replay-steps", type=int, help="Legacy prompt-only DMPEL steps (default 100).")
    parser.add_argument("--dmpel-replay-epochs", type=int, help="Multimodal coefficient replay epochs (default 10).")
    parser.add_argument(
        "--dmpel-replay-lr", type=float, help="Multimodal coefficient replay learning rate (default 1e-3)."
    )
    parser.add_argument("--fsdp-devices", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-after-tasks", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--wandb-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sync training metrics to Weights & Biases (enabled by default).",
    )
    parser.add_argument("--stage", type=int, choices=range(10), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dmpel_multimodal:
        args.dmpel = True
        if args.dmpel_replay_steps is not None:
            parser.error("Use --dmpel-replay-epochs with --dmpel-multimodal")
    elif args.dmpel_replay_epochs is not None:
        parser.error("--dmpel-replay-epochs requires --dmpel-multimodal")
    if args.dmpel_replay_lr is not None and not args.dmpel_multimodal:
        parser.error("--dmpel-replay-lr requires --dmpel-multimodal")
    if args.dmpel_replay_lr is None:
        args.dmpel_replay_lr = 1e-3
    if not math.isfinite(args.dmpel_replay_lr) or args.dmpel_replay_lr <= 0:
        parser.error("--dmpel-replay-lr must be finite and positive")
    if args.dmpel_replay_epochs is None:
        args.dmpel_replay_epochs = 10
    if args.dmpel_replay_steps is None:
        args.dmpel_replay_steps = 100
    if args.dmpel_replay_epochs < 0:
        parser.error("--dmpel-replay-epochs must be nonnegative")
    if args.batch_size is None:
        args.batch_size = 16 if args.dmpel_multimodal else (8 if args.dmpel else 1)
    if args.dmpel_replay_steps < 0:
        parser.error("--dmpel-replay-steps must be nonnegative")
    if args.exp_name in ("", ".", "..") or Path(args.exp_name).name != args.exp_name:
        parser.error("--exp-name must be a single directory name")
    if min(args.steps_per_task, args.batch_size, args.fsdp_devices, args.save_interval) <= 0 or args.num_workers < 0:
        parser.error("step counts, batch size, and device count must be positive; workers must be nonnegative")
    if args.replay_samples_per_task is not None and args.replay_samples_per_task <= 0:
        parser.error("--replay-samples-per-task must be positive")
    if (args.replay_samples_per_task or args.replay_percent) and args.seed < 0:
        parser.error("Experience replay requires a nonnegative seed")
    if args.stage is not None and args.stage >= args.stop_after_tasks:
        parser.error("stage must precede --stop-after-tasks")
    args.plan = args.plan.resolve()
    args.checkpoint_base_dir = args.checkpoint_base_dir.resolve()
    if "://" not in args.base_params:
        args.base_params = str(Path(args.base_params).expanduser().resolve())
    return args


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def stage_dir(run_dir, stage):
    return run_dir / f"task_{stage:02d}"


def final_checkpoint(run_dir, stage, steps):
    # The shared trainer names its final checkpoint by the zero-based update index.
    return stage_dir(run_dir, stage) / str(steps - 1)


def checkpoint_is_complete(path, task_ids=None):
    norm_assets = (
        [ASSET_ID] if task_ids is None else [normalize.task_asset_id(ASSET_ID, task_id) for task_id in task_ids]
    )
    return (
        (path / "params").is_dir()
        and (path / "train_state").is_dir()
        and all((path / "assets" / asset_id / "norm_stats.json").is_file() for asset_id in norm_assets)
    )


def config_name(args):
    if args.dmpel_multimodal:
        return MULTIMODAL_CONFIG_NAME
    return DMPEL_CONFIG_NAME if args.dmpel else CONFIG_NAME


def dmpel_replay_path(run_dir, stage):
    from openpi.training.dmpel import REPLAY_FILE

    return stage_dir(run_dir, stage) / REPLAY_FILE


def stage_batch_sizes(settings, stage):
    """Return global (current, replay) counts for one optimizer update."""
    size = settings["batch_size"]
    if stage == 0 or not ("replay_samples_per_task" in settings or "replay_percent" in settings):
        return size, 0
    # Old ER manifests stored the combined batch size without a mode field.
    if "er_batch_mode" not in settings:
        if size % 2:
            raise ValueError("Legacy ER requires an even total batch size")
        size //= 2
    elif settings["er_batch_mode"] != "per_loader":
        raise ValueError("Unknown ER batch mode")
    return size, size


def make_stage_config(args, plan, run_dir, stage, *, batch_size):
    from openpi.training import config
    from openpi.training import weight_loaders

    template = config.get_config(config_name(args))
    if args.dmpel:
        model = dataclasses.replace(template.model, dmpel_experts=stage + 1)
        template = dataclasses.replace(template, model=model, freeze_filter=model.get_freeze_filter())
    tasks = plan["tasks"]
    indices = args.plan.parent / tasks[stage]["indices"]
    norm_mode = plan.get("normalization")
    per_task_norm = norm_mode in PER_TASK_NORMALIZATION_MODES
    task_norm_stats = {}
    if per_task_norm:
        for task in tasks[: stage + 1]:
            task_id = task["suite_task_id"]
            norm_dir = args.plan.parent / normalize.task_asset_id("normalization", task_id)
            stats = normalize.load(norm_dir)
            if normalize.has_quantiles(stats) != (norm_mode == PER_TASK_QUANTILE):
                raise ValueError(f"Normalization stats for task {task_id} do not match plan mode {norm_mode}")
            task_norm_stats[task["dataset_task_id"]] = config.TaskNormStats(task_id, stats)
    data = dataclasses.replace(
        template.data,
        repo_id=plan["repo_id"],
        assets=config.AssetsConfig(assets_dir=str(run_dir / "normalization"), asset_id=ASSET_ID),
        base_config=dataclasses.replace(
            template.data.base_config,
            lerobot_root=plan["data_root"],
            sample_indices_path=str(indices),
            task_norm_stats=task_norm_stats,
        ),
    )
    source = args.base_params
    if stage:
        previous = final_checkpoint(run_dir, stage - 1, args.steps_per_task)
        previous_task_ids = [task["suite_task_id"] for task in tasks[:stage]] if per_task_norm else None
        if not checkpoint_is_complete(previous, previous_task_ids):
            raise FileNotFoundError(f"Previous task checkpoint is incomplete: {previous}")
        source = str(previous / "params")
    return dataclasses.replace(
        template,
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(source, reset_dmpel_router=args.dmpel),
        checkpoint_base_dir=str(args.checkpoint_base_dir),
        exp_name=f"{args.exp_name}/task_{stage:02d}",
        project_name=os.environ.get("WANDB_PROJECT") or template.project_name,
        wandb_enabled=args.wandb_enabled,
        resume=stage_dir(run_dir, stage).exists(),
        seed=args.seed + stage,
        batch_size=batch_size,
        fsdp_devices=args.fsdp_devices,
        num_workers=args.num_workers,
        num_train_steps=args.steps_per_task,
        save_interval=args.save_interval,
    )


def prepare_replay(args, tasks, saved_signature):
    """Choose the buffer format and retain the settings of old 500-sample runs on resume."""
    fixed_count = args.replay_samples_per_task
    if args.replay_percent and saved_signature and saved_signature.get("replay_samples_per_task") == 500:
        fixed_count = 500
        logging.info("Resuming legacy ER with 500 samples per task")
    if fixed_count:
        buffers = None if args.resume else select_replay_indices(args.plan, tasks, args.seed, fixed_count)
        return {"replay_samples_per_task": fixed_count}, buffers
    if args.replay_percent:
        if args.resume:
            if saved_signature.get("replay_percent") != args.replay_percent:
                raise ValueError("Cannot resume: the saved experiment has a different replay setting")
            return {
                "replay_percent": args.replay_percent,
                "replay_samples_by_task": saved_signature["replay_samples_by_task"],
            }, None
        pools = select_replay_indices_by_percent(args.plan, tasks, args.seed, args.replay_percent)
        return {
            "replay_percent": args.replay_percent,
            "replay_samples_by_task": [len(pool) for pool in pools],
        }, np.concatenate(pools)
    return {}, None


def replay_counts(settings, num_tasks):
    if "replay_samples_per_task" in settings:
        counts = [settings["replay_samples_per_task"]] * num_tasks
    elif "replay_samples_by_task" in settings:
        counts = settings["replay_samples_by_task"]
    else:
        return []
    if len(counts) != num_tasks or any(count <= 0 for count in counts):
        raise ValueError("Saved replay counts do not match the task plan")
    return counts


def train_stage(args, plan, run_dir):
    if args.wandb_enabled:
        os.environ.setdefault("WANDB_RUN_GROUP", args.exp_name)

    import jax
    import train

    if not any(device.platform in ("gpu", "cuda", "rocm") for device in jax.devices()):
        raise RuntimeError("JAX did not detect a GPU. Check CUDA_VISIBLE_DEVICES and the JAX CUDA installation.")
    saved_signature = json.loads((run_dir / "run.json").read_text())
    current, replay = stage_batch_sizes(saved_signature, args.stage)
    train_config = make_stage_config(args, plan, run_dir, args.stage, batch_size=current + replay)
    replay_indices = None
    if replay:
        counts = replay_counts(saved_signature, len(plan["tasks"]))
        if not counts:
            raise ValueError("Saved experiment is missing replay counts")
        replay_indices = load_replay_prefix(run_dir / "replay_indices.npy", counts, args.stage)
    logging.info(
        "Stage %d for suite task %d uses %d current + %d replay = %d samples per update",
        args.stage,
        plan["tasks"][args.stage]["suite_task_id"],
        current,
        replay,
        train_config.batch_size,
    )
    finalize = None
    if args.dmpel:
        from openpi.training import dmpel

        finalize = functools.partial(
            dmpel.finish_stage,
            prior=[dmpel_replay_path(run_dir, stage) for stage in range(args.stage)],
            destination=dmpel_replay_path(run_dir, args.stage),
            replay_steps=args.dmpel_replay_steps,
            replay_epochs=args.dmpel_replay_epochs if args.dmpel_multimodal else None,
            replay_learning_rate=args.dmpel_replay_lr,
            seed=train_config.seed,
        )
    train.main(
        train_config,
        metrics_path=train_config.checkpoint_dir / "metrics.jsonl",
        replay_indices=replay_indices,
        before_final_checkpoint=finalize,
    )


def run_sequence(args, plan, plan_hash, run_dir):
    norm_mode = plan.get("normalization")
    per_task_norm = norm_mode in PER_TASK_NORMALIZATION_MODES
    signature = {
        "config": config_name(args),
        "plan_hash": plan_hash,
        "base_params": args.base_params,
        "steps_per_task": args.steps_per_task,
        "batch_size": args.batch_size,
        "fsdp_devices": args.fsdp_devices,
        "seed": args.seed,
    }
    if args.dmpel_multimodal:
        signature["dmpel_replay_epochs"] = args.dmpel_replay_epochs
        signature["dmpel_replay_lr"] = args.dmpel_replay_lr
        signature["dmpel_gemma_targets"] = ["q", "k", "v", "o", "gate", "up", "down"]
    elif args.dmpel:
        signature["dmpel_replay_steps"] = args.dmpel_replay_steps
    if per_task_norm:
        signature["normalization"] = norm_mode
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(run_dir.parent / f".{run_dir.name}.lock", timeout=0):
        run_file = run_dir / "run.json"
        replay_file = run_dir / "replay_indices.npy"
        saved_signature = json.loads(run_file.read_text()) if args.resume else None
        if args.resume and args.dmpel_multimodal:
            saved_signature.setdefault("dmpel_replay_lr", 1e-3)
        replay_settings, buffers = prepare_replay(args, plan["tasks"], saved_signature)
        if not args.resume:
            run_dir.mkdir()
            if buffers is not None:
                np.save(replay_file, buffers, allow_pickle=False)
        if replay_settings:
            signature.update(replay_settings)
            if not args.resume or "er_batch_mode" in saved_signature:
                signature["er_batch_mode"] = "per_loader"
            else:
                logging.info("Resuming legacy ER with --batch-size as the combined batch size")
            signature["replay_indices_sha256"] = hashlib.sha256(replay_file.read_bytes()).hexdigest()
        if args.resume:
            if saved_signature != signature:
                raise ValueError(f"Cannot resume: settings or task plan do not match {run_file}")
        else:
            write_json(run_file, signature)
        counts = replay_counts(replay_settings, len(plan["tasks"]))

        if not per_task_norm:
            norm_dir = run_dir / "normalization" / ASSET_ID
            norm_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.plan.parent / "norm_stats.json", norm_dir / "norm_stats.json")

        order = [task["suite_task_id"] for task in plan["tasks"]]
        for stage in range(args.stop_after_tasks):
            checkpoint = final_checkpoint(run_dir, stage, args.steps_per_task)
            marker = stage_dir(run_dir, stage) / "completed.json"
            metadata = {
                "position": stage,
                "suite_task_id": order[stage],
                "seen_suite_task_ids": order[: stage + 1],
                "plan_hash": plan_hash,
                "steps": args.steps_per_task,
                "checkpoint_step": args.steps_per_task - 1,
                "policy_config": config_name(args),
            }
            if counts:
                metadata["replay_samples"] = sum(counts[:stage])
                if "er_batch_mode" in signature:
                    current, replay = stage_batch_sizes(signature, stage)
                    metadata.update(current_batch_size=current, replay_batch_size=replay)
            norm_task_ids = order[: stage + 1] if per_task_norm else None
            if per_task_norm:
                metadata["normalization"] = norm_mode
            if marker.exists() and (
                json.loads(marker.read_text()) != metadata or not checkpoint_is_complete(checkpoint, norm_task_ids)
            ):
                raise ValueError(f"Completed stage metadata or checkpoint is inconsistent: {marker}")
            if not checkpoint_is_complete(checkpoint, norm_task_ids):
                # A fresh JAX process releases the previous task's GPU and host memory.
                subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--stage", str(stage)],
                    check=True,
                )
                if not checkpoint_is_complete(checkpoint, norm_task_ids):
                    raise FileNotFoundError(f"Final task checkpoint is incomplete: {checkpoint}")
            if args.dmpel and not dmpel_replay_path(run_dir, stage).is_file():
                raise FileNotFoundError(f"DMPEL stage {stage} is missing its coefficient replay file")
            write_json(marker, metadata)
            logging.info("Stage %d complete. Serve %s with config %s", stage, checkpoint, config_name(args))


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    plan, plan_hash = load_plan(args.plan)
    run_dir = args.checkpoint_base_dir / config_name(args) / args.exp_name
    if args.stage is None:
        run_sequence(args, plan, plan_hash, run_dir)
    else:
        train_stage(args, plan, run_dir)


if __name__ == "__main__":
    main()
