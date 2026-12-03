"""Single-GPU Pi0.5 InfLoRA continual training on LIBERO-Long or LIBERO-Goal."""

import argparse
import contextlib
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import time

# JAX is used for transforms/tree utilities only; reserve GPU memory for PyTorch.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
import safetensors.torch
import torch
import tqdm_loggable.auto as tqdm

from openpi.models_pytorch.attention_lora import Pi05InfLoRA
from openpi.models_pytorch.attention_lora import VisionInfLoRA
from openpi.models_pytorch.attention_lora import summarize_gradient_energy
from openpi.models_pytorch.attention_lora import transformer_stack
from openpi.training.libero_cl import LORA_RANK_OPTIONS
from openpi.training.libero_cl import PROTECTION_THRESHOLD_OPTIONS
from openpi.training.libero_cl import StepBatchSampler
from openpi.training.libero_cl import add_lora_rank_arguments
from openpi.training.libero_cl import add_protection_threshold_arguments
from openpi.training.libero_cl import load_plan
from openpi.training.libero_cl import resolve_lora_ranks
from openpi.training.libero_cl import resolve_protection_threshold_overrides
from openpi.training.libero_cl import task_protection_thresholds


def environment_report():
    patched = False
    try:
        from transformers.models.siglip import check

        patched = check.check_whether_transformers_replace_is_installed_correctly()
    except ImportError:
        pass
    return {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bfloat16": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        "transformers_replace": patched,
    }


def collate(items):
    return jax.tree.map(lambda *xs: torch.as_tensor(np.stack([np.asarray(x) for x in xs])), *items)


def make_loader(dataset, args, start, stop, seed):
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=StepBatchSampler(len(dataset), args.batch_size, start, stop, seed),
        num_workers=args.num_workers,
        collate_fn=collate,
        multiprocessing_context="spawn" if args.num_workers else None,
        generator=torch.Generator().manual_seed(seed),
    )


def observation_from_batch(batch, device):
    from openpi.models.model import Observation

    batch = jax.tree.map(lambda x: x.to(device), batch)
    return Observation.from_dict(batch), batch["actions"].float()


def collect_statistics(model, adapter, dataset, args, seed, device):
    from openpi.models_pytorch.preprocessing_pytorch import preprocess_observation_pytorch

    model.eval()
    full_model = isinstance(adapter, Pi05InfLoRA)
    # The full-model pass samples action noise and time. Keep statistics out of the training RNG stream.
    rng_context = (
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])
        if full_model
        else contextlib.nullcontext()
    )
    with rng_context, adapter.collect():
        for batch in make_loader(dataset, args, 0, args.stat_batches, seed):
            obs, actions = observation_from_batch(batch, device)
            if full_model:
                adapter.set_observation_masks(obs)
                model(obs, actions, preprocess_train=False)
                continue
            obs = preprocess_observation_pytorch(obs, train=False)
            for name, image in obs.images.items():
                # Do not let padded cameras (right wrist for LIBERO) enter GPM.
                valid = obs.image_masks[name].bool()
                if valid.any():
                    model.paligemma_with_expert.embed_image(image[valid])


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


@contextlib.contextmanager
def wandb_task(args, task_dir, task, module_ranks, suite, thresholds):
    if not args.wandb_enabled or os.environ.get("WANDB_MODE") == "disabled":
        yield None
        return

    import wandb

    run_name = task_dir.parent.name
    id_path = task_dir / "wandb_id.txt"
    resume = {"id": id_path.read_text().strip(), "resume": "allow"} if args.resume and id_path.is_file() else {}
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT") or "openpi",
        group=os.environ.get("WANDB_RUN_GROUP") or run_name,
        name=f"{run_name}/{task_dir.name}",
        config={
            "method": args.method,
            "suite": suite,
            "suite_task_id": task["suite_task_id"],
            "rank": args.rank,
            "module_ranks": module_ranks,
            "protection_thresholds": thresholds,
            "freeze_vision": args.freeze_vision,
            "batch_size": args.batch_size,
            "steps_per_task": args.steps_per_task,
            "stat_batches": args.stat_batches,
            "learning_rate": args.lr,
            "seed": args.seed,
            "inflora_targets": args.inflora_targets,
        },
        **resume,
    ) as run:
        tmp_path = id_path.with_suffix(".tmp")
        tmp_path.write_text(run.id + "\n")
        tmp_path.replace(id_path)
        yield run


def log_camera_views(run, batch, step):
    import wandb

    images = list(batch["image"].values())
    previews = [
        wandb.Image(np.concatenate([image[index].numpy() for image in images], axis=1))
        for index in range(min(5, len(images[0])))
    ]
    run.log({"camera_views": previews}, step=max(step, run.step))


@torch.no_grad()
def split_matrix_norm(model):
    """Cache the fixed part of the OpenPI-style matrix parameter norm for this task."""
    embedding_weights = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)}
    fixed = torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
    trainable = []
    for name, parameter in model.named_parameters():
        if parameter.ndim <= 1 or id(parameter) in embedding_weights or ".lm_head." in f".{name}.":
            continue
        if parameter.requires_grad:
            trainable.append(parameter)
        else:
            fixed += torch.linalg.vector_norm(parameter, dtype=torch.float32).square()
    for name, buffer in model.named_buffers():
        if name.endswith(".lora_A"):
            fixed += torch.linalg.vector_norm(buffer, dtype=torch.float32).square()
    return fixed, trainable


@torch.no_grad()
def matrix_param_norm(fixed, trainable):
    if not trainable:
        return fixed.sqrt()
    norms = torch.stack([torch.linalg.vector_norm(parameter, dtype=torch.float32) for parameter in trainable])
    return (fixed + norms.square().sum()).sqrt()


def save_training(adapter, optimizer, step, signature, path):
    atomic_torch_save(
        {
            "signature": signature,
            "step": step,
            "adapter": adapter.adapter_state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        },
        path,
    )


def resolve_lr_schedule(args, previous_signature):
    default_lr, default_warmup = 5e-4, 100
    saved_schedule = None
    if previous_signature is not None:
        saved_schedule = previous_signature.get("lr_schedule")
        default_lr, default_warmup = previous_signature["lr"], previous_signature["warmup_steps"]

    args.lr = default_lr if args.lr is None else args.lr
    args.warmup_steps = default_warmup if args.warmup_steps is None else args.warmup_steps
    if args.lr <= 0 or args.warmup_steps < 0:
        raise ValueError("Require lr > 0 and warmup-steps >= 0")
    if saved_schedule is None:
        return None

    from openpi.training import optimizer as optimizer_config

    schedule = optimizer_config.CosineDecaySchedule(
        **(saved_schedule | {"peak_lr": args.lr, "warmup_steps": args.warmup_steps})
    )
    if schedule.warmup_steps >= schedule.decay_steps:
        raise ValueError("warmup-steps must be smaller than the learning rate schedule's decay_steps")
    return schedule


def report_gradient_energy(args, adapter, model, dataset, device, task, source, training_path, signature):
    checkpoint = torch.load(training_path, map_location="cpu", weights_only=True)
    if checkpoint["signature"] != signature:
        raise ValueError("Training checkpoint configuration mismatch")
    # A stays fixed during a task. Restore it from the saved adapter and measure at zero update.
    initial_adapter = {
        name: torch.zeros_like(value) if name.endswith(".lora_B") else value
        for name, value in checkpoint["adapter"].items()
    }
    adapter.load_adapter_state_dict(initial_adapter)
    position = args.measure_gradients
    stat_seed = args.seed + position * 100003
    torch.manual_seed(stat_seed)
    model.train()
    logging.info("Measuring InfLoRA gradient energy for task %d on %d batches", position, args.stat_batches)
    batches = make_loader(dataset, args, 0, args.stat_batches, stat_seed)
    examples = (observation_from_batch(batch, device) for batch in batches)
    layers = adapter.measure_inflora_gradient_energy((model(obs, actions).mean() for obs, actions in examples))
    summary = summarize_gradient_energy(layers)
    report = {
        "task_position": position,
        "suite_task_id": task["suite_task_id"],
        "source_checkpoint": str(source),
        "adapter_checkpoint": str(training_path),
        "stat_batches": args.stat_batches,
        "stat_seed": stat_seed,
        "summary": summary,
        "layers": layers,
    }
    if args.gradient_report is not None:
        path = Path(args.gradient_report).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        logging.info("Saved gradient energy report to %s", path)
    print(json.dumps({"task_position": position, "summary": summary}, indent=2))


def main(args):
    report = environment_report()
    print(json.dumps(report, indent=2))
    if args.check_environment:
        return
    measuring = args.measure_gradients is not None
    if args.gradient_report is not None and not measuring:
        raise ValueError("--gradient-report requires --measure-gradients")
    if measuring and args.output is None:
        raise ValueError("--measure-gradients requires --output to point to an InfLoRA run")
    if args.output is not None:
        output = Path(args.output).expanduser().resolve()
        run_path = output / "run.json"
    previous_signature = None
    if args.resume or measuring:
        if args.output is None or not run_path.is_file():
            raise FileNotFoundError("No run.json found for the requested run")
        previous_signature = json.loads(run_path.read_text())
        if measuring:
            if previous_signature.get("method", "inflora") != "inflora":
                raise ValueError("The run must have been trained with InfLoRA")
            for field in vars(args).keys() & previous_signature.keys():
                setattr(args, field, previous_signature[field])
            if args.gradient_report is not None and Path(args.gradient_report).expanduser().exists():
                raise FileExistsError(f"Gradient energy report already exists: {args.gradient_report}")
            adapter_path = output / f"task_{args.measure_gradients:02d}" / "training.pt"
            if not adapter_path.is_file():
                raise FileNotFoundError(f"The saved InfLoRA direction is missing: {adapter_path}")
    if args.plan is None or args.base_weights is None or args.output is None:
        raise ValueError("--plan, --base-weights and --output are required for training")
    if not report["transformers_replace"]:
        raise RuntimeError("Install this repository's transformers_replace as documented in examples/libero/README.md")
    if not report["cuda"] or not report["bfloat16"]:
        raise RuntimeError("This trainer requires a CUDA GPU with bfloat16 support")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use one GPU/process; this trainer does not implement DDP statistics reduction")
    if min(args.steps_per_task, args.batch_size, args.stat_batches, args.save_interval, args.cpu_threads) <= 0:
        raise ValueError("Batch counts, training steps and save interval must be positive")
    if not 1 <= args.stop_after_tasks <= 10 or args.num_workers < 0:
        raise ValueError("stop-after-tasks must be 1..10 and num-workers must be nonnegative")
    plan_path = Path(args.plan).expanduser().resolve()
    plan, plan_hash = load_plan(plan_path)
    source = Path(args.base_weights).expanduser().resolve()
    if source.is_dir():
        source = source / "model.safetensors"
    if not source.is_file():
        raise FileNotFoundError(f"Pi0.5 base model.safetensors missing: {source}")
    if output.exists() and previous_signature is None:
        raise FileExistsError(f"Output exists; use --resume or a new output path: {output}")
    if args.inflora_targets is None:
        # Checkpoints created before target selection always used SigLIP only.
        args.inflora_targets = (
            "all" if previous_signature is None else previous_signature.get("inflora_targets", "vision")
        )
    lr_schedule = resolve_lr_schedule(args, previous_signature)
    full_model = args.inflora_targets == "all"
    if args.freeze_vision is None:
        args.freeze_vision = (previous_signature or {}).get("freeze_vision", False)
    module_ranks, rank_overrides = resolve_lora_ranks(
        args, previous_signature, vision_only=not full_model, freeze_vision=args.freeze_vision
    )
    threshold_overrides = resolve_protection_threshold_overrides(args, previous_signature, module_ranks)
    runtime_args = {
        "resume",
        "stop_after_tasks",
        "check_environment",
        "output",
        "num_workers",
        "method",
        "wandb_enabled",
        "inflora_targets",
        "measure_gradients",
        "gradient_report",
        "freeze_vision",
        *LORA_RANK_OPTIONS,
        *PROTECTION_THRESHOLD_OPTIONS,
    }
    signature = {key: value for key, value in vars(args).items() if key not in runtime_args}
    signature.update(rank_overrides)
    signature.update(threshold_overrides)
    if args.freeze_vision:
        signature["freeze_vision"] = True
    if args.inflora_targets == "all" or previous_signature is None or "inflora_targets" in previous_signature:
        signature.update(method=args.method, inflora_targets=args.inflora_targets)
    if lr_schedule is not None:
        signature["lr_schedule"] = dataclasses.asdict(lr_schedule)
    signature.update(plan_hash=plan_hash, base_weights=str(source), plan=str(plan_path))
    if previous_signature is not None and previous_signature != signature:
        raise ValueError("Resume settings or task plan differ from the original run")
    if previous_signature is None:
        output.mkdir(parents=True, exist_ok=True)
        run_path.write_text(json.dumps(signature, indent=2) + "\n")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda:0")

    # Import heavy model/data dependencies only when actually training.
    from openpi.models import pi0_config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.shared import normalize
    from openpi.training import config
    from openpi.training import data_loader

    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        dtype="bfloat16",
        pytorch_compile_mode=None,
    )
    norm_stats = normalize.load(plan_path.parent)
    template = config.get_config("pi05_libero")
    wandb_log_interval = config.get_config("pi05_libero_seq_lora").log_interval
    # The standard pi05_libero policy will find its normalization at this asset id.
    asset_id = template.data.assets.asset_id or template.data.repo_id
    data_factory = dataclasses.replace(
        template.data,
        repo_id=plan["repo_id"],
        base_config=config.DataConfig(prompt_from_task=True, lerobot_root=plan["data_root"]),
    )
    data_config = dataclasses.replace(
        data_factory.create(plan_path.parent, model_config),
        norm_stats=norm_stats,
        lerobot_root=plan["data_root"],
    )

    start_task, gpm_state = 0, None
    for position, task in enumerate(plan["tasks"][: args.measure_gradients]):
        task_dir = output / f"task_{position:02d}"
        completed = task_dir / "completed.json"
        if not completed.exists():
            break
        metadata = json.loads(completed.read_text())
        if metadata["suite_task_id"] != task["suite_task_id"] or metadata["plan_hash"] != plan_hash:
            raise ValueError("Completed checkpoint does not match task plan")
        source = task_dir / "model.safetensors"
        if not source.is_file() or not (task_dir / "gpm.pt").is_file():
            raise FileNotFoundError(f"Incomplete completed checkpoint: {task_dir}")
        start_task = position + 1
    if measuring and start_task != args.measure_gradients:
        raise FileNotFoundError(f"The checkpoint before task {args.measure_gradients} is incomplete")
    if not measuring and start_task >= args.stop_after_tasks:
        logging.info("Requested tasks are already complete")
        return

    learning_rates = None
    warmup = min(args.warmup_steps, args.steps_per_task)
    if lr_schedule is not None and not measuring:
        logging.info("Learning rate schedule: %s", lr_schedule)
        # Compute the shared Optax schedule once on CPU for use by the PyTorch optimizer.
        learning_rates = np.asarray(jax.vmap(lr_schedule.create())(jax.numpy.arange(args.steps_per_task)))

    if start_task:
        gpm_state = torch.load(source.with_name("gpm.pt"), map_location="cpu", weights_only=True)

    model = PI0Pytorch(model_config)
    safetensors.torch.load_model(model, str(source), strict=True)
    model.to(device)
    model.gradient_checkpointing_enable()
    if full_model:
        adapter = Pi05InfLoRA(model, module_ranks, gpm_state, freeze_vision=args.freeze_vision)
    else:
        adapter = VisionInfLoRA(model, module_ranks, gpm_state)
    logging.info(
        "Training %d B parameters across %d blocks", sum(p.numel() for p in adapter.parameters()), len(adapter.layers)
    )
    for stack, rank in module_ranks.items():
        logging.info(
            "%s: %d attention blocks, LoRA rank %d",
            stack,
            sum(transformer_stack(name) == stack for name in adapter.names),
            rank,
        )

    stop_task = start_task + 1 if measuring else args.stop_after_tasks
    for position in range(start_task, stop_task):
        task_started = time.monotonic()
        task = plan["tasks"][position]
        threshold, thresholds = task_protection_thresholds(args, threshold_overrides, module_ranks, position)
        task_dir = output / f"task_{position:02d}"
        task_config = dataclasses.replace(data_config, sample_indices_path=str(plan_path.parent / task["indices"]))
        dataset = data_loader.create_torch_dataset(task_config, model_config.action_horizon, model_config)
        dataset = data_loader.transform_dataset(dataset, task_config)
        logging.info(
            "Task %d / suite task %d: %s (%d frames)", position, task["suite_task_id"], task["name"], len(dataset)
        )
        training_path = task_dir / "training.pt"
        if measuring:
            report_gradient_energy(args, adapter, model, dataset, device, task, source, training_path, signature)
            return
        task_dir.mkdir(exist_ok=True)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.0)
        start_step = 0
        if args.resume and training_path.exists():
            checkpoint = torch.load(training_path, map_location="cpu", weights_only=True)
            if checkpoint["signature"] != signature:
                raise ValueError("Training checkpoint configuration mismatch")
            adapter.load_adapter_state_dict(checkpoint["adapter"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            start_step = checkpoint["step"]
            if not 0 <= start_step <= args.steps_per_task:
                raise ValueError("Invalid training checkpoint step")
            torch.set_rng_state(checkpoint["torch_rng"])
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        else:
            stat_seed = args.seed + position * 100003
            logging.info("Estimating InfLoRA activation subspaces on %d batches", args.stat_batches)
            collect_statistics(model, adapter, dataset, args, stat_seed, device)
            adapter.initialize()
            save_training(adapter, optimizer, 0, signature, training_path)
        model.train()
        loader = make_loader(dataset, args, start_step, args.steps_per_task, args.seed + position * 100003 + 1)
        with (
            wandb_task(args, task_dir, task, module_ranks, plan["suite"], thresholds) as run,
            tqdm.tqdm(
                loader,
                desc=f"task_{position:02d}",
                initial=start_step,
                total=args.steps_per_task,
                unit="step",
                dynamic_ncols=True,
            ) as pbar,
        ):
            if run is not None:
                fixed_norm, trainable_weights = split_matrix_norm(model)
                metric_totals = torch.zeros(3, device=device)
                metric_count = 0
            for step, batch in enumerate(pbar, start=start_step):
                if run is not None and step == start_step and run.summary.get("camera_views") is None:
                    log_camera_views(run, batch, step)
                if learning_rates is not None:
                    lr = float(learning_rates[step])
                elif step < warmup:
                    lr = args.lr * (step + 1) / warmup
                else:
                    fraction = (step - warmup) / max(1, args.steps_per_task - warmup)
                    lr = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                obs, actions = observation_from_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = model(obs, actions).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at task {position}, step {step}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                if step == start_step:
                    if not torch.isfinite(grad_norm) or grad_norm == 0:
                        raise RuntimeError("No nonzero LoRA B gradients")
                    if full_model:
                        active_stacks = {
                            transformer_stack(name)
                            for name, layer in adapter.projections()
                            if layer.lora_B.grad is not None and torch.count_nonzero(layer.lora_B.grad)
                        }
                        logging.info("Nonzero InfLoRA B gradients in: %s", ", ".join(sorted(active_stacks)))
                optimizer.step()
                if step % 10 == 0 or step + 1 == args.steps_per_task:
                    loss_value, grad_value = loss.item(), grad_norm.item()
                    logging.info(
                        "task=%d step=%d loss=%.6f grad=%.5f lr=%.3g",
                        position,
                        step + 1,
                        loss_value,
                        grad_value,
                        lr,
                    )
                if run is not None:
                    param_norm = matrix_param_norm(fixed_norm, trainable_weights)
                    metric_totals += torch.stack((loss.detach(), grad_norm, param_norm))
                    metric_count += 1
                    if step % wandb_log_interval == 0 or step + 1 == args.steps_per_task:
                        avg_loss, avg_grad_norm, avg_param_norm = (metric_totals / metric_count).tolist()
                        run.log(
                            {
                                "loss": avg_loss,
                                "grad_norm": avg_grad_norm,
                                "param_norm": avg_param_norm,
                                "learning_rate": lr,
                            },
                            step=step,
                        )
                        metric_totals.zero_()
                        metric_count = 0
                if (step + 1) % args.save_interval == 0 or step + 1 == args.steps_per_task:
                    save_training(adapter, optimizer, step + 1, signature, training_path)

        logging.info("Updating InfLoRA activation subspaces on %d batches: %s", args.stat_batches, thresholds)
        collect_statistics(model, adapter, dataset, args, args.seed + position * 100003, device)
        adapter.update_gpm(None, thresholds)
        adapter.merge()
        # Export the ordinary Pi0.5 format: no adapter-aware serving changes needed.
        with adapter.merged_model():
            safetensors.torch.save_model(model, str(task_dir / "model.safetensors.tmp"))
        (task_dir / "model.safetensors.tmp").replace(task_dir / "model.safetensors")
        atomic_torch_save(adapter.gpm_state_dict(), task_dir / "gpm.pt")
        normalize.save(task_dir / "assets" / asset_id, norm_stats)
        shutil.copy2(plan_path, task_dir / "plan.json")
        metadata = {
            "position": position,
            "suite": plan["suite"],
            "suite_task_id": task["suite_task_id"],
            "plan_hash": plan_hash,
            "seen_suite_task_ids": [t["suite_task_id"] for t in plan["tasks"][: position + 1]],
            "threshold": threshold,
            "protection_thresholds": thresholds,
            "steps": args.steps_per_task,
            "source": str(source),
            "gpm": {name: {"mode": g.mode, "rank": g.basis.shape[1]} for name, g in adapter.gpm.items()},
        }
        marker = task_dir / "completed.json.tmp"
        marker.write_text(json.dumps(metadata, indent=2) + "\n")
        marker.replace(task_dir / "completed.json")
        source = task_dir / "model.safetensors"
        elapsed = tqdm.tqdm.format_interval(time.monotonic() - task_started)
        logging.info(
            "Completed task %d. Task time this session: %s. Standard policy checkpoint: %s", position, elapsed, task_dir
        )
    logging.info(
        "Finished %d tasks. Run LIBERO rollouts separately; action loss is not a success-rate evaluation.",
        args.stop_after_tasks,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan")
    p.add_argument("--base-weights")
    p.add_argument("--output")
    p.add_argument("--method", choices=("inflora",), default="inflora", help=argparse.SUPPRESS)
    p.add_argument(
        "--inflora-targets",
        choices=("all", "vision"),
        help="InfLoRA attention stacks (new run default: all; legacy checkpoints use vision)",
    )
    add_lora_rank_arguments(p)
    p.add_argument("--steps-per-task", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--stat-batches", type=int, default=128)
    p.add_argument("--lr", type=float, help="Peak learning rate (new run default: 5e-4)")
    p.add_argument("--warmup-steps", type=int, help="Learning rate warmup steps (new run default: 100)")
    add_protection_threshold_arguments(p)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-after-tasks", type=int, default=10)
    p.add_argument(
        "--wandb-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sync training metrics to Weights & Biases (enabled by default).",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--measure-gradients",
        type=int,
        choices=range(10),
        metavar="TASK",
        help="Measure gradient energy at a task's start",
    )
    p.add_argument("--gradient-report", help="Save the gradient energy measurements as JSON")
    p.add_argument("--check-environment", action="store_true")
    return p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(parser().parse_args())
