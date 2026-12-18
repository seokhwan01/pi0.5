import dataclasses
import json
import logging
import os
import pathlib
from typing import Any

import jax
import jax.numpy as jnp

import openpi.models.dmpel as dmpel
import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
import openpi.shared.normalize as _normalize
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi.training import dmpel as _dmpel_training
import openpi.transforms as transforms


def _parse_router_weights(spec: str, experts: int) -> dict[int, jnp.ndarray]:
    """Parse group=E0,E1,... rows in checkpoint expert order."""
    rows = {}
    for entry in spec.split():
        group, _, numbers = entry.partition("=")
        if group not in dmpel.GROUPS:
            raise ValueError(f"Expected group=weights in {dmpel.GROUPS}, got {entry!r}")
        index = dmpel.GROUPS.index(group)
        if index in rows:
            raise ValueError(f"Duplicate router override for {group}")
        try:
            weights = [float(number) for number in numbers.split(",")]
        except ValueError as exc:
            raise ValueError(f"Invalid router weights for {group}: {numbers!r}") from exc
        if len(weights) != experts or any(not 0 <= weight <= 2 for weight in weights):
            raise ValueError(f"{group} requires exactly {experts} finite coefficients in [0, 2]")
        rows[index] = jnp.asarray(weights, dtype=jnp.float32)
    if not rows:
        raise ValueError("Specify at least one router override such as vision=2,0")
    return rows


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    norm_task_id: int | None = None,
    stage_norm_task_id: int | None = None,
    router_trace: bool = False,
    router_weights: str | None = None,
    pre_replay_router: bool = False,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        norm_task_id: LIBERO suite task ID for checkpoints with task-specific normalization.
        stage_norm_task_id: Use this training-stage task's stats for all requests, even on other tasks.
        router_trace: Return DMPEL routing and the expert order in the checkpoint completion record.
        router_weights: Space-delimited group=E0,E1,... overrides for multimodal DMPEL checkpoints.
        pre_replay_router: Restore the saved pre-replay router while keeping the existing policy weights.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_task_id is not None and stage_norm_task_id is not None:
        raise ValueError("Choose either --policy.norm-task-id or --policy.stage-norm-task-id")
    selected_norm_id = stage_norm_task_id if stage_norm_task_id is not None else norm_task_id
    if norm_stats is not None and selected_norm_id is not None:
        raise ValueError("Use either explicit normalization stats or a checkpoint normalization task ID")
    if norm_stats is None:
        # Use the checkpoint's training statistics for both input normalization and action output scaling.
        asset_id = data_config.asset_id
        if asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        assets_dir = checkpoint_dir / "assets"
        if selected_norm_id is not None:
            if not 0 <= selected_norm_id <= 9:
                raise ValueError("LIBERO normalization task ID must be between 0 and 9")
            asset_id = _normalize.task_asset_id(asset_id, selected_norm_id)
        else:
            asset_dir = assets_dir / asset_id
            if not (asset_dir / "norm_stats.json").is_file() and any(asset_dir.glob("task_*/norm_stats.json")):
                raise ValueError(
                    "This checkpoint uses per-task normalization. Set --policy.norm-task-id to the evaluation task ID "
                    "or --policy.stage-norm-task-id to use one training-stage task's stats for all requests."
                )
        norm_stats = _checkpoints.load_norm_stats(assets_dir, asset_id)

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    if router_trace and (is_pytorch or not getattr(train_config.model, "dmpel_experts", 0)):
        raise ValueError("--policy.router-trace requires a JAX DMPEL checkpoint")

    if router_weights is not None and (is_pytorch or not getattr(train_config.model, "dmpel_multimodal", False)):
        raise ValueError("--policy.router-weights requires a JAX multimodal DMPEL checkpoint")
    if pre_replay_router and (is_pytorch or not getattr(train_config.model, "dmpel_multimodal", False)):
        raise ValueError("--policy.pre-replay-router requires a JAX multimodal DMPEL checkpoint")

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        model_config = train_config.model
        # Keep FP32 router and adapter weights when restoring multimodal checkpoints.
        dtype = None if getattr(model_config, "dmpel_multimodal", False) else jnp.bfloat16
        params = _model.restore_params(checkpoint_dir / "params", dtype=dtype)
        if getattr(model_config, "dmpel_experts", 0):
            if ("dmpel_lora_experts" in params) != model_config.dmpel_multimodal:
                raise ValueError("DMPEL checkpoint and policy config disagree on multimodal routing")
            if model_config.dmpel_multimodal and "language" in params["dmpel_lora_experts"]:
                raise ValueError(
                    "This checkpoint uses retired Q/V-only Gemma experts. Use an attention + FFN checkpoint."
                )
            groups = len(dmpel.GROUPS) if model_config.dmpel_multimodal else 2
            experts = params["dmpel_lora_router"]["output"]["bias"].shape[0] // groups
            model_config = dataclasses.replace(model_config, dmpel_experts=experts)
            if pre_replay_router and experts > 1:
                snapshot = checkpoint_dir.parent / _dmpel_training.PRE_REPLAY_ROUTER_FILE
                reference = params["dmpel_lora_router"]
                weights = _dmpel_training.load_pre_replay_router(snapshot, reference)
                params["dmpel_lora_router"] = jax.tree.map(
                    lambda value, old: jax.device_put(value, old.sharding), weights, reference
                )
                logging.info("Using DMPEL pre-replay router from %s", snapshot)
            if router_weights is not None:
                overrides = _parse_router_weights(router_weights, experts)
                sample_kwargs = {**(sample_kwargs or {}), "router_weights": overrides}
                logging.info("Overriding DMPEL router coefficients: %s", router_weights)
        model = model_config.load(params)

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    metadata = train_config.policy_metadata
    if pre_replay_router:
        metadata = {**(metadata or {}), "pre_replay_router": True}
    if router_trace:
        marker = json.loads((checkpoint_dir.parent / "completed.json").read_text())
        task_ids = marker["seen_suite_task_ids"]
        if len(task_ids) != model.dmpel_experts or marker["checkpoint_step"] != int(checkpoint_dir.name):
            raise ValueError("DMPEL checkpoint and completed.json disagree on the expert count or checkpoint step")
        groups = dmpel.GROUPS if model.dmpel_multimodal else ("language", "action")
        metadata = {**(metadata or {}), "router_groups": list(groups), "expert_task_ids": task_ids}
    if norm_task_id is not None:
        metadata = {**(metadata or {}), "norm_task_id": norm_task_id}
    elif stage_norm_task_id is not None:
        metadata = {**(metadata or {}), "stage_norm_task_id": stage_norm_task_id}
    use_quantiles = data_config.use_quantile_norm
    if selected_norm_id is not None:
        use_quantiles = _normalize.has_quantiles(norm_stats)

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=use_quantiles),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=use_quantiles),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=metadata,
        is_pytorch=is_pytorch,
        router_trace=router_trace,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
