"""Task isolation and normalization for LIBERO continual learning."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from openpi.shared import normalize

LIBERO_CL_SUITES = ("libero_10", "libero_goal")
FIRST_TASK_NORM = "first_task_only_fixed"
PER_TASK_QUANTILE = "per_task_quantile"
PER_TASK_ZSCORE = "per_task_zscore"
PER_TASK_NORMALIZATION_MODES = (PER_TASK_QUANTILE, PER_TASK_ZSCORE)

LORA_RANK_OPTIONS = {
    "siglip_rank": "SigLIP",
    "gemma_rank": "Gemma",
    "action_expert_rank": "Action Expert",
}
DEFAULT_LORA_RANKS = {"SigLIP": 10, "Gemma": 16, "Action Expert": 32}

PROTECTION_THRESHOLD_OPTIONS = {
    "siglip_threshold": "SigLIP",
    "gemma_threshold": "Gemma",
    "action_expert_threshold": "Action Expert",
}


def add_lora_rank_arguments(parser):
    parser.add_argument("--rank", type=int, help="Use a common rank instead of the module defaults (10, 16, 32)")
    for option, module in LORA_RANK_OPTIONS.items():
        parser.add_argument(f"--{option.replace('_', '-')}", type=int, help=f"Override the LoRA rank for {module}")
    parser.add_argument(
        "--freeze-vision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep SigLIP fully frozen and apply K/V LoRA only to Gemma and Action Expert",
    )


def resolve_lora_ranks(args, previous_signature, *, vision_only=False, freeze_vision=False):
    """Resolve active ranks and persist the effective per-module defaults for resume."""
    if vision_only and freeze_vision:
        raise ValueError("--freeze-vision cannot be combined with --inflora-targets vision")
    saved = previous_signature or {}
    if args.rank is None:
        args.rank = saved.get("rank")
    if args.rank is not None and args.rank <= 0:
        raise ValueError("LoRA rank must be positive")
    active_modules = dict(DEFAULT_LORA_RANKS)
    if vision_only:
        active_modules = {"SigLIP": active_modules["SigLIP"]}
    elif freeze_vision:
        active_modules.pop("SigLIP")
    ranks = {module: default if args.rank is None else args.rank for module, default in active_modules.items()}
    overrides = {}
    for option, module in LORA_RANK_OPTIONS.items():
        requested = getattr(args, option)
        rank = saved.get(option) if requested is None else requested
        if rank is None:
            continue
        if module not in ranks:
            raise ValueError(f"Cannot set a rank for {module} when its LoRA is disabled")
        if rank <= 0:
            raise ValueError(f"LoRA rank for {module} must be positive")
        ranks[module] = rank
        overrides[option] = rank
    if args.rank is None:
        # Store the resolved rank even if it came from a default that may change later.
        overrides = {option: ranks[module] for option, module in LORA_RANK_OPTIONS.items() if module in ranks}
    return ranks, overrides


def add_protection_threshold_arguments(parser):
    parser.add_argument("--threshold-start", type=float, default=0.95)
    parser.add_argument("--threshold-end", type=float, default=1.0)
    for option, module in PROTECTION_THRESHOLD_OPTIONS.items():
        parser.add_argument(
            f"--{option.replace('_', '-')}",
            type=float,
            help=f"Use a fixed prior-task protection threshold for {module} instead of the common schedule.",
        )


def resolve_protection_threshold_overrides(args, previous_signature, module_ranks):
    if not 0 < args.threshold_start <= args.threshold_end <= 1 or args.threshold_start == 1:
        raise ValueError("Require 0 < threshold-start < 1 and threshold-start <= threshold-end <= 1")
    saved = previous_signature or {}
    overrides = {}
    for option, module in PROTECTION_THRESHOLD_OPTIONS.items():
        requested = getattr(args, option)
        value = saved.get(option) if requested is None else requested
        if value is None:
            continue
        if module not in module_ranks:
            raise ValueError(f"Cannot set a protection threshold for {module} when its LoRA is disabled")
        if not 0 < value < 1:
            raise ValueError(f"Protection threshold for {module} must be strictly between 0 and 1")
        overrides[option] = value
    return overrides


def task_protection_thresholds(args, overrides, module_ranks, position):
    common = args.threshold_start + (args.threshold_end - args.threshold_start) * position / 10
    thresholds = {
        module: overrides.get(option, common)
        for option, module in PROTECTION_THRESHOLD_OPTIONS.items()
        if module in module_ranks
    }
    return common, thresholds


def canonical_instruction(value):
    value = re.sub(r"^.*?SCENE\d+_", "", value)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", value.lower().replace("_", " ")).split())


def suite_task_names(repo_root, suite="libero_10"):
    if suite not in LIBERO_CL_SUITES:
        raise ValueError(f"Unsupported LIBERO suite: {suite}")
    source = Path(repo_root) / "third_party/libero/libero/libero/benchmark/libero_suite_task_map.py"
    if not source.is_file():
        raise FileNotFoundError("LIBERO submodule missing; run git submodule update --init --recursive")
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "libero_task_map" for target in node.targets
        ):
            return ast.literal_eval(node.value)[suite]
    raise ValueError(f"Could not read task names for {suite}")


def resolve_task_ids(task_records, names):
    result = []
    for name in names:
        matches = [r for r in task_records if canonical_instruction(r["task"]) == canonical_instruction(name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one dataset task matching {name}; found {len(matches)}")
        result.append(int(matches[0]["task_index"]))
    if len(set(result)) != len(names):
        raise ValueError("Each suite task must map to a distinct dataset task")
    return result


def load_plan(path):
    path = Path(path).resolve()
    raw = path.read_text()
    plan = json.loads(raw)
    if plan.get("version") != 1 or plan.get("suite") not in LIBERO_CL_SUITES:
        raise ValueError("Expected a version 1 LIBERO-Long or LIBERO-Goal training plan")
    ids = [t["suite_task_id"] for t in plan["tasks"]]
    if sorted(ids) != list(range(10)):
        raise ValueError("Plan must contain each of the ten suite tasks exactly once")
    mode = plan.get("normalization", FIRST_TASK_NORM)
    if mode not in (FIRST_TASK_NORM, *PER_TASK_NORMALIZATION_MODES):
        raise ValueError(f"Unsupported LIBERO normalization mode: {mode}. Regenerate the plan with prepare_libero10.py.")
    per_task_norm = mode in PER_TASK_NORMALIZATION_MODES
    if per_task_norm and len({task["dataset_task_id"] for task in plan["tasks"]}) != len(ids):
        raise ValueError("Per-task normalization requires distinct dataset task IDs")
    for task in plan["tasks"]:
        indices = np.load(path.parent / task["indices"], allow_pickle=False)
        if indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0):
            raise ValueError(f"Invalid frame indices for task {task['suite_task_id']}")
        digest = hashlib.sha256((path.parent / task["indices"]).read_bytes()).hexdigest()
        if digest != task["indices_sha256"]:
            raise ValueError("Task indices changed after the plan was created")
        if per_task_norm:
            asset_id = normalize.task_asset_id("normalization", task["suite_task_id"])
            norm_path = path.parent / asset_id / "norm_stats.json"
            if hashlib.sha256(norm_path.read_bytes()).hexdigest() != task["norm_stats_sha256"]:
                raise ValueError(f"Normalization changed after the plan was created: {norm_path}")
    if not per_task_norm:
        norm_digest = hashlib.sha256((path.parent / "norm_stats.json").read_bytes()).hexdigest()
        if norm_digest != plan["norm_stats_sha256"]:
            raise ValueError("Normalization changed after the plan was created")
    return plan, hashlib.sha256(raw.encode()).hexdigest()


class StepBatchSampler:
    """Sample with replacement; batch identities are reproducible after resume."""

    def __init__(self, size, batch_size, start_step, stop_step, seed):
        if min(size, batch_size) <= 0 or not 0 <= start_step <= stop_step:
            raise ValueError("Invalid sampler size or step range")
        self.size, self.batch_size = size, batch_size
        self.start_step, self.stop_step, self.seed = start_step, stop_step, seed

    def __iter__(self):
        for step in range(self.start_step, self.stop_step):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            yield rng.integers(0, self.size, size=self.batch_size).tolist()

    def __len__(self):
        return self.stop_step - self.start_step
