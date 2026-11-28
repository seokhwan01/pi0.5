"""Task isolation and fixed normalization for LIBERO-10 continual learning."""

import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np

LORA_RANK_OPTIONS = {
    "siglip_rank": "SigLIP",
    "gemma_rank": "Gemma",
    "action_expert_rank": "Action Expert",
}
DEFAULT_LORA_RANKS = {"SigLIP": 10, "Gemma": 16, "Action Expert": 32}


def add_lora_rank_arguments(parser):
    parser.add_argument("--rank", type=int, help="Use a common rank instead of the module defaults (10, 16, 32)")
    for option, module in LORA_RANK_OPTIONS.items():
        parser.add_argument(f"--{option.replace('_', '-')}", type=int, help=f"Override the LoRA rank for {module}")


def resolve_lora_ranks(args, previous_signature, *, vision_only=False):
    """Resolve active ranks and persist the effective per-module defaults for resume."""
    saved = previous_signature or {}
    if args.rank is None:
        args.rank = saved.get("rank")
    if args.rank is not None and args.rank <= 0:
        raise ValueError("LoRA rank must be positive")
    ranks = {
        module: default if args.rank is None else args.rank
        for module, default in DEFAULT_LORA_RANKS.items()
        if not vision_only or module == "SigLIP"
    }
    overrides = {}
    for option, module in LORA_RANK_OPTIONS.items():
        requested = getattr(args, option)
        rank = saved.get(option) if requested is None else requested
        if rank is None:
            continue
        if module not in ranks:
            raise ValueError(f"Cannot set a rank for {module} when training SigLIP only")
        if rank <= 0:
            raise ValueError(f"LoRA rank for {module} must be positive")
        ranks[module] = rank
        overrides[option] = rank
    if args.rank is None:
        # Store the resolved rank even if it came from a default that may change later.
        overrides = {option: ranks[module] for option, module in LORA_RANK_OPTIONS.items() if module in ranks}
    return ranks, overrides


def canonical_instruction(value):
    value = re.sub(r"^.*?SCENE\d+_", "", value)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", value.lower().replace("_", " ")).split())


def suite_task_names(repo_root):
    source = Path(repo_root) / "third_party/libero/libero/libero/benchmark/libero_suite_task_map.py"
    if not source.is_file():
        raise FileNotFoundError("LIBERO submodule missing; run git submodule update --init --recursive")
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "libero_task_map" for target in node.targets
        ):
            return ast.literal_eval(node.value)["libero_10"]
    raise ValueError("Could not read LIBERO-10 task names")


def resolve_task_ids(task_records, names):
    result = []
    for name in names:
        matches = [r for r in task_records if canonical_instruction(r["task"]) == canonical_instruction(name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one dataset task matching {name}; found {len(matches)}")
        result.append(int(matches[0]["task_index"]))
    if len(set(result)) != 10:
        raise ValueError("LIBERO-10 must map to ten distinct dataset tasks")
    return result


def load_plan(path):
    path = Path(path).resolve()
    raw = path.read_text()
    plan = json.loads(raw)
    if plan.get("version") != 1 or plan.get("suite") != "libero_10":
        raise ValueError("Expected a version 1 LIBERO-10 training plan")
    ids = [t["suite_task_id"] for t in plan["tasks"]]
    if sorted(ids) != list(range(10)):
        raise ValueError("Plan must contain each LIBERO-10 task exactly once")
    for task in plan["tasks"]:
        indices = np.load(path.parent / task["indices"], allow_pickle=False)
        if indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0):
            raise ValueError(f"Invalid frame indices for task {task['suite_task_id']}")
        digest = hashlib.sha256((path.parent / task["indices"]).read_bytes()).hexdigest()
        if digest != task["indices_sha256"]:
            raise ValueError("Task indices changed after the plan was created")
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
