"""Build task index files and normalization statistics for LIBERO."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.shared import normalize
from openpi.training.libero_cl import FIRST_TASK_NORM
from openpi.training.libero_cl import LIBERO_CL_SUITES
from openpi.training.libero_cl import PER_TASK_NORMALIZATION_MODES
from openpi.training.libero_cl import PER_TASK_QUANTILE
from openpi.training.libero_cl import PER_TASK_ZSCORE
from openpi.training.libero_cl import resolve_task_ids
from openpi.training.libero_cl import suite_task_names


def compute_norm_stats(table, indices, *, use_quantiles):
    stats = {}
    for key, width in (("state", 8), ("actions", 7)):
        values = np.asarray(table[key].take(pa.array(indices)).to_pylist(), dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
            raise ValueError(f"Expected finite LIBERO {key} vectors of width {width}")
        if len(values) < 2:
            raise ValueError("At least two frames are required to compute normalization statistics")
        mean, std = values.mean(0), values.std(0)
        if not use_quantiles:
            stats[key] = normalize.NormStats(mean=mean, std=std)
            continue
        q01, q99 = np.quantile(values, (0.01, 0.99), axis=0)
        # A task can keep the gripper at one endpoint throughout its demonstrations.
        if key == "actions" and q99[-1] - q01[-1] <= 1e-6:
            q01[-1], q99[-1] = -1.0, 1.0
            print("Using the LIBERO gripper command range [-1, 1] for normalization.")
        stats[key] = normalize.NormStats(mean=mean, std=std, q01=q01, q99=q99)
    return stats


def prepare(data_root, output, repo_id, task_order, suite="libero_10", *, normalization=FIRST_TASK_NORM):
    data_root = Path(data_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if sorted(task_order) != list(range(10)):
        raise ValueError("--task-order must be a permutation of 0 through 9")
    if normalization not in (FIRST_TASK_NORM, *PER_TASK_NORMALIZATION_MODES):
        raise ValueError(f"Unsupported LIBERO normalization mode: {normalization}")
    records = [json.loads(line) for line in (data_root / "meta/tasks.jsonl").read_text().splitlines() if line]
    names = suite_task_names(Path(__file__).resolve().parents[1], suite)
    ids = resolve_task_ids(records, names)
    paths = sorted((data_root / "data").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No LeRobot parquet files under {data_root / 'data'}")
    # Read only small numeric columns, never decode images during preparation.
    columns = ["index", "task_index", "state", "actions"]
    tables = [pq.read_table(path, columns=columns) for path in paths]
    table = pa.concat_tables(tables)
    frame_indices = np.asarray(table["index"]).reshape(-1)
    if not np.array_equal(frame_indices, np.arange(len(table))):
        raise ValueError("Dataset parquet order must have contiguous global frame indices from zero")
    task_ids = np.asarray(table["task_index"]).reshape(-1)
    tasks = []
    for suite_id in task_order:
        selected = np.flatnonzero(task_ids == ids[suite_id]).astype(np.int64)
        if not len(selected):
            raise ValueError(f"No frames for {suite} task {suite_id}: {names[suite_id]}")
        tasks.append((suite_id, selected))
    per_task_norm = normalization in PER_TASK_NORMALIZATION_MODES
    norm_indices = tasks if per_task_norm else tasks[:1]
    stats = [
        compute_norm_stats(table, indices, use_quantiles=normalization != PER_TASK_ZSCORE)
        for _, indices in norm_indices
    ]
    output.mkdir(parents=True)
    plan = {
        "version": 1,
        "suite": suite,
        "repo_id": repo_id,
        "data_root": str(data_root),
        "normalization": normalization,
    }
    if not per_task_norm:
        normalize.save(output, stats[0])
        plan["norm_stats_sha256"] = hashlib.sha256((output / "norm_stats.json").read_bytes()).hexdigest()
    plan["tasks"] = []
    for position, (suite_id, selected) in enumerate(tasks):
        filename = f"task_{suite_id:02d}.npy"
        np.save(output / filename, selected)
        plan["tasks"].append(
            {
                "suite_task_id": suite_id,
                "dataset_task_id": ids[suite_id],
                "name": names[suite_id],
                "indices": filename,
                "num_frames": len(selected),
                "indices_sha256": hashlib.sha256((output / filename).read_bytes()).hexdigest(),
            }
        )
        if per_task_norm:
            norm_dir = output / normalize.task_asset_id("normalization", suite_id)
            normalize.save(norm_dir, stats[position])
            plan["tasks"][-1]["norm_stats_sha256"] = hashlib.sha256(
                (norm_dir / "norm_stats.json").read_bytes()
            ).hexdigest()
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {output / 'plan.json'}")
    for task in plan["tasks"]:
        print(f"Task {task['suite_task_id']}: {task['num_frames']} frames | {task['name']}")
    if normalization == PER_TASK_QUANTILE:
        print("Pi0.5 q01/q99 normalization statistics are saved per task.")
    elif normalization == PER_TASK_ZSCORE:
        print("Z-score normalization statistics are saved per task.")
    else:
        print("Normalization is fixed for all later tasks and evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", default="physical-intelligence/libero")
    parser.add_argument("--suite", choices=LIBERO_CL_SUITES, default="libero_10")
    parser.add_argument("--task-order", type=int, nargs=10, default=list(range(10)))
    norm_options = parser.add_mutually_exclusive_group()
    norm_options.add_argument(
        "--per-task-norm",
        dest="normalization",
        action="store_const",
        const=PER_TASK_QUANTILE,
        help="Save Pi0.5 q01/q99 normalization statistics per task for SeqLoRA and ER.",
    )
    norm_options.add_argument(
        "--per-task-zscore",
        dest="normalization",
        action="store_const",
        const=PER_TASK_ZSCORE,
        help="Save z-score normalization statistics per task for SeqLoRA and ER.",
    )
    parser.set_defaults(normalization=FIRST_TASK_NORM)
    args = parser.parse_args()
    prepare(
        args.data_root, args.output, args.repo_id, args.task_order, suite=args.suite, normalization=args.normalization
    )
