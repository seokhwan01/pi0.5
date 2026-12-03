"""Build task index files and normalization using only the first training task."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.shared import normalize
from openpi.training.libero_cl import LIBERO_CL_SUITES
from openpi.training.libero_cl import resolve_task_ids
from openpi.training.libero_cl import suite_task_names


def prepare(data_root, output, repo_id, task_order, suite="libero_10"):
    data_root = Path(data_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if sorted(task_order) != list(range(10)):
        raise ValueError("--task-order must be a permutation of 0 through 9")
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
    first = tasks[0][1]
    stats = {}
    for key, width in (("state", 8), ("actions", 7)):
        values = np.asarray(table[key].take(pa.array(first)).to_pylist(), dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
            raise ValueError(f"Expected finite LIBERO {key} vectors of width {width}")
        if len(values) < 2:
            raise ValueError("At least two first-task frames are required")
        q01, q99 = np.quantile(values, (0.01, 0.99), axis=0)
        # Some tasks keep the gripper at one endpoint for the entire demonstration.
        # Use the LIBERO command range when the first task cannot provide a usable span.
        if key == "actions" and q99[-1] - q01[-1] <= 1e-6:
            q01[-1], q99[-1] = -1.0, 1.0
            print("Using the LIBERO gripper command range [-1, 1] for normalization.")
        stats[key] = normalize.NormStats(
            mean=values.mean(0),
            std=values.std(0),
            q01=q01,
            q99=q99,
        )
    output.mkdir(parents=True)
    normalize.save(output, stats)
    plan = {
        "version": 1,
        "suite": suite,
        "repo_id": repo_id,
        "data_root": str(data_root),
        "normalization": "first_task_only_fixed",
        "tasks": [],
        "norm_stats_sha256": hashlib.sha256((output / "norm_stats.json").read_bytes()).hexdigest(),
    }
    for suite_id, selected in tasks:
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
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {output / 'plan.json'}")
    for task in plan["tasks"]:
        print(f"Task {task['suite_task_id']}: {task['num_frames']} frames | {task['name']}")
    print("Normalization is fixed for all later tasks and evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", default="physical-intelligence/libero")
    parser.add_argument("--suite", choices=LIBERO_CL_SUITES, default="libero_10")
    parser.add_argument("--task-order", type=int, nargs=10, default=list(range(10)))
    args = parser.parse_args()
    prepare(args.data_root, args.output, args.repo_id, args.task_order, suite=args.suite)
