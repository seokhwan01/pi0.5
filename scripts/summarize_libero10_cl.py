"""Summarize LIBERO-Long or LIBERO-Goal rollouts with OrthoSkillVLA's CL metrics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean


def read_stage_results(path, expected_ids, suite="libero_10"):
    if not path.is_file():
        raise FileNotFoundError(f"Missing rollout results: {path}")
    data = json.loads(path.read_text())
    if data["suite"] != suite:
        raise ValueError(f"{path}: expected suite {suite}")

    tasks = data["tasks"]
    ids = [task["task_id"] for task in tasks]
    if len(ids) != len(expected_ids) or set(ids) != set(expected_ids):
        raise ValueError(f"{path}: expected exactly task IDs {expected_ids}, got {ids}")
    rates = {}
    trial_counts = set()
    for task in tasks:
        successes, trials = task["successes"], task["trials"]
        if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials or trials == 0:
            raise ValueError(f"{path}: invalid rollout counts for task {task['task_id']}")
        rates[task["task_id"]] = successes / trials
        trial_counts.add(trials)
    if len(trial_counts) != 1:
        raise ValueError(f"{path}: all tasks must use the same rollout count")
    return [rates[task_id] for task_id in expected_ids], trial_counts.pop(), data.get("evaluation")


def cl_metrics(matrix):
    """OrthoSkillVLA metrics from the lower triangle, with one row per learning stage."""
    n = len(matrix)
    return {
        "FWT": fmean(matrix[i][i] for i in range(n)),
        "NBT": (
            fmean(fmean(matrix[j][j] - matrix[i][j] for i in range(j + 1, n)) for j in range(n - 1)) if n > 1 else None
        ),
        "AUC": fmean(fmean(matrix[i][j] for i in range(j, n)) for j in range(n)),
        "Final SR": fmean(matrix[-1]),
    }


def write_report(plan_path, results_dir, output_dir, stages, method):
    plan = json.loads(plan_path.read_text())
    suite = plan.get("suite")
    task_order = [task["suite_task_id"] for task in plan["tasks"]]
    suite_labels = {"libero_10": "LIBERO-10", "libero_goal": "LIBERO-Goal"}
    if suite not in suite_labels or sorted(task_order) != list(range(10)):
        raise ValueError("Expected a LIBERO-Long or LIBERO-Goal plan with ten distinct suite task IDs")
    task_order = task_order[:stages]
    matrix = []
    settings = None
    for stage in range(stages):
        path = results_dir / f"task_{stage:02d}.json"
        rates, trials, evaluation = read_stage_results(path, task_order[: stage + 1], suite)
        if not matrix:
            settings = (trials, evaluation)
        elif settings != (trials, evaluation):
            raise ValueError(f"{path}: rollout settings differ from the first stage")
        matrix.append(rates)

    metrics = cl_metrics(matrix)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "success_matrix.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "learned_suite_task_id", *(f"suite_task_{task_id}_sr_pct" for task_id in task_order)])
        for stage, rates in enumerate(matrix):
            writer.writerow(
                [stage + 1, task_order[stage], *(100 * rate for rate in rates), *([""] * (stages - stage - 1))]
            )

    # The paper reports FWT/NBT/AUC as fractions and Final SR as a percentage.
    scores = ["—" if value is None else f"{value:.4f}" for value in metrics.values()]
    scores[-1] = f"{100 * metrics['Final SR']:.2f}"
    summary = [
        f"{suite_labels[suite]} · {stages}/10 stages · {settings[0]} rollouts per cell",
        f"Suite task ID order: {task_order}",
        "",
        "| Method | FWT ↑ | NBT ↓ | AUC ↑ | Final SR (%) ↑ |",
        "|---|---:|---:|---:|---:|",
        f"| {method} | {' | '.join(scores)} |",
        "",
        "Rollout success rates (%). Rows are completed stages, columns are suite task IDs.",
        "",
        f"| Stage | {' | '.join(map(str, task_order))} |",
        f"|---|{'---:|' * stages}",
    ]
    for stage, rates in enumerate(matrix):
        cells = [f"{100 * rate:.1f}" for rate in rates] + ["—"] * (stages - stage - 1)
        summary.append(f"| {stage + 1} | {' | '.join(cells)} |")
    report = "\n".join(summary) + "\n"
    (output_dir / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Defaults to --results-dir.")
    parser.add_argument("--stages", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--method", default="Pi0.5 + Vision InfLoRA")
    args = parser.parse_args()
    write_report(args.plan, args.results_dir, args.output_dir or args.results_dir, args.stages, args.method)
