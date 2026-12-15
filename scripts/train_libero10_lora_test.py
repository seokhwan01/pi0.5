import json
import sys
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from openpi.training.libero_er import ReplayBatchSampler

from . import train_libero10_lora as runner


@pytest.mark.parametrize("batch_size", [3, 8, 32])
@pytest.mark.parametrize("option", [("--replay-samples-per-task", "1000"), ("--replay-2pct",), ("--replay-10pct",)])
def test_er_batch_size_is_per_loader(monkeypatch, tmp_path, option, batch_size):
    tasks = [{"suite_task_id": i, "indices": f"{i}.npy"} for i in (5, 8)]
    for task in tasks:
        np.save(tmp_path / task["indices"], np.arange(1200))
    (tmp_path / "norm_stats.json").write_text("{}")
    plan = {"tasks": tasks, "repo_id": "fixture", "data_root": str(tmp_path)}
    argv = [
        "train_libero10_lora.py",
        "--plan",
        str(tmp_path / "plan.json"),
        "--exp-name",
        "test",
        "--stop-after-tasks",
        "2",
        "--batch-size",
        str(batch_size),
        "--no-wandb-enabled",
        *option,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = runner.parse_args()
    run_dir = tmp_path / "test"
    # Exercise the real stage configs and replay sampler without launching a GPU job.
    batches = []

    def record_batch(config, *, replay_indices, **_kwargs):
        if replay_indices is None:
            batches.append((config.batch_size, 0))
            return
        sampler = ReplayBatchSampler(1200, len(replay_indices), config.batch_size, config.seed)
        batch = next(iter(sampler))
        batches.append((sum(i < 1200 for i in batch), sum(i >= 1200 for i in batch)))

    def launch_stage(command, **_kwargs):
        args.stage = int(command[-1])
        runner.train_stage(args, plan, run_dir)
        runner.final_checkpoint(run_dir, args.stage, args.steps_per_task).mkdir(parents=True)

    monkeypatch.setitem(sys.modules, "train", SimpleNamespace(main=record_batch))
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=launch_stage))
    monkeypatch.setattr(runner, "checkpoint_is_complete", lambda path, _ids: path.is_dir())
    runner.run_sequence(args, plan, "hash", run_dir)
    assert batches == [(batch_size, 0), (batch_size, batch_size)]
    args.resume = True
    runner.run_sequence(args, plan, "hash", run_dir)
    assert len(batches) == 2
    for stage, (current, replay) in enumerate(batches):
        marker = json.loads((runner.stage_dir(run_dir, stage) / "completed.json").read_text())
        assert (marker["current_batch_size"], marker["replay_batch_size"]) == (current, replay)


def test_legacy_er_keeps_original_total_and_other_methods_keep_fixed_size():
    legacy = {"batch_size": 16, "replay_samples_per_task": 1000}
    assert runner.stage_batch_sizes(legacy, 0) == (16, 0)
    assert runner.stage_batch_sizes(legacy, 4) == (8, 8)
    assert runner.stage_batch_sizes({"batch_size": 16}, 4) == (16, 0)
    assert runner.stage_batch_sizes({"batch_size": 16, "dmpel_replay_epochs": 10}, 4) == (16, 0)
