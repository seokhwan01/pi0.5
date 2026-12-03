import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi.shared import normalize
from openpi.training.libero_cl import StepBatchSampler
from openpi.training.libero_cl import add_lora_rank_arguments
from openpi.training.libero_cl import add_protection_threshold_arguments
from openpi.training.libero_cl import canonical_instruction
from openpi.training.libero_cl import load_plan
from openpi.training.libero_cl import resolve_lora_ranks
from openpi.training.libero_cl import resolve_protection_threshold_overrides
from openpi.training.libero_cl import resolve_task_ids
from openpi.training.libero_cl import task_protection_thresholds
from openpi.transforms import Normalize
from scripts import prepare_libero10


def test_suite_ids_are_not_assumed_to_equal_dataset_ids():
    names = [f"KITCHEN_SCENE1_do_task_{i}" for i in range(10)]
    records = [{"task_index": 30 + i, "task": f"do task {i}"} for i in range(10)]
    records.append({"task_index": 0, "task": "another suite task"})
    assert resolve_task_ids(records, names) == list(range(30, 40))
    records.append({"task_index": 100, "task": "Do task 0."})
    with pytest.raises(ValueError, match="exactly one"):
        resolve_task_ids(records, names)


def test_scene10_and_instruction_normalization():
    assert canonical_instruction("KITCHEN_SCENE10_put_the_bowl_on_the_plate") == "put the bowl on the plate"
    assert canonical_instruction("Put the bowl on the plate.") == "put the bowl on the plate"


def test_sampler_resume_and_single_task_bounds():
    full = list(StepBatchSampler(7, 4, 0, 10, seed=99))
    resumed = list(StepBatchSampler(7, 4, 4, 10, seed=99))
    assert full[4:] == resumed
    assert np.min(full) >= 0
    assert np.max(full) < 7
    assert full != list(StepBatchSampler(7, 4, 0, 10, seed=100))


def test_lora_rank_defaults_preserve_saved_ranks_on_resume():
    parser = argparse.ArgumentParser()
    add_lora_rank_arguments(parser)
    ranks, overrides = resolve_lora_ranks(parser.parse_args([]), None)
    assert ranks == {"SigLIP": 10, "Gemma": 16, "Action Expert": 32}
    assert overrides == {"siglip_rank": 10, "gemma_rank": 16, "action_expert_rank": 32}
    assert resolve_lora_ranks(parser.parse_args([]), {"rank": None, **overrides}) == (ranks, overrides)

    legacy_ranks, legacy_overrides = resolve_lora_ranks(parser.parse_args([]), {"rank": 10})
    assert legacy_ranks == dict.fromkeys(ranks, 10)
    assert legacy_overrides == {}
    assert resolve_lora_ranks(parser.parse_args([]), None, vision_only=True) == ({"SigLIP": 10}, {"siglip_rank": 10})


def test_freezing_vision_uses_only_gemma_and_action_expert_ranks():
    parser = argparse.ArgumentParser()
    add_lora_rank_arguments(parser)
    args = parser.parse_args(["--freeze-vision"])
    ranks, overrides = resolve_lora_ranks(args, None, freeze_vision=args.freeze_vision)
    assert ranks == {"Gemma": 16, "Action Expert": 32}
    assert overrides == {"gemma_rank": 16, "action_expert_rank": 32}

    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_lora_ranks(args, None, vision_only=True, freeze_vision=True)
    with pytest.raises(ValueError, match="SigLIP"):
        resolve_lora_ranks(parser.parse_args(["--siglip-rank", "10"]), None, freeze_vision=True)


def test_protection_threshold_override_preserves_the_schedule_and_resume_settings():
    parser = argparse.ArgumentParser()
    add_protection_threshold_arguments(parser)
    ranks = {"Gemma": 16, "Action Expert": 32}
    defaults = parser.parse_args([])
    assert resolve_protection_threshold_overrides(defaults, None, ranks) == {}
    args = parser.parse_args(["--action-expert-threshold", "0.99"])
    saved = resolve_protection_threshold_overrides(args, None, ranks)
    assert saved == {"action_expert_threshold": 0.99}
    assert resolve_protection_threshold_overrides(defaults, saved, ranks) == saved
    assert task_protection_thresholds(args, saved, ranks, position=1) == (
        0.955,
        {"Gemma": 0.955, "Action Expert": 0.99},
    )

    with pytest.raises(ValueError, match="disabled"):
        resolve_protection_threshold_overrides(parser.parse_args(["--siglip-threshold", "0.99"]), None, ranks)
    with pytest.raises(ValueError, match="strictly between"):
        resolve_protection_threshold_overrides(parser.parse_args(["--gemma-threshold", "1"]), None, ranks)


def test_goal_plan_normalizes_both_gripper_commands_when_first_task_has_only_one(tmp_path, monkeypatch):
    names = [f"do task {i}" for i in range(10)]
    monkeypatch.setattr(prepare_libero10, "suite_task_names", lambda _root, _suite: names)
    dataset = tmp_path / "dataset"
    (dataset / "data").mkdir(parents=True)
    (dataset / "meta").mkdir()
    (dataset / "meta/tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": i, "task": name}) for i, name in enumerate(names))
    )
    actions = [[0.0] * 6 + [-1.0], [0.5] * 6 + [-1.0]] + [[1.0] * 7] * 18
    table = pa.table(
        {"index": range(20), "task_index": np.repeat(range(10), 2), "state": [[0.0] * 8] * 20, "actions": actions}
    )
    pq.write_table(table, dataset / "data/episodes.parquet")

    output = tmp_path / "plan"
    prepare_libero10.prepare(dataset, output, "physical-intelligence/libero", list(range(10)), suite="libero_goal")
    plan, _ = load_plan(output / "plan.json")
    assert plan["suite"] == "libero_goal"
    stats = normalize.load(output)
    np.testing.assert_allclose(stats["actions"].q99[:6], 0.495)
    normalized = Normalize(stats, use_quantiles=True)({"actions": np.asarray([actions[0], actions[-1]])})
    np.testing.assert_allclose(normalized["actions"][:, -1], [-1.0, 1.0], atol=1e-6)
