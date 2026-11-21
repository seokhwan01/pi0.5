import numpy as np
import pytest

from openpi.training.libero_inflora import StepBatchSampler
from openpi.training.libero_inflora import canonical_instruction
from openpi.training.libero_inflora import resolve_task_ids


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
