from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from openpi import transforms
from openpi.models import pi0_config
from openpi.training import config
from openpi.training import data_loader
from openpi.training.libero_er import ReplayBatchSampler
from openpi.training.libero_er import select_replay_indices


@pytest.mark.parametrize("samples_per_task", [100, 500])
def test_fixed_replay_indices_use_each_tasks_actual_frames(tmp_path, samples_per_task):
    tasks = [{"suite_task_id": 4, "indices": "task_04.npy"}, {"suite_task_id": 1, "indices": "task_01.npy"}]
    frame_count = 600
    for offset, task in enumerate(tasks):
        np.save(tmp_path / task["indices"], np.arange(frame_count) * 2 + offset)
    plan_path = tmp_path / "plan.json"

    indices = select_replay_indices(plan_path, tasks, seed=42, samples_per_task=samples_per_task)
    np.testing.assert_array_equal(
        indices, select_replay_indices(plan_path, tasks, seed=42, samples_per_task=samples_per_task)
    )
    assert indices.shape == (2, samples_per_task)
    for offset, row in enumerate(indices):
        assert len(set(row)) == samples_per_task
        assert set(row) <= set(range(offset, 2 * frame_count, 2))


def test_replay_batches_cycle_each_pool_independently_and_resume():
    sampler = ReplayBatchSampler(current_size=7, replay_size=10, batch_size=6, seed=3)
    batches = list(islice(sampler, 14))
    for batch in batches:
        assert len(set(batch)) == 6
        assert all(0 <= index < 7 for index in batch[:3])
        assert all(7 <= index < 17 for index in batch[3:])
    assert len(set(batches[0][:3] + batches[1][:3])) == 6
    assert len(set(batches[0][3:] + batches[1][3:] + batches[2][3:])) == 9
    resumed = ReplayBatchSampler(current_size=7, replay_size=10, batch_size=6, seed=3, start_batch=7)
    assert list(islice(resumed, 7)) == batches[7:]


def test_replay_loader_mixes_global_frames_from_one_dataset(monkeypatch, tmp_path):
    class ToyDataset:
        def __len__(self):
            return 12

        def __getitem__(self, index):
            value = np.float32(index)
            return {
                "state": np.array([value]),
                "image": {"base": np.zeros((2, 2, 3), dtype=np.float32)},
                "image_mask": {"base": True},
                "actions": np.array([[value]]),
                "task_index": index % 2,
            }

    opens = []

    def make_dataset(repo_id, **kwargs):
        opens.append((repo_id, kwargs))
        return ToyDataset()

    def tokenize(sample):
        task = {"current": 10, "replay": 20}
        sample["tokenized_prompt"] = np.array([task[sample.pop("prompt")]], dtype=np.int32)
        sample["tokenized_prompt_mask"] = np.array([True])
        return sample

    monkeypatch.setattr(
        data_loader.lerobot_dataset,
        "LeRobotDatasetMetadata",
        lambda *_a, **_k: SimpleNamespace(fps=10, tasks={0: "current", 1: "replay"}),
    )
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDataset", make_dataset)
    current_path = tmp_path / "current.npy"
    np.save(current_path, [0, 4, 8, 10])
    loader = data_loader.create_torch_data_loader(
        config.DataConfig(
            repo_id="local/fixture",
            sample_indices_path=str(current_path),
            prompt_from_task=True,
            model_transforms=transforms.Group(inputs=[tokenize]),
        ),
        pi0_config.Pi0Config(),
        action_horizon=10,
        batch_size=2,
        skip_norm_stats=True,
        num_batches=4,
        replay_indices=np.array([1, 3, 5, 7]),
        start_batch=2,
    )
    current_frames, replay_frames = [], []
    for obs, actions in loader:
        np.testing.assert_array_equal(obs.state, actions[:, 0])
        np.testing.assert_array_equal(obs.tokenized_prompt, [[10], [20]])
        current, replay = np.asarray(obs.state).ravel().tolist()
        current_frames.append(current)
        replay_frames.append(replay)
    assert len(current_frames) == len(replay_frames) == 4
    assert set(current_frames) <= {0, 4, 8, 10}
    assert set(replay_frames) <= {1, 3, 5, 7}
    assert len(opens) == 1
    assert opens[0][1]["delta_timestamps"]["actions"] == [step / 10 for step in range(10)]
