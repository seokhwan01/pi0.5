from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from openpi import transforms
from openpi.models import model
from openpi.models import pi0_config
from openpi.policies import policy as policy_module
from openpi.policies import policy_config
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import data_loader
from openpi.training.libero_er import ReplayBatchSampler
from openpi.training.libero_er import load_replay_prefix
from openpi.training.libero_er import select_replay_indices
from openpi.training.libero_er import select_replay_indices_by_percent


@pytest.mark.parametrize("samples_per_task", [100, 500, 1000])
def test_fixed_replay_indices_use_each_tasks_actual_frames(tmp_path, samples_per_task):
    tasks = [{"suite_task_id": 4, "indices": "task_04.npy"}, {"suite_task_id": 1, "indices": "task_01.npy"}]
    frame_count = 1200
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
    path = tmp_path / "replay_indices.npy"
    np.save(path, indices)
    np.testing.assert_array_equal(load_replay_prefix(path, [samples_per_task] * 2, stage=1), indices[0])


def test_actual_replay_percent_and_stage_prefix(tmp_path):
    sizes = [9571, 12702, 10866]
    tasks = [{"suite_task_id": task, "indices": f"task_{task}.npy"} for task in range(len(sizes))]
    for task, size in zip(tasks, sizes, strict=True):
        frames = np.arange(size, dtype=np.int64) + task["suite_task_id"] * 20000
        np.save(tmp_path / task["indices"], np.concatenate([frames, frames[:10]]))

    pools = select_replay_indices_by_percent(tmp_path / "plan.json", tasks, seed=42, percent=10)
    counts = [len(pool) for pool in pools]
    assert counts == [957, 1270, 1086]
    assert [np.unique(pool).size for pool in pools] == counts
    path = tmp_path / "replay_indices.npy"
    np.save(path, np.concatenate(pools))
    assert load_replay_prefix(path, counts, stage=0).size == 0
    np.testing.assert_array_equal(load_replay_prefix(path, counts, stage=2), np.concatenate(pools[:2]))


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


@pytest.mark.parametrize("norm_mode", ["none", "zscore", "quantile"])
def test_replay_loader_mixes_global_frames_from_one_dataset(monkeypatch, tmp_path, norm_mode):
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
    task_norm_stats = {}
    per_task_norm = norm_mode != "none"
    if per_task_norm:
        for task_index, suite_task_id in enumerate((5, 8)):
            stats = transforms.NormStats(mean=np.array([task_index + 1.0]), std=np.array([task_index + 2.0]))
            if norm_mode == "quantile":
                stats.q01 = np.array([2.0 * task_index - 2.0])
                stats.q99 = stats.q01 + 4.0
            task_norm_stats[task_index] = config.TaskNormStats(suite_task_id, {"state": stats, "actions": stats})

    def repack(sample):
        return {key: value for key, value in sample.items() if key != "task_index"}

    loader = data_loader.create_torch_data_loader(
        config.DataConfig(
            repo_id="local/fixture",
            sample_indices_path=str(current_path),
            prompt_from_task=True,
            repack_transforms=transforms.Group(inputs=[repack]),
            model_transforms=transforms.Group(inputs=[tokenize]),
            task_norm_stats=task_norm_stats,
            use_quantile_norm=per_task_norm,
        ),
        pi0_config.Pi0Config(),
        action_horizon=10,
        batch_size=2,
        skip_norm_stats=not per_task_norm,
        num_batches=4,
        replay_indices=np.array([1, 3, 5, 7]),
        start_batch=2,
    )
    current_frames, replay_frames = [], []
    for obs, actions in loader:
        np.testing.assert_array_equal(obs.state, actions[:, 0])
        np.testing.assert_array_equal(obs.tokenized_prompt, [[10], [20]])
        current, replay = np.asarray(obs.state).ravel().tolist()
        if norm_mode == "quantile":
            current, replay = round(2 * current), round(2 * replay + 2)
        elif norm_mode == "zscore":
            current, replay = round(2 * current + 1), round(3 * replay + 2)
        current_frames.append(current)
        replay_frames.append(replay)
    assert len(current_frames) == len(replay_frames) == 4
    assert set(current_frames) <= {0, 4, 8, 10}
    assert set(replay_frames) <= {1, 3, 5, 7}
    assert len(opens) == 1
    assert opens[0][1]["delta_timestamps"]["actions"] == [step / 10 for step in range(10)]


@pytest.mark.parametrize("norm_option", ["norm_task_id", "stage_norm_task_id"])
@pytest.mark.parametrize("use_quantiles", [False, True])
def test_er_checkpoint_restores_requested_normalization(monkeypatch, tmp_path, norm_option, use_quantiles):
    task_stats = {}
    for dataset_id, suite_id in ((31, 5), (35, 8)):
        stats = transforms.NormStats(mean=np.array([suite_id + 1.0]), std=np.array([float(suite_id)]))
        if use_quantiles:
            stats.q01 = np.array([2.0 * suite_id])
            stats.q99 = stats.q01 + 4.0
        task_stats[dataset_id] = config.TaskNormStats(suite_id, {"actions": stats})
    data = config.DataConfig(asset_id="fixture/libero", task_norm_stats=task_stats, use_quantile_norm=True)
    manager = SimpleNamespace(save=lambda step, items: items["assets"](tmp_path / "assets"))
    monkeypatch.setattr(checkpoints, "_split_params", lambda state: (None, None))
    checkpoints.save_state(manager, None, SimpleNamespace(data_config=lambda: data), step=9999)

    model_config = SimpleNamespace(load=lambda params: None)
    train_config = SimpleNamespace(
        model=model_config, data=SimpleNamespace(create=lambda *_: data), assets_dirs=tmp_path, policy_metadata=None
    )
    monkeypatch.setattr(model, "restore_params", lambda *_a, **_kw: {})
    monkeypatch.setattr(policy_module, "Policy", lambda _model, **kwargs: kwargs)
    with pytest.raises(ValueError, match="--policy.norm-task-id"):
        policy_config.create_trained_policy(train_config, tmp_path)
    with pytest.raises(ValueError, match="Choose either"):
        policy_config.create_trained_policy(train_config, tmp_path, norm_task_id=5, stage_norm_task_id=8)
    with pytest.raises(FileNotFoundError, match="task_01"):
        policy_config.create_trained_policy(train_config, tmp_path, **{norm_option: 1})
    for suite_id in (5, 8):
        policy = policy_config.create_trained_policy(train_config, tmp_path, **{norm_option: suite_id})
        assert policy["metadata"] == {norm_option: suite_id}
        raw = np.array([2 * suite_id + 3.0 if use_quantiles else 3 * suite_id + 1.0])
        normalized = transforms.compose(policy["transforms"])({"actions": raw})["actions"]
        np.testing.assert_allclose(normalized, [0.5 if use_quantiles else 2.0], atol=1e-6)
        action = transforms.compose(policy["output_transforms"])({"actions": normalized})["actions"]
        np.testing.assert_allclose(action, raw, atol=1e-6)
