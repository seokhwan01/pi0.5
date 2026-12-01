"""Experience replay pools and balanced LIBERO training batches."""

import numpy as np

REPLAY_SAMPLES_PER_TASK = 100


def select_replay_indices(plan_path, tasks, seed, samples_per_task=REPLAY_SAMPLES_PER_TASK):
    if samples_per_task <= 0:
        raise ValueError("Replay samples per task must be positive")
    return np.stack(_select_by_task(plan_path, tasks, seed, lambda _: samples_per_task))


def select_replay_indices_by_percent(plan_path, tasks, seed, percent):
    if not 0 < percent <= 100:
        raise ValueError("Replay percent must be between 1 and 100")
    return _select_by_task(plan_path, tasks, seed, lambda size: size * percent // 100)


def _select_by_task(plan_path, tasks, seed, sample_count):
    indices_by_task = []
    for task in tasks:
        indices = np.unique(np.load(plan_path.parent / task["indices"], allow_pickle=False))
        count = sample_count(len(indices))
        if not 0 < count <= len(indices):
            raise ValueError(
                f"Task {task['suite_task_id']} cannot supply {count} replay samples from {len(indices)} frames"
            )
        rng = np.random.default_rng(np.random.SeedSequence([seed, task["suite_task_id"]]))
        indices_by_task.append(rng.choice(indices, size=count, replace=False).astype(np.int64, copy=False))
    return indices_by_task


def load_replay_prefix(path, counts, stage):
    """Read the pools for tasks before this stage from the fixed or proportional layout."""
    indices = np.load(path, allow_pickle=False)
    fixed_shape = (len(counts), counts[0]) if len(set(counts)) == 1 else None
    if indices.shape not in ((sum(counts),), fixed_shape):
        raise ValueError("Saved replay indices do not match the configured samples per task")
    return indices.reshape(-1)[: sum(counts[:stage])]


class ReplayBatchSampler:
    """Take an equal number from the current prefix and replay suffix of a dataset subset."""

    def __init__(self, current_size, replay_size, batch_size, seed, start_batch=0):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Replay needs an even total batch size of at least 2")
        self.samples_per_pool = batch_size // 2
        if min(current_size, replay_size) < self.samples_per_pool or start_batch < 0:
            raise ValueError("Each replay pool must contain at least half a batch and start_batch must be nonnegative")
        self.current_size = current_size
        self.replay_size = replay_size
        self.seed = seed
        self.start_batch = start_batch

    def _pool(self, size, offset, pool_id):
        stride = self.samples_per_pool
        batches_per_epoch = size // stride
        epoch, first_batch = divmod(self.start_batch, batches_per_epoch)
        while True:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, pool_id, epoch]))
            indices = rng.permutation(size) + offset
            for batch in range(first_batch, batches_per_epoch):
                start = batch * stride
                yield indices[start : start + stride].tolist()
            first_batch = 0
            epoch += 1

    def __iter__(self):
        current = self._pool(self.current_size, 0, 0)
        replay = self._pool(self.replay_size, self.current_size, 1)
        for current_batch, replay_batch in zip(current, replay, strict=True):
            yield current_batch + replay_batch
