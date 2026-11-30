"""Fixed-size experience replay pools and balanced LIBERO training batches."""

import numpy as np

REPLAY_SAMPLES_PER_TASK = 100


def select_replay_indices(plan_path, tasks, seed, samples_per_task=REPLAY_SAMPLES_PER_TASK):
    if samples_per_task <= 0:
        raise ValueError("Replay samples per task must be positive")
    indices_by_task = []
    for task in tasks:
        indices = np.unique(np.load(plan_path.parent / task["indices"], allow_pickle=False))
        if len(indices) < samples_per_task:
            raise ValueError(f"Task {task['suite_task_id']} has fewer than {samples_per_task} distinct samples")
        rng = np.random.default_rng(np.random.SeedSequence([seed, task["suite_task_id"]]))
        indices_by_task.append(rng.choice(indices, size=samples_per_task, replace=False))
    return np.stack(indices_by_task).astype(np.int64)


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
