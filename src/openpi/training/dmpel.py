import dataclasses
import logging
from pathlib import Path

from flax import traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

REPLAY_FILE = "dmpel_coefficients.npz"
PRE_REPLAY_ROUTER_FILE = "dmpel_router_pre_replay.npz"


def _orthogonal_factor(initial, previous, *, packed_projections):
    # Keep the scanned transformer layer axis and, for packed weights, the projection axis.
    groups = initial.shape[: 2 if packed_projections else 1]
    candidate = initial.astype(jnp.float32).reshape((*groups, -1))
    basis_input = jnp.stack([factor.astype(jnp.float32).reshape(candidate.shape) for factor in previous], axis=-1)
    basis, _ = jnp.linalg.qr(basis_input, mode="reduced")

    def remove_projection(vector):
        coordinates = jnp.einsum("...di,...d->...i", basis, vector)
        return vector - jnp.einsum("...di,...i->...d", basis, coordinates)

    residual = remove_projection(remove_projection(candidate))
    norm = jnp.linalg.norm(residual, axis=-1, keepdims=True)
    tolerance = 1e-6 * jnp.linalg.norm(candidate, axis=-1, keepdims=True)
    # A coordinate with the smallest projection onto the old basis gives a stable fallback.
    coordinate = jnp.argmin(jnp.sum(jnp.square(basis), axis=-1), axis=-1)
    fallback = remove_projection(jax.nn.one_hot(coordinate, candidate.shape[-1]))
    residual = jnp.where(norm > tolerance, residual, fallback)
    unit = residual / jnp.linalg.norm(residual, axis=-1, keepdims=True)
    return unit.reshape(initial.shape).astype(initial.dtype)


def initialize_expert(params, expert_index):
    """Initialize the new A factors against the experts restored from the prior task."""
    previous_state = params.flat_state()
    suffix = f"_a_expert_{expert_index}"

    def initialize(path, parameter):
        name = path[-1]
        if not (isinstance(name, str) and "lora" in name and name.endswith(suffix)):
            return parameter
        prefix = name.removesuffix(str(expert_index))
        previous = [previous_state[(*path[:-1], f"{prefix}{i}")].value for i in range(expert_index)]
        packed = name.startswith("gating_einsum_") or path[-2].startswith(("kv_einsum", "qkv_einsum"))
        return parameter.replace(value=_orthogonal_factor(parameter.value, previous, packed_projections=packed))

    return params.map(initialize)


def _fit_router(router, queries, coefficients, steps):
    graph, params = nnx.split(router)
    optimizer = optax.adamw(1e-3)
    optimizer_state = optimizer.init(params)

    def loss_fn(params):
        prediction = nnx.merge(graph, params)(queries)
        return jnp.mean(jnp.square(prediction - coefficients))

    @jax.jit
    def step(params, optimizer_state):
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, optimizer_state = optimizer.update(grads, optimizer_state, params)
        return optax.apply_updates(params, updates), optimizer_state, loss

    best = params
    best_loss = float("inf")
    for _ in range(steps):
        next_params, optimizer_state, loss = step(params, optimizer_state)
        if float(loss) < best_loss:
            best, best_loss = params, float(loss)
        params = next_params
    final_loss = float(loss_fn(params))
    if final_loss < best_loss:
        best, best_loss = params, final_loss
    nnx.update(router, best)
    return best_loss


def _record_epoch(state, data_loader):
    """Re-encode the unaugmented stage dataset after policy training, before replay."""

    @jax.jit
    def encode(params, observation):
        model = nnx.merge(state.model_def, params)
        query = model.dmpel_query(observation)
        return query, model.dmpel_lora_router(query)

    queries, coefficients = [], []
    for observation, valid in data_loader.observation_epoch():
        query, weights = jax.device_get(encode(state.params, observation))
        queries.append(query[:valid])
        coefficients.append(weights[:valid])
    if not queries:
        raise ValueError("Cannot record DMPEL coefficients from an empty dataset")
    return np.concatenate(queries), np.concatenate(coefficients)


def fit_router_epochs(router, queries, targets, *, epochs, batch_size, seed, learning_rate=1e-3):
    """Shuffle all context/target pairs each epoch. Restore the lowest-loss epoch."""
    graph, params = nnx.split(router)
    optimizer = optax.chain(optax.clip_by_global_norm(100.0), optax.adamw(learning_rate, weight_decay=0.01))
    opt_state = optimizer.init(params)
    rng = np.random.default_rng(seed)
    sharding = router.output.bias.value.sharding

    def loss_fn(params, x, y, valid):
        error = jnp.square(nnx.merge(graph, params)(x) - y).mean(axis=(1, 2))
        return jnp.sum(jnp.where(valid, error, 0.0)) / jnp.sum(valid)

    @jax.jit
    def step(params, opt_state, x, y, valid):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y, valid)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    best, best_loss = params, float("inf")
    for epoch in range(epochs):
        order = rng.permutation(len(queries))
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            valid = len(idx)
            if valid < batch_size:
                idx = np.pad(idx, (0, batch_size - valid), mode="edge")
            batch = (queries[idx], targets[idx], np.arange(batch_size) < valid)
            params, opt_state, loss = step(params, opt_state, *jax.device_put(batch, sharding))
            epoch_loss += loss * valid
        average = float(epoch_loss) / len(order)
        if not np.isfinite(average):
            raise FloatingPointError("Non-finite multimodal DMPEL coefficient replay loss")
        if average < best_loss:
            best, best_loss = params, average
        logging.info("DMPEL replay epoch %d/%d, %d contexts, MSE %.7f", epoch + 1, epochs, len(order), average)
    nnx.update(router, best)


def load_replay_record(path, *, query_width, groups, experts):
    with np.load(path, allow_pickle=False) as record:
        query, coefficients = record["query"], record["coefficients"]
    if (
        query.ndim != 2
        or not len(query)
        or query.shape[1] != query_width
        or coefficients.shape != (len(query), groups, experts)
    ):
        raise ValueError(f"Invalid DMPEL replay data in {path}")
    return query, coefficients


def load_pre_replay_router(path, reference):
    expected = traverse_util.flatten_dict(reference, sep="/")
    with np.load(path, allow_pickle=False) as record:
        if set(record.files) != set(expected):
            raise ValueError(f"Pre-replay router keys differ from the checkpoint: {path}")
        weights = dict(record)
    for name, value in weights.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f"Invalid pre-replay router parameter {name} in {path}")
    return traverse_util.unflatten_dict(weights, sep="/")


def finish_stage(
    state,
    observation,
    data_loader=None,
    *,
    prior: list[Path],
    destination: Path,
    replay_steps: int,
    replay_epochs: int | None = None,
    replay_learning_rate: float = 1e-3,
    seed: int = 0,
):
    """Save the stage's original coefficients and consolidate only the router."""
    model = nnx.merge(state.model_def, state.params)
    router = model.dmpel_lora_router
    if len(prior) + 1 != router.experts:
        raise ValueError("Expected one replay file for every prior DMPEL expert")
    router_sharding = router.output.bias.value.sharding
    if model.dmpel_multimodal:
        if data_loader is None or replay_epochs is None:
            raise ValueError("Multimodal DMPEL requires full-dataset replay and an epoch count")
        query, coefficients = _record_epoch(state, data_loader)
        logging.info("Recorded %d DMPEL observation contexts", len(query))
    else:
        # The legacy router only depends on the prompt, shared by all samples of this task.
        query = np.unique(np.asarray(jax.device_get(model.dmpel_query(observation))), axis=0)
        coefficients = np.asarray(jax.device_get(router(jax.device_put(query, router_sharding))))
    all_queries, all_coefficients = [query], [coefficients]
    for expert_count, path in enumerate(prior, 1):
        old_query, old_coefficients = load_replay_record(
            path, query_width=query.shape[1], groups=router.groups, experts=expert_count
        )
        all_queries.append(old_query)
        all_coefficients.append(np.pad(old_coefficients, ((0, 0), (0, 0), (0, router.experts - expert_count))))

    if prior and model.dmpel_multimodal and replay_epochs:
        snapshot = destination.with_name(PRE_REPLAY_ROUTER_FILE)
        weights = jax.device_get(nnx.state(router).to_pure_dict())
        temporary = snapshot.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, **traverse_util.flatten_dict(weights, sep="/"))
        temporary.replace(snapshot)
        logging.info("Saved pre-replay router to %s; replay learning rate %g", snapshot, replay_learning_rate)
        fit_router_epochs(
            router,
            np.concatenate(all_queries),
            np.concatenate(all_coefficients),
            epochs=replay_epochs,
            batch_size=observation.state.shape[0],
            seed=seed,
            learning_rate=replay_learning_rate,
        )
    elif prior and not model.dmpel_multimodal and replay_steps:
        loss = _fit_router(
            router,
            jax.device_put(np.concatenate(all_queries), router_sharding),
            jax.device_put(np.concatenate(all_coefficients), router_sharding),
            replay_steps,
        )
        logging.info("DMPEL coefficient replay MSE %.6f across %d tasks", loss, len(prior) + 1)

    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, query=query, coefficients=coefficients)
    temporary.replace(destination)
    return dataclasses.replace(state, params=nnx.state(model))
