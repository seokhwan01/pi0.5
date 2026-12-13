import dataclasses
import logging
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

REPLAY_FILE = "dmpel_coefficients.npz"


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


def finish_stage(state, observation, *, prior: list[Path], destination: Path, replay_steps: int):
    """Record current prompt routing, then consolidate the router on all seen tasks."""
    model = nnx.merge(state.model_def, state.params)
    router = model.dmpel_lora_router
    # PromptFromTask supplies one prompt per LIBERO stage. Deduplicate identical features in its batch.
    query = np.unique(np.asarray(jax.device_get(model.dmpel_query(observation))), axis=0)
    router_sharding = router.output.bias.value.sharding
    coefficients = np.asarray(jax.device_get(router(jax.device_put(query, router_sharding))))
    all_queries, all_coefficients = [query], [coefficients]
    for expert_count, path in enumerate(prior, 1):
        with np.load(path, allow_pickle=False) as record:
            old_query, old_coefficients = record["query"], record["coefficients"]
        if (
            old_query.ndim != 2
            or old_query.shape[1:] != query.shape[1:]
            or (old_coefficients.shape != (len(old_query), 2, expert_count))
        ):
            raise ValueError(f"Invalid DMPEL replay data in {path}")
        all_queries.append(old_query)
        all_coefficients.append(np.pad(old_coefficients, ((0, 0), (0, 0), (0, router.experts - expert_count))))

    if prior and replay_steps:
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
