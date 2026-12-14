"""Progressive Q/V and action projection adapters for the frozen Pi0.5 policy."""

from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp

VISION_DEPTH = 14
VISION_RANK = 8
PROJECTION_RANK = 16
COEFFICIENT_DROPOUT = 0.15
GROUPS = ("vision", "language", "action", "projection")


class Factors(NamedTuple):
    # Leading layer axis is consumed by the SigLIP/Gemma scans.
    a: jax.Array
    b: jax.Array
    coefficients: jax.Array
    scale: jax.Array

    def apply(self, x):
        # DMPEL mixes A and B separately, including cross-expert terms.
        a = jnp.einsum("be,edr->bdr", self.coefficients, self.a)
        b = jnp.einsum("be,erh->brh", self.coefficients, self.b)
        hidden = jnp.einsum("btd,bdr->btr", x, a.astype(x.dtype))
        delta = jnp.einsum("btr,brh->bth", hidden, b.astype(x.dtype))
        return delta * self.scale.astype(x.dtype)


def add_qv(x, q, v, factors):
    """Apply rank r across the full projection, preserving the key path."""
    q_delta, v_delta = factors
    return q + q_delta.apply(x).reshape(q.shape), v + v_delta.apply(x).reshape(v.shape)


class ExpertBank(nnx.Module):
    def __init__(self, layers, inputs, outputs, rank, experts, *, rngs, alpha=None):
        self.experts = experts
        self.scale = (alpha or rank) / rank
        for i in range(experts):
            # Match kaiming_uniform_ on the original [1, input, rank] tensor.
            limit = (inputs * rank) ** -0.5
            a = jax.random.uniform(rngs.params(), (layers, inputs, rank), minval=-limit, maxval=limit)
            setattr(self, f"lora_a_expert_{i}", nnx.Param(a))
            setattr(self, f"lora_b_expert_{i}", nnx.Param(jnp.zeros((layers, rank, outputs))))

    def __call__(self, coefficients):
        def stack(which):
            return jnp.stack([getattr(self, f"lora_{which}_expert_{i}").value for i in range(self.experts)], axis=1)

        return Factors(stack("a"), stack("b"), coefficients, jnp.full((len(coefficients),), self.scale))


def _weights(coefficients, layers, rng):
    weights = jnp.broadcast_to(coefficients, (layers, *coefficients.shape))
    if rng is None:
        return weights
    keep = 1 - COEFFICIENT_DROPOUT
    mask = jax.random.bernoulli(rng, keep, weights.shape)
    return jnp.where(mask, weights / keep, 0)


class QVBank(nnx.Module):
    def __init__(self, layers, width, q_width, v_width, rank, experts, *, rngs, alpha=None):
        self.layers = layers
        self.query = ExpertBank(layers, width, q_width, rank, experts, rngs=rngs, alpha=alpha)
        self.value = ExpertBank(layers, width, v_width, rank, experts, rngs=rngs, alpha=alpha)

    def __call__(self, coefficients, rng):
        weights = _weights(coefficients, self.layers, rng)
        return self.query(weights), self.value(weights)


class Adapters(NamedTuple):
    vision: tuple
    gemma: tuple
    action_in: Factors
    action_out: Factors


class PolicyExperts(nnx.Module):
    def __init__(self, vision_width, language, action, action_dim, experts, *, rngs):
        self.vision = QVBank(
            VISION_DEPTH, vision_width, vision_width, vision_width, VISION_RANK, experts, rngs=rngs, alpha=16
        )

        def gemma_bank(config):
            return QVBank(
                config.depth,
                config.width,
                config.num_heads * config.head_dim,
                config.num_kv_heads * config.head_dim,
                config.lora_configs["attn"].rank,
                experts,
                rngs=rngs,
            )

        self.language = gemma_bank(language)
        self.action = gemma_bank(action)
        self.action_in = ExpertBank(1, action_dim, action.width, PROJECTION_RANK, experts, rngs=rngs)
        self.action_out = ExpertBank(1, action.width, action_dim, PROJECTION_RANK, experts, rngs=rngs)

    def __call__(self, coefficients, rng=None):
        # Each group has an independent top-k. Dropout is per layer and per example.
        keys = (None,) * 5 if rng is None else jax.random.split(rng, 5)
        vision, language, action, projection = jnp.unstack(coefficients, axis=1)

        def single_layer(bank, key):
            return jax.tree.map(lambda x: x[0], bank(_weights(projection, 1, key)))

        return Adapters(
            self.vision(vision, keys[0]),
            (self.language(language, keys[1]), self.action(action, keys[2])),
            single_layer(self.action_in, keys[3]),
            single_layer(self.action_out, keys[4]),
        )
