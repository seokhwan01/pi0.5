import math
import re

import flax.linen as nn
import flax.struct as struct
import jax.numpy as jnp


@struct.dataclass
class LoRAConfig:
    """Configuration for LoRA."""

    # LoRA rank.
    rank: int
    # LoRA scaling factor.
    alpha: float = 1.0
    # Initialization function for LoRA parameters.
    init_fn: nn.initializers.Initializer = nn.initializers.normal(stddev=0.01)
    # Enable rank-stabilized LoRA: https://arxiv.org/pdf/2312.03732
    rslora: bool = False
    # Axes in the weight to apply LoRA to. Should typically be the last two axes.
    axes: tuple[int, int] = (-2, -1)
    # Axis label which is used by LoRA in einsum equations. Must not be present in the original equation.
    label: str = "L"
    experts: int = 0

    @property
    def scaling_value(self) -> float:
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


def _expert_factors(module, config, name, shape_a, shape_b):
    factors_a = tuple(module.param(f"{name}_a_expert_{i}", config.init_fn, shape_a) for i in range(config.experts))
    factors_b = tuple(
        module.param(f"{name}_b_expert_{i}", nn.initializers.zeros, shape_b) for i in range(config.experts)
    )
    return factors_a, factors_b


def _mix_factors(factors, coefficients):
    return tuple(jnp.tensordot(coefficients, jnp.stack(factor), axes=1) for factor in factors)


class Einsum(nn.Module):
    """Einsum with LoRA support. Can be used as a drop-in replacement for the Gemma Einsum."""

    # Shape of the weight.
    shape: tuple[int, ...]
    # Initialization function for the weight.
    init_fn: nn.initializers.Initializer = nn.initializers.zeros
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        self.w = self.param("w", self.init_fn, self.shape)

        if config := self.lora_config:
            # Setup LoRA parameters.
            shape_a, shape_b = list(self.shape), list(self.shape)
            shape_a[config.axes[1]] = config.rank
            shape_b[config.axes[0]] = config.rank
            if config.experts:
                self.expert_factors = _expert_factors(self, config, "lora", shape_a, shape_b)
            else:
                self.w_a = self.param("lora_a", config.init_fn, shape_a)
                self.w_b = self.param("lora_b", config.init_fn, shape_b)

    @nn.compact
    def __call__(self, eqn: str, x, coefficients=None):
        dtype = x.dtype  # original dtype, could be half-precision
        result = jnp.einsum(eqn, x, self.w.astype(dtype))

        if config := self.lora_config:
            eqn_a, eqn_b = self._make_lora_eqns(eqn)
            if config.experts:
                a, b = _mix_factors(self.expert_factors, coefficients)
                eqn_a = eqn_a.replace(",", ",B")
                eqn_b = eqn_b.replace(",", ",B")
            else:
                a, b = self.w_a, self.w_b
            lora = jnp.einsum(eqn_a, x, a.astype(dtype))
            lora = jnp.einsum(eqn_b, lora, b.astype(dtype))
            result = result + lora * config.scaling_value

        return result

    def _make_lora_eqns(self, eqn: str) -> tuple[str, str]:
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        if not (m := re.match("(.*),(.*)->(.*)", eqn)):
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        assert self.lora_config is not None
        a_label, b_label = (rhs[x] for x in self.lora_config.axes)
        label = self.lora_config.label

        a_rhs = rhs.replace(b_label, label)
        a_out = out.replace(b_label, label)
        eqn_a = f"{lhs},{a_rhs}->{a_out}"

        b_rhs = rhs.replace(a_label, label)
        eqn_b = f"{a_out},{b_rhs}->{out}"

        return eqn_a, eqn_b


class FeedForward(nn.Module):
    """Feed forward module."""

    features: int
    hidden_dim: int
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        self.w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        )
        self.w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        )
        self.w_gating_lora = None
        self.w_linear_lora = None
        if self.lora_config and self.lora_config.experts:
            rank = self.lora_config.rank
            self.gating_experts = _expert_factors(
                self,
                self.lora_config,
                "gating_einsum_lora",
                (2, self.features, rank),
                (2, rank, self.hidden_dim),
            )
            self.linear_experts = _expert_factors(
                self,
                self.lora_config,
                "linear_lora",
                (self.hidden_dim, rank),
                (rank, self.features),
            )
        elif self.lora_config:
            # Setup LoRA parameters.
            # TODO: follow up with a simplified init_fn api.
            self.w_gating_lora = (
                self.param("gating_einsum_lora_a", self.lora_config.init_fn, (2, self.features, self.lora_config.rank)),
                self.param(
                    "gating_einsum_lora_b", self.lora_config.init_fn, (2, self.lora_config.rank, self.hidden_dim)
                ),
            )
            self.w_linear_lora = (
                self.param("linear_lora_a", self.lora_config.init_fn, (self.hidden_dim, self.lora_config.rank)),
                self.param("linear_lora_b", self.lora_config.init_fn, (self.lora_config.rank, self.features)),
            )

    @nn.compact
    def __call__(self, x, coefficients=None):
        dtype = x.dtype
        if self.lora_config and self.lora_config.experts:
            a, b = _mix_factors(self.gating_experts, coefficients)
            gate = (a[:, 0], b[:, 0])
            up = (a[:, 1], b[:, 1])
            down = _mix_factors(self.linear_experts, coefficients)
        else:
            gate = None if self.w_gating_lora is None else (self.w_gating_lora[0][0], self.w_gating_lora[1][0])
            up = None if self.w_gating_lora is None else (self.w_gating_lora[0][1], self.w_gating_lora[1][1])
            down = self.w_linear_lora

        ff_gate = self._dot(x, self.w_gating[0], gate)
        ff1 = self._dot(x, self.w_gating[1], up)
        outputs = self._dot(nn.gelu(ff_gate) * ff1, self.w_linear, down)
        assert outputs.dtype == dtype
        return outputs

    def _dot(self, x, w, factors):
        base = jnp.dot(x, w.astype(x.dtype))
        if factors is None:
            return base
        a, b = (factor.astype(x.dtype) for factor in factors)
        if self.lora_config.experts:
            hidden = jnp.einsum("btd,bdr->btr", x, a)
            return base + jnp.einsum("btr,brh->bth", hidden, b)
        return base + jnp.dot(jnp.dot(x, a), b)
