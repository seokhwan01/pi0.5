import dataclasses

import flax.linen as linen
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.gemma as gemma
import openpi.models.lora as lora
import openpi.models.pi0_config as pi0_config
import openpi.models.siglip as siglip
import openpi.training.dmpel as dmpel


class TinyVision(linen.Module):
    num_classes: int
    variant: str
    pool_type: str
    scan: bool
    dtype_mm: str

    @linen.compact
    def __call__(self, images, *, train=False):
        image = images.mean(axis=(1, 2))
        return linen.Dense(self.num_classes)(image)[:, None, :], {}


def test_pi05_dmpel_stage_and_inference(monkeypatch, tmp_path):
    def tiny_gemma(variant):
        config = lora.LoRAConfig(rank=2, alpha=2)
        return gemma.Config(
            width=8,
            depth=1,
            mlp_dim=16,
            num_heads=2,
            num_kv_heads=1,
            head_dim=4,
            lora_configs={"attn": config, "ffn": config},
        )

    monkeypatch.setattr(gemma, "get_config", tiny_gemma)
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 16)
    monkeypatch.setattr(siglip, "Module", TinyVision)
    config = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        dmpel_experts=1,
        action_dim=4,
        action_horizon=2,
        max_token_len=4,
        dtype="float32",
    )
    key = jax.random.key(0)
    observation = config.fake_obs()
    observation = dataclasses.replace(
        observation,
        tokenized_prompt=jnp.array([[1, 2, 0, 0]]),
        tokenized_prompt_mask=jnp.array([[True, True, False, False]]),
    )

    model = config.create(key)
    graph, params = nnx.split(model)
    # A checkpoint's policy state and graph are all that the replay pass requires.
    state = ReplayState(graph, params)
    first = tmp_path / "first.npz"
    dmpel.finish_stage(state, observation, prior=[], destination=first, replay_steps=2)

    config = dataclasses.replace(config, dmpel_experts=2)
    model = config.create(key)
    # A pretrained action expert has learned nonzero residual gates.
    params = nnx.state(model)
    layers = params["PaliGemma"]["llm"]["layers"]
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1"):
        bias = layers[name]["Dense_0"]["bias"]
        bias.value = bias.value.at[..., -8:].set(1)
    nnx.update(model, params)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter()))
    trainable = nnx.state(model, trainable_filter)
    paths = ["/".join(path) for path in trainable.flat_state()]
    assert any(path.startswith("PaliGemma/img/") for path in paths)
    assert any(path.startswith("dmpel_lora_router/") for path in paths)
    assert all(path.endswith("_expert_1") for path in paths if "/llm/" in path)

    second_observation = dataclasses.replace(observation, tokenized_prompt=jnp.array([[3, 4, 0, 0]]))
    losses = model.compute_loss(key, second_observation, jnp.zeros((1, 2, 4)))
    assert losses.shape == (1, 2)
    assert np.all(np.isfinite(losses))

    def loss(policy):
        return policy.compute_loss(key, second_observation, jnp.zeros((1, 2, 4))).mean()

    grads = nnx.grad(loss, argnums=nnx.DiffState(0, trainable_filter))(model)
    expert_gradients = [value.value for path, value in grads.flat_state().items() if path[-1].endswith("_b_expert_1")]
    assert expert_gradients
    assert any(jnp.any(gradient != 0) for gradient in expert_gradients)
    assert model.sample_actions(key, second_observation, num_steps=2).shape == (1, 2, 4)

    second = tmp_path / "second.npz"
    graph, params = nnx.split(model)
    updated = dmpel.finish_stage(
        ReplayState(graph, params),
        second_observation,
        prior=[first],
        destination=second,
        replay_steps=2,
    )
    with np.load(second) as replay:
        assert replay["coefficients"].shape == (1, 2, 2)
    updated_vision = updated.params["PaliGemma"]["img"].to_pure_dict()
    original_vision = params["PaliGemma"]["img"].to_pure_dict()
    jax.tree.map(np.testing.assert_array_equal, updated_vision, original_vision)


@dataclasses.dataclass
class ReplayState:
    model_def: object
    params: object


def test_initialize_expert_is_orthogonal_to_restored_factors():
    key0, key1, key2 = jax.random.split(jax.random.key(5), 3)
    shape = (2, 2, 8, 2)
    restored_a0 = jax.random.normal(key0, shape)
    restored_a1 = restored_a0 + jax.random.normal(key1, shape)
    initial_a2 = jax.random.normal(key2, shape).at[0, 0].set(restored_a0[0, 0])
    params = nnx.State(
        {
            "kv_einsum_1": {
                "lora_a_expert_0": nnx.Param(restored_a0).to_state(),
                "lora_a_expert_1": nnx.Param(restored_a1).to_state(),
                "lora_a_expert_2": nnx.Param(initial_a2).to_state(),
                "lora_b_expert_2": nnx.Param(jnp.zeros(shape)).to_state(),
            }
        }
    )
    updated = jax.jit(lambda state: dmpel.initialize_expert(state, 2))(params)["kv_einsum_1"]
    new_a = updated["lora_a_expert_2"].value
    for i, previous in enumerate((restored_a0, restored_a1)):
        np.testing.assert_allclose(jnp.sum(previous * new_a, axis=(-2, -1)), 0, atol=5e-6)
        np.testing.assert_array_equal(updated[f"lora_a_expert_{i}"].value, previous)
    np.testing.assert_allclose(jnp.linalg.norm(new_a, axis=(-2, -1)), 1, atol=1e-6)
    np.testing.assert_array_equal(updated["lora_b_expert_2"].value, 0)
