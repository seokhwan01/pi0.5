import dataclasses

from flax import traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import msgpack_numpy
import pytest

from openpi.models import dmpel
from openpi.models import gemma
from openpi.models import lora
from openpi.models import pi0
from openpi.models import siglip
from openpi.policies import policy
from openpi.policies import policy_config
from openpi.training import config
from openpi.training import data_loader
from openpi.training import dmpel as replay


@pytest.fixture
def tiny_config(monkeypatch):
    def tiny_gemma(variant):
        adapter = lora.LoRAConfig(rank=2, alpha=2)
        return gemma.Config(
            width=8,
            depth=2,
            mlp_dim=16,
            num_heads=2,
            num_kv_heads=1,
            head_dim=4,
            lora_configs={"attn": adapter, "ffn": adapter},
        )

    def tiny_vision(variant):
        return {
            "width": 8,
            "depth": 27,
            "mlp_dim": 16,
            "num_heads": 2,
            "patch_size": (112, 112),
            "head_zeroinit": False,
        }

    monkeypatch.setattr(gemma, "get_config", tiny_gemma)
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 16)
    monkeypatch.setattr(siglip, "decode_variant", tiny_vision)
    base = config.get_config("pi05_libero_dmpel_multimodal")
    return dataclasses.replace(base.model, action_dim=8, action_horizon=2, max_token_len=4, dtype="float32")


def _observation(cfg):
    obs = cfg.fake_obs(batch_size=2)
    images = {name: jax.random.normal(jax.random.key(i), x.shape) for i, (name, x) in enumerate(obs.images.items())}
    return dataclasses.replace(
        obs,
        images=images,
        state=obs.state.at[0, 1].set(-0.75),
        image_masks={**obs.image_masks, "right_wrist_0_rgb": jnp.zeros(2, dtype=bool)},
    )


def test_frozen_context_and_routed_tail(tiny_config):
    cfg = dataclasses.replace(tiny_config, dmpel_experts=2)
    model = cfg.create(jax.random.key(0))
    obs = _observation(cfg)
    query, hidden = model.dmpel_context(obs)
    assert query.shape == (2, 8 + 2 * 8 + 8)
    np.testing.assert_array_equal(query[:, -8:], obs.state)
    np.testing.assert_array_equal(query[0, :8], query[1, :8])
    assert not np.allclose(query[0, 8:16], query[1, 8:16])
    masked = dataclasses.replace(obs, image_masks={**obs.image_masks, "left_wrist_0_rgb": jnp.zeros(2, dtype=bool)})
    np.testing.assert_array_equal(model.dmpel_query(masked)[:, 16:24], 0)

    route = model.dmpel_lora_router(query)
    adapters = model.dmpel_lora_experts(route)
    factors = adapters.vision
    np.testing.assert_array_equal(adapters.gemma_coefficients, jnp.stack([route[:, 1:3]] * 2))
    dropped = model.dmpel_lora_experts(route, jax.random.key(8)).gemma_coefficients
    assert dropped.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(
        jnp.where(dropped > 0, dropped * 0.85, adapters.gemma_coefficients), adapters.gemma_coefficients, atol=1e-6
    )
    assert factors[0].a.shape == (14, 2, 8, 8)
    image = model.PaliGemma.img
    base, features = image(obs.images["base_0_rgb"])
    cached = hidden["base_0_rgb"]
    np.testing.assert_allclose(cached, features["encoder"]["block12"]["+mlp"])
    np.testing.assert_allclose(image(cached, factors, method="routed_tail"), base, rtol=1e-5, atol=1e-5)

    bank = model.dmpel_lora_experts.vision.value
    bank.lora_b_expert_1.value = jnp.ones_like(bank.lora_b_expert_1.value) * 0.25
    changed = model.dmpel_lora_experts(route).vision
    assert not np.allclose(image(cached, changed, method="routed_tail"), base)
    np.testing.assert_array_equal(model.dmpel_query(obs), query)


def test_multimodal_gradients_and_sampling(tiny_config):
    key = jax.random.key(2)
    cfg = dataclasses.replace(tiny_config, dmpel_experts=2)
    model = cfg.create(key)
    state = nnx.state(model)
    # Pretrained action residual gates are nonzero.
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1"):
        bias = state["PaliGemma"]["llm"]["layers"][name]["Dense_0"]["bias"]
        bias.value = bias.value.at[..., -8:].set(1)
    nnx.update(model, replay.initialize_expert(state, 1))
    trainable = nnx.All(nnx.Param, nnx.Not(cfg.get_freeze_filter()))
    for path, p in nnx.state(model, trainable).flat_state().items():
        if path[0] == "dmpel_lora_router":
            continue
        assert path[0] in ("dmpel_lora_experts", "PaliGemma")
        assert path[-1].endswith("_expert_1")
        if path[-1].endswith("lora_a_expert_1"):
            old = state.flat_state()[(*path[:-1], path[-1][:-1] + "0")].value
            packed = path[-1].startswith("gating_einsum") or path[-2].startswith("kv_einsum")
            axes = tuple(range(2 if packed else 1, p.value.ndim))
            np.testing.assert_allclose((old * p.value).sum(axes), 0, atol=1e-5)
        else:
            np.testing.assert_array_equal(p.value, 0)

    obs = _observation(cfg)
    actions = cfg.fake_act(batch_size=2)

    def loss(m):
        return m.compute_loss(key, obs, actions).mean()

    graph, params = nnx.split(model)

    @jax.jit
    def run(params):
        m = nnx.merge(graph, params)
        grad = nnx.grad(loss, argnums=nnx.DiffState(0, trainable))(m)
        return grad, m.sample_actions(key, obs, num_steps=2)

    grads, sampled = run(params)
    assert sampled.shape == actions.shape
    assert np.isfinite(sampled).all()
    for path, p in grads.flat_state().items():
        if path[-1].endswith("lora_b_expert_1"):
            assert jnp.isfinite(p.value).all(), path
            assert jnp.any(p.value != 0), path


@dataclasses.dataclass
class ReplayState:
    model_def: object
    params: object


def test_record_each_observation_and_replay_only_router(tiny_config, tmp_path):
    obs = _observation(tiny_config)
    samples = [jax.tree.map(lambda x, i=i: np.asarray(x[i % 2]), obs.to_dict()) for i in range(5)]
    for i, sample in enumerate(samples):
        sample["state"] = np.full(8, i, np.float32)
    loader = data_loader.TorchDataLoader(samples, local_batch_size=2, shuffle=True)
    paths = []
    for stage in range(2):
        cfg = dataclasses.replace(tiny_config, dmpel_experts=stage + 1)
        model = cfg.create(jax.random.key(stage))
        graph, params = nnx.split(model)
        path = tmp_path / f"stage_{stage}.npz"
        updated = replay.finish_stage(
            ReplayState(graph, params),
            obs,
            loader,
            prior=paths,
            destination=path,
            replay_steps=0,
            replay_epochs=2,
            seed=42,
        )
        with np.load(path) as data:
            assert data["coefficients"].shape == (5, 4, stage + 1)
            np.testing.assert_array_equal(data["query"][:, -1], np.arange(5))
        if stage:
            with np.load(tmp_path / replay.PRE_REPLAY_ROUTER_FILE, allow_pickle=False) as saved:
                before = params["dmpel_lora_router"].to_pure_dict()
                expected = traverse_util.flatten_dict(before, sep="/")
                assert set(saved.files) == set(expected)
                for key, value in expected.items():
                    np.testing.assert_array_equal(saved[key], value)
            restored = replay.load_pre_replay_router(
                tmp_path / replay.PRE_REPLAY_ROUTER_FILE, updated.params["dmpel_lora_router"].to_pure_dict()
            )
            jax.tree.map(np.testing.assert_array_equal, before, restored)
            for name in params:
                if name != "dmpel_lora_router":
                    jax.tree.map(
                        np.testing.assert_array_equal, params[name].to_pure_dict(), updated.params[name].to_pure_dict()
                    )
            assert not np.allclose(
                params["dmpel_lora_router"]["output"]["kernel"].value,
                updated.params["dmpel_lora_router"]["output"]["kernel"].value,
            )
        paths.append(path)


def test_four_groups_top_k_and_training_dropout():
    router = pi0.DmpelRouter(8, 4, groups=4, rngs=nnx.Rngs(0))
    router.output.bias.value = jnp.where(jnp.eye(4).reshape(-1) > 0, -100.0, 0.0)
    c = router(jnp.zeros((2, 8)))
    np.testing.assert_array_equal(c[0], 1 - jnp.eye(4))
    bank = dmpel.QVBank(14, 8, 8, 8, 8, 4, rngs=nnx.Rngs(1))
    q, v = bank(c[:, 0], jax.random.key(0))
    np.testing.assert_array_equal(q.coefficients, v.coefficients)
    fixed = bank(c[:, 0], None)[0]
    assert jnp.count_nonzero(q.coefficients) < jnp.count_nonzero(fixed.coefficients)
    np.testing.assert_array_equal(fixed.coefficients[0], c[:, 0])


def test_config_isolation_and_real_pi05_shapes():
    legacy = config.get_config("pi05_libero_dmpel")
    seq = config.get_config("pi05_libero_seq_lora")
    multimodal = config.get_config("pi05_libero_dmpel_multimodal")
    assert not legacy.model.dmpel_multimodal
    assert not seq.model.dmpel_multimodal
    assert (seq.batch_size, legacy.batch_size, multimodal.batch_size) == (1, 8, 16)
    assert multimodal.ema_decay is None
    cfg = dataclasses.replace(multimodal.model, dmpel_experts=4)
    model = nnx.eval_shape(cfg.create, jax.random.key(0))
    params = nnx.state(model, nnx.All(nnx.Param, nnx.Not(cfg.get_freeze_filter())))
    assert set(params) == {"dmpel_lora_router", "dmpel_lora_experts", "PaliGemma"}
    assert params["dmpel_lora_router"]["input"]["kernel"].value.shape == (4360, 256)
    assert params["dmpel_lora_router"]["output"]["bias"].value.shape == (16,)
    experts = params["dmpel_lora_experts"]
    assert set(experts) == {"vision", "action_in", "action_out"}
    for projection in ("query", "value"):
        factors = experts["vision"][projection]
        assert set(factors) == {"lora_a_expert_3", "lora_b_expert_3"}
        assert factors["lora_a_expert_3"].value.shape[::2] == (14, 8)

    # Compare every trainable Gemma parameter to the actual ER baseline, including packed K/V and gate/up.
    base = nnx.eval_shape(seq.model.create, jax.random.key(1))
    er_llm = nnx.state(base, seq.trainable_filter)["PaliGemma"]["llm"]
    expected = {path: param.value.shape for path, param in er_llm.flat_state().items()}
    actual = {}
    for path, param in params["PaliGemma"]["llm"].flat_state().items():
        assert path[-1].endswith("_expert_3")
        actual[(*path[:-1], path[-1].removesuffix("_expert_3"))] = param.value.shape
    assert actual == expected
    assert len(actual) == 20
    assert experts["action_in"]["lora_a_expert_3"].value.shape == (1, 32, 16)
    assert experts["action_out"]["lora_b_expert_3"].value.shape == (1, 16, 32)


def test_router_trace_matches_jitted_inference(tiny_config):
    cfg = dataclasses.replace(tiny_config, dmpel_experts=5)
    model = cfg.create(jax.random.key(11))
    bank = model.dmpel_lora_experts.action_out
    bank.lora_b_expert_0.value = jnp.ones_like(bank.lora_b_expert_0.value)
    obs = jax.tree.map(lambda x: x[:1], _observation(cfg))
    inputs = {k: v for k, v in obs.to_dict().items() if v is not None}
    inputs = jax.tree.map(lambda x: np.asarray(x[0]), inputs)
    expected = model.dmpel_lora_router(model.dmpel_query(obs))[0]
    ordinary = policy.Policy(model).infer(inputs)
    assert "router_coefficients" not in ordinary
    # LIBERO returns only actions after its output transform.
    traced = policy.Policy(model, router_trace=True, output_transforms=[lambda x: {"actions": x["actions"]}])
    result = msgpack_numpy.unpackb(msgpack_numpy.packb(traced.infer(inputs)))
    np.testing.assert_allclose(result["actions"], ordinary["actions"], atol=1e-5)
    weights = result["router_coefficients"]
    assert weights.shape == (4, 5)
    np.testing.assert_array_equal(np.count_nonzero(weights, axis=1), [3] * 4)
    np.testing.assert_allclose(weights, expected, atol=1e-5)


def test_manual_router_weights_affect_actions_and_trace(tiny_config):
    cfg = dataclasses.replace(tiny_config, dmpel_experts=4)
    model = cfg.create(jax.random.key(11))
    bank = model.dmpel_lora_experts.action_out
    bank.lora_b_expert_0.value = jnp.ones_like(bank.lora_b_expert_0.value)
    obs = jax.tree.map(lambda x: x[:1], _observation(cfg))
    inputs = {k: v for k, v in obs.to_dict().items() if v is not None}
    inputs = jax.tree.map(lambda x: np.asarray(x[0]), inputs)
    kwargs = {"num_steps": 2}
    ordinary = policy.Policy(model, router_trace=True, sample_kwargs=kwargs).infer(inputs)
    overrides = policy_config._parse_router_weights("vision=2,0,0,0 projection=2,0,0,0", 4)  # noqa: SLF001
    forced_kwargs = {**kwargs, "router_weights": overrides}
    traced = policy.Policy(model, router_trace=True, sample_kwargs=forced_kwargs).infer(inputs)
    np.testing.assert_array_equal(traced["router_coefficients"][[0, 3]], [[2, 0, 0, 0]] * 2)
    np.testing.assert_allclose(traced["router_coefficients"][1:3], ordinary["router_coefficients"][1:3])
    assert not np.allclose(traced["actions"], ordinary["actions"])
    silent = policy.Policy(model, sample_kwargs=forced_kwargs).infer(inputs)
    np.testing.assert_allclose(silent["actions"], traced["actions"], atol=1e-5)
    assert "router_coefficients" not in silent
