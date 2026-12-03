import copy
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from torch import nn

from openpi.models_pytorch.attention_lora import Pi05InfLoRA
from openpi.models_pytorch.attention_lora import transformer_stack
from openpi.models_pytorch.keep_lora import KeepLoRA


def tiny_model():
    model = nn.Module()
    for name in ("vision_tower", "language_model", "gemma_expert"):
        attention = nn.Module()
        attention.q_proj = nn.Linear(8, 8)
        attention.k_proj = nn.Linear(8, 8)
        attention.v_proj = nn.Linear(8, 8)
        setattr(model, name, nn.ModuleDict({"self_attn": attention}))
    return model


def forward(model, x):
    return torch.cat([projection(x) for _, projection in model.named_modules() if isinstance(projection, nn.Linear)])


@pytest.mark.parametrize("adapter_type", [KeepLoRA, Pi05InfLoRA])
@pytest.mark.parametrize("freeze_vision", [False, True])
def test_kv_adapters_use_their_modules_rank(adapter_type, freeze_vision):
    ranks = {"SigLIP": 1, "Gemma": 2, "Action Expert": 3}
    if freeze_vision:
        del ranks["SigLIP"]
    model = tiny_model()
    vision_k = model.vision_tower.self_attn.k_proj
    vision_v = model.vision_tower.self_attn.v_proj
    adapter = adapter_type(model, rank=ranks, freeze_vision=freeze_vision)
    assert {transformer_stack(name) for name in adapter.names} == ranks.keys()
    if freeze_vision:
        assert model.vision_tower.self_attn.k_proj is vision_k
        assert model.vision_tower.self_attn.v_proj is vision_v
        assert not any(param.requires_grad for param in model.vision_tower.parameters())
        assert all("vision_tower" not in name for name in adapter.gpm_state_dict())
    for name, projection in adapter.projections():
        rank = ranks[transformer_stack(name)]
        assert projection.lora_A.shape == (rank, 8)
        assert projection.lora_B.shape == (8, rank)
    restored = adapter_type(tiny_model(), rank=ranks, gpm_state=adapter.gpm_state_dict(), freeze_vision=freeze_vision)
    restored.load_adapter_state_dict(adapter.adapter_state_dict())


def test_initialization_projection_and_checkpoint(tmp_path):
    torch.manual_seed(19)
    model = tiny_model()
    reference = copy.deepcopy(model)
    x = torch.randn(2, 8)
    target = torch.randn_like(forward(model, x))
    original = forward(model, x).detach()
    (forward(reference, x) - target).square().mean().backward()
    reference_params = dict(reference.named_parameters())
    adapter = KeepLoRA(model, rank=2)
    measurements = adapter.initialize_from_loss(
        ((forward(model, x) - target).square().mean() for _ in range(2)),
        weight_energy=0.5,
        measure_gradient_energy=True,
    )

    torch.testing.assert_close(forward(model, x), original, rtol=0, atol=0)
    assert {transformer_stack(name) for name, _ in adapter.projections()} == {"SigLIP", "Gemma", "Action Expert"}
    assert len([p for p in model.parameters() if p.requires_grad]) == 6
    for name, layer in adapter.projections():
        protected = adapter.gpm[name].basis
        assert torch.linalg.vector_norm(layer.lora_A.double() @ protected) < 1e-5
        assert torch.count_nonzero(layer.lora_B_initial) > 0
        assert layer.weight.grad is None
        dense = reference_params[f"{name}.weight"].grad
        allowed = dense - dense @ protected.float() @ protected.float().T
        assert measurements[name]["raw_energy"] == pytest.approx(dense.square().sum().item())
        assert measurements[name]["allowed_energy"] == pytest.approx(allowed.square().sum().item())
        assert measurements[name]["lora_energy"] == pytest.approx((allowed @ layer.lora_A.T).square().sum().item())

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
    (forward(model, x) - target).square().mean().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in adapter.parameters())
    optimizer.step()
    adapted = forward(model, x).detach()
    assert not torch.equal(adapted, original)

    resumed = copy.deepcopy(reference)
    resumed_adapter = KeepLoRA(resumed, rank=2, gpm_state=adapter.gpm_state_dict())
    resumed_adapter.load_adapter_state_dict(adapter.adapter_state_dict())
    torch.testing.assert_close(forward(resumed, x), adapted, rtol=0, atol=0)

    adapter.merge()
    with adapter.merged_model():
        safetensors.torch.save_model(model, str(tmp_path / "model.safetensors"))
    safetensors.torch.load_model(reference, str(tmp_path / "model.safetensors"), strict=True)
    torch.testing.assert_close(forward(reference, x), adapted)


def collect_toy_features(model, adapter, *batches):
    tokens = batches[0].shape[1]
    observation = SimpleNamespace(
        image_masks={"base_0_rgb": torch.tensor([True]), "right_wrist_0_rgb": torch.tensor([False])},
        tokenized_prompt_mask=torch.tensor([[True] * tokens + [False] * tokens]),
        state=torch.zeros(1, 8),
    )
    with adapter.collect():
        for valid in batches:
            padding = torch.roll(valid, shifts=1, dims=-1) * 100
            adapter.set_observation_masks(observation)
            for x in (valid, valid, padding):
                model.vision_tower.self_attn.k_proj(x)
            model.language_model.self_attn.k_proj(torch.cat([valid, valid, padding, valid, padding], dim=1))
            model.gemma_expert.self_attn.k_proj(valid)


@pytest.mark.parametrize("adapter_type", [KeepLoRA, Pi05InfLoRA])
@pytest.mark.parametrize("freeze_vision", [False, True])
def test_subspace_statistics_exclude_missing_cameras_and_token_padding(adapter_type, freeze_vision):
    model = tiny_model()
    adapter = adapter_type(model, rank=2, freeze_vision=freeze_vision)
    valid = torch.eye(8)[0].reshape(1, 1, 8)
    collect_toy_features(model, adapter, valid)
    if isinstance(adapter, KeepLoRA):
        adapter.update_protection(0.95)
    else:
        adapter.update_gpm(None, 0.95)
    for memory in adapter.gpm.values():
        assert memory.mode == "remove"
        torch.testing.assert_close(memory.basis.abs(), valid.reshape(8, 1).double())


@pytest.mark.parametrize(("protection_update", "protected_rank"), [("mtil", 3), ("covariance", 1)])
def test_keeplora_protection_updates_from_the_selected_feature_statistic(protection_update, protected_rank):
    model = tiny_model()
    adapter = KeepLoRA(model, rank=2, protection_update=protection_update)
    directions = torch.eye(8, dtype=torch.float64)
    for memory in adapter.gpm.values():
        memory.basis = directions[:, :1].clone()

    first = directions[:4].float() * torch.tensor([[3.0], [1.0], [1.0], [1.0]])
    second = first.clone()
    second[3].neg_()
    collect_toy_features(model, adapter, first.unsqueeze(0), second.unsqueeze(0))
    adapter.update_protection(0.95)

    # The last direction cancels in the MTIL feature sum; covariance keeps it but weight 3^4 dominates.
    expected = directions[:, :protected_rank]
    for memory in adapter.gpm.values():
        assert memory.mode == "remove"
        torch.testing.assert_close(memory.basis @ memory.basis.T, expected @ expected.T)


@pytest.mark.parametrize("protection_update", ["inflora", "mtil", "covariance"])
def test_action_expert_threshold_only_changes_its_protection(protection_update):
    model = tiny_model()
    if protection_update == "inflora":
        adapter = Pi05InfLoRA(model, rank=2, freeze_vision=True)
        initial_rank = 0
    else:
        adapter = KeepLoRA(model, rank=2, protection_update=protection_update, freeze_vision=True)
        initial_rank = 1
        for memory in adapter.gpm.values():
            memory.basis = torch.eye(8, dtype=torch.float64)[:, 3:4]

    features = torch.eye(8)[:3] * torch.tensor([[3.0], [1.0], [1.0]])
    collect_toy_features(model, adapter, features.unsqueeze(0))
    thresholds = {"Gemma": 0.8, "Action Expert": 0.9999}
    if protection_update == "inflora":
        adapter.update_gpm(None, thresholds)
    else:
        adapter.update_protection(thresholds)

    protected_ranks = {"Gemma": initial_rank + 1, "Action Expert": initial_rank + 3}
    for name, memory in adapter.gpm.items():
        assert 8 - memory.allowed_basis(8).shape[1] == protected_ranks[transformer_stack(name)]


def test_pi05_inflora_shares_kv_basis_freezes_a_and_restores_gpm():
    torch.manual_seed(19)
    model = tiny_model()
    base = copy.deepcopy(model)
    adapter = Pi05InfLoRA(model, rank=2)
    first_direction = torch.eye(8)[0].reshape(1, 1, 8)
    collect_toy_features(model, adapter, first_direction)
    adapter.update_gpm(None, 0.95)

    restored = Pi05InfLoRA(base, rank=2, gpm_state=adapter.gpm_state_dict())
    next_direction = torch.eye(8)[2].reshape(1, 1, 8)
    collect_toy_features(base, restored, next_direction)
    restored.initialize()
    assert len(restored.gpm) == 3
    for layer in restored.layers:
        torch.testing.assert_close(layer.k_proj.lora_A, layer.v_proj.lora_A)
        assert torch.count_nonzero(layer.k_proj.lora_A) == 1
    for _, projection in restored.projections():
        assert not projection.lora_A.requires_grad
        assert torch.count_nonzero(projection.lora_A @ first_direction.flatten()) == 0
        assert torch.count_nonzero(projection.lora_B) == 0

    assert len([parameter for parameter in base.parameters() if parameter.requires_grad]) == 6
    forward(base, next_direction).square().mean().backward()
    assert all(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) for parameter in restored.parameters()
    )
