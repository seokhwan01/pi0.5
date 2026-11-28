"""CPU tests for the constraints and checkpoint compatibility, without weights/data."""

import copy

import pytest
import safetensors.torch
import torch
from torch import nn
from transformers import SiglipVisionConfig
from transformers import SiglipVisionModel

from openpi.models_pytorch.attention_lora import DualGPM
from openpi.models_pytorch.attention_lora import VisionInfLoRA


def tiny_model():
    torch.manual_seed(7)
    model = nn.Module()
    model.vision_tower = SiglipVisionModel(
        SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=16,
            patch_size=8,
        )
    )
    model.head = nn.Linear(16, 3)
    return model


def forward(model, images):
    return model.head(model.vision_tower(images).last_hidden_state.mean(1))


def test_b_only_gradient_and_merge_checkpoint(tmp_path):
    model = tiny_model()
    reference = copy.deepcopy(model)
    x = torch.randn(2, 3, 16, 16)
    expected = forward(model, x).detach()
    adapter = VisionInfLoRA(model, rank=3)
    with adapter.collect():
        forward(model, x)
    statistics = adapter.statistics()
    adapter.initialize(statistics)
    torch.testing.assert_close(forward(model, x), expected)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 4
    assert all(n.endswith("lora_B") for n in trainable)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=0.02)
    loss = (forward(model, x) - torch.ones(2, 3)).square().mean()
    loss.backward()
    assert all(p.grad is not None for p in adapter.parameters())
    assert any(p.grad.abs().sum() > 0 for p in adapter.parameters())
    optimizer.step()
    for name, param in model.named_parameters():
        if name in before:
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)
    adapted = forward(model, x).detach()
    adapter.merge()
    with adapter.merged_model():
        safetensors.torch.save_model(model, str(tmp_path / "model.safetensors"))
    safetensors.torch.load_model(reference, str(tmp_path / "model.safetensors"), strict=True)
    torch.testing.assert_close(forward(reference, x), adapted, atol=2e-6, rtol=1e-5)
    # Next task starts from exactly the cumulative merged model.
    torch.testing.assert_close(forward(model, x), forward(reference, x), atol=2e-6, rtol=1e-5)


def test_dualgpm_protects_previous_energy_and_new_updates():
    gpm = DualGPM()
    covariance = torch.diag(torch.tensor([10.0, 4.0, 0.1, 0.01, 0.0, 0.0]))
    gpm.update(covariance, 0.95)
    assert gpm.mode == "remove"
    protected = gpm.basis
    a = gpm.initialize_a(torch.eye(6), rank=2).double()
    delta = torch.randn(6, 2, dtype=torch.float64) @ a
    torch.testing.assert_close(delta @ protected, torch.zeros(6, protected.shape[1], dtype=torch.float64))
    free = gpm.allowed_basis(6)
    assert (free.T @ covariance.double()).square().sum() <= 0.05 * covariance.square().sum() + 1e-8
    restored = DualGPM.from_state_dict(gpm.state_dict())
    torch.testing.assert_close(restored.initialize_a(torch.eye(6), 2), a.float())


def test_first_task_retain_stores_complement_and_shrinks():
    gpm = DualGPM()
    gpm.update(torch.eye(8), 0.7)
    assert gpm.mode == "retain"
    assert gpm.basis.shape == (8, 2)
    old_free = gpm.basis.clone()
    a = gpm.initialize_a(torch.eye(8), 4)
    assert torch.linalg.matrix_rank(a) == 2  # No arbitrary nullspace directions.
    protected = torch.eye(8, dtype=torch.float64) - old_free @ old_free.T
    assert torch.linalg.norm(a.double() @ protected) < 1e-7
    c = old_free[:, :1] @ old_free[:, :1].T
    gpm.update(c, 0.95)
    assert gpm.basis.shape == (8, 1)
    assert (gpm.basis.T @ c).square().sum() < 1e-12


def test_exhausted_space_and_zero_statistics_fail():
    gpm = DualGPM(torch.empty(4, 0), "retain")
    with pytest.raises(ValueError, match="no free"):
        gpm.initialize_a(torch.eye(4), 2)
    with pytest.raises(ValueError, match="empty"):
        DualGPM().update(torch.zeros(4, 4), 0.95)


def test_adapter_and_optimizer_resume(tmp_path):
    model = tiny_model()
    adapter = VisionInfLoRA(model, 3)
    x = torch.randn(2, 3, 16, 16)
    with adapter.collect():
        forward(model, x)
    adapter.initialize(adapter.statistics())
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.01)
    forward(model, x).square().sum().backward()
    opt.step()
    opt.zero_grad()
    torch.save({"adapter": adapter.adapter_state_dict(), "optimizer": opt.state_dict()}, tmp_path / "state.pt")
    other = tiny_model()
    other_adapter = VisionInfLoRA(other, 3)
    other_opt = torch.optim.AdamW(other_adapter.parameters(), lr=0.01)
    state = torch.load(tmp_path / "state.pt", weights_only=True)
    other_adapter.load_adapter_state_dict(state["adapter"])
    other_opt.load_state_dict(state["optimizer"])
    for network, optimizer in ((model, opt), (other, other_opt)):
        forward(network, x).square().sum().backward()
        optimizer.step()
    torch.testing.assert_close(forward(model, x), forward(other, x))


def test_statistics_are_second_moments_and_hooks_are_removed():
    model = tiny_model()
    adapter = VisionInfLoRA(model, 2)
    captured = []
    handle = adapter.layers[0].k_proj.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach()))
    with adapter.collect():
        forward(model, torch.randn(2, 3, 16, 16))
    handle.remove()
    x = captured[0].reshape(-1, 16).double()
    torch.testing.assert_close(adapter.statistics()[adapter.names[0]], x.T @ x / len(x), atol=2e-7, rtol=1e-6)
    moment = adapter.statistics()[adapter.names[0]]
    forward(model, torch.randn(2, 3, 16, 16))
    torch.testing.assert_close(adapter.statistics()[adapter.names[0]], moment, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("mode", "directions", "allowed_energy"), [("remove", None, 169), ("remove", [0], 160), ("retain", [1, 2], 160)]
)
def test_inflora_gradient_energy_uses_the_unscaled_adapter_span(mode, directions, allowed_energy):
    adapter = VisionInfLoRA(tiny_model(), rank=2)
    gradient = torch.zeros(16, 16)
    gradient[0, :3] = torch.tensor([3.0, 4.0, 12.0])
    basis = None if directions is None else torch.eye(16)[:, directions]
    for name in adapter.names:
        adapter.gpm[name] = DualGPM(basis, mode)
    for _, layer in adapter.projections():
        layer.lora_A[0, 1] = 0.577

    def losses():
        yield sum((layer.weight * gradient).sum() for _, layer in adapter.projections())

    measurements = adapter.measure_inflora_gradient_energy(losses())
    for values in measurements.values():
        assert values == {
            "raw_energy": 169.0,
            "allowed_energy": float(allowed_energy),
            "lora_energy": 16.0,
            "effective_rank": 1,
            "requested_rank": 2,
        }
    assert all(parameter.requires_grad for parameter in adapter.parameters())
