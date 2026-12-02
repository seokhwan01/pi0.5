"""KeepLoRA v1 for the K/V projections of Pi0.5's three transformer stacks."""

import contextlib

import torch
from torch.nn import functional as F  # noqa: N812

from openpi.models_pytorch.attention_lora import InfLoRALinear
from openpi.models_pytorch.attention_lora import Pi05InfLoRA
from openpi.models_pytorch.attention_lora import transformer_stack as transformer_stack  # noqa: PLC0414


class KeepLoRALinear(InfLoRALinear):
    def __init__(self, base, rank):
        super().__init__(base, rank)
        if rank > self.out_features:
            raise ValueError("KeepLoRA rank must also fit the output dimension")
        self.register_buffer("lora_B_initial", torch.zeros_like(self.lora_B))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        # Equivalent to subtracting the initial low-rank update from the base weights.
        # This form keeps the frozen bfloat16 base and the initial output intact.
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B - self.lora_B_initial)
        return base + delta.to(base.dtype)

    @torch.no_grad()
    def merge(self):
        delta = (self.lora_B - self.lora_B_initial) @ self.lora_A
        self.weight.copy_(self.weight.float() + delta)
        self.lora_A.zero_()
        self.lora_B.zero_()
        self.lora_B_initial.zero_()


class KeepLoRA(Pi05InfLoRA):
    projection_type = KeepLoRALinear
    adapter_tensors = ("lora_A", "lora_B", "lora_B_initial")

    def __init__(self, model, rank, gpm_state=None, *, protection_update="mtil", freeze_vision=False):
        if protection_update not in ("mtil", "covariance"):
            raise ValueError(f"Unknown KeepLoRA protection update: {protection_update}")
        super().__init__(model, rank, gpm_state, freeze_vision=freeze_vision)
        self.protection_update = protection_update

    def make_gpm(self, gpm_state):
        names = [name for name, _ in self.projections()]
        return self.load_gpm(names, gpm_state)

    def initialize_from_loss(self, losses, weight_energy, *, measure_gradient_energy=False):
        """Estimate dense K/V gradients from the current task, then initialize the low-rank factors."""
        gradients = self.estimate_dense_gradients(losses)
        measurements = {} if measure_gradient_energy else None
        with torch.no_grad():
            for name, layer in self.projections():
                memory = self.gpm[name]
                if memory.basis is None:
                    weight = layer.weight.detach().to(device="cpu", dtype=torch.float32)
                    _, singular, vh = torch.linalg.svd(weight, full_matrices=False)
                    energy = singular.square().cumsum(0)
                    size = int(torch.searchsorted(energy, weight_energy * energy[-1])) + 1 if energy[-1] > 0 else 0
                    memory.basis = vh[:size].T.contiguous().double()

                gradient = gradients.pop(name)
                allowed = memory.project_gradient(gradient)
                u, singular, vh = torch.linalg.svd(allowed, full_matrices=False)
                cutoff = torch.linalg.vector_norm(gradient) * 1e-6
                rank = min(layer.lora_A.shape[0], int((singular > cutoff).sum()))
                if measurements is not None:
                    measurements[name] = {
                        "raw_energy": gradient.square().sum(dtype=torch.float64).item(),
                        "allowed_energy": allowed.square().sum(dtype=torch.float64).item(),
                        "lora_energy": singular[:rank].square().sum(dtype=torch.float64).item(),
                        "requested_rank": layer.lora_A.shape[0],
                        "effective_rank": rank,
                    }
                layer.lora_A[:rank].copy_(vh[:rank])
                layer.lora_B[:, :rank].copy_(u[:, :rank] * singular[:rank])
                layer.lora_B_initial.copy_(layer.lora_B)
        return measurements

    @contextlib.contextmanager
    def collect(self):
        if self.protection_update == "covariance":
            with super().collect():
                yield
            return

        self._sums = {}
        self._counts = {}

        def accumulate(name, x):
            # MTIL sums transposed batches by token position. Padding stays in place as zeros.
            features = x.T.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            if name not in self._sums:
                self._sums[name] = features
                self._counts[name] = x.shape[0]
            else:
                if self._sums[name].shape != features.shape:
                    raise ValueError(f"KeepLoRA requires fixed batch and token dimensions at {name}")
                self._sums[name].add_(features)
                self._counts[name] += x.shape[0]

        with self._collect_inputs(accumulate, preserve_token_positions=True):
            yield

    def update_protection(self, threshold):
        if self.protection_update == "covariance":
            for name, _, covariance in self._covariances():
                for kind in ("k_proj", "v_proj"):
                    self.gpm[f"{name}.{kind}"].update(covariance, threshold)
            return

        if not 0 < threshold < 1:
            raise ValueError("KeepLoRA threshold must be strictly between 0 and 1")
        self._validate_statistics()
        for name in self.names:
            features = self._sums.pop(name).double().div_(self._counts.pop(name))
            total_energy = features.square().sum()
            if not torch.isfinite(total_energy):
                raise ValueError(f"Non-finite KeepLoRA activation statistics at {name}")
            for kind in ("k_proj", "v_proj"):
                _update_mtil_subspace(self.gpm[f"{name}.{kind}"], features, total_energy, threshold)


def _update_mtil_subspace(memory, features, total_energy, threshold):
    """Grow the protected basis with principal directions of the residual feature matrix."""
    if memory.mode != "remove":
        raise ValueError("MTIL protection requires a checkpoint with a protected basis")
    basis = memory.basis
    if total_energy == 0:
        if basis is None:
            memory.basis = features[:, :0].clone()
        return
    if basis is None:
        vectors, singular, _ = torch.linalg.svd(features, full_matrices=False)
        rank = max(1, int((singular.square().cumsum(0) < threshold * total_energy).sum()))
        memory.basis = vectors[:, :rank].contiguous()
        return
    free_rank = features.shape[0] - basis.shape[1]
    if free_rank == 0:
        return
    residual = features - basis @ (basis.T @ features)
    vectors, singular, _ = torch.linalg.svd(residual, full_matrices=False)
    energy = singular.square()
    protected_energy = (total_energy - energy.sum()).clamp_min(0)
    needed = threshold * total_energy - protected_energy
    if needed <= 0:
        return
    rank = min(free_rank, int(torch.searchsorted(energy.cumsum(0), needed)) + 1)
    memory.basis = torch.linalg.qr(torch.cat((basis, vectors[:, :rank]), dim=1), mode="reduced").Q
