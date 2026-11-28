"""KeepLoRA v1 for the K/V projections of Pi0.5's three transformer stacks."""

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

    def make_gpm(self, gpm_state):
        names = [name for name, _ in self.projections()]
        return self.load_gpm(names, gpm_state)

    def initialize_from_loss(self, losses, weight_energy, *, measure_gradient_energy=False):
        """Estimate dense K/V gradients from the current task, then initialize the low-rank factors."""
        projections = dict(self.projections())
        gradients = {
            name: torch.zeros_like(layer.weight, device="cpu", dtype=torch.float32)
            for name, layer in projections.items()
        }
        for layer in projections.values():
            layer.weight.requires_grad_(requires_grad=True)
            layer.lora_B.requires_grad_(requires_grad=False)
        count = 0
        try:
            for loss in losses:
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss while estimating KeepLoRA gradients")
                loss.backward()
                for name, layer in projections.items():
                    if layer.weight.grad is not None:
                        gradients[name].add_(layer.weight.grad.detach().to(device="cpu", dtype=torch.float32))
                        layer.weight.grad = None
                count += 1
        finally:
            for layer in projections.values():
                layer.weight.grad = None
                layer.weight.requires_grad_(requires_grad=False)
                layer.lora_B.requires_grad_(requires_grad=True)
        if count == 0:
            raise ValueError("KeepLoRA requires at least one gradient estimation batch")

        measurements = {} if measure_gradient_energy else None
        with torch.no_grad():
            for name, layer in projections.items():
                memory = self.gpm[name]
                if memory.basis is None:
                    weight = layer.weight.detach().to(device="cpu", dtype=torch.float32)
                    _, singular, vh = torch.linalg.svd(weight, full_matrices=False)
                    energy = singular.square().cumsum(0)
                    size = int(torch.searchsorted(energy, weight_energy * energy[-1])) + 1 if energy[-1] > 0 else 0
                    memory.basis = vh[:size].T.contiguous().double()

                gradient = gradients.pop(name).div_(count)
                basis = memory.basis.float()
                allowed = (gradient @ basis) @ basis.T
                if memory.mode == "remove":
                    allowed = gradient - allowed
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

    def update_protection(self, threshold):
        for name, _, covariance in self._covariances():
            for kind in ("k_proj", "v_proj"):
                self.gpm[f"{name}.{kind}"].update(covariance, threshold)
