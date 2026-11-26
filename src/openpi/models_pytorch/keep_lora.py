"""KeepLoRA v1 for the K/V projections of Pi0.5's three transformer stacks."""

import contextlib

import torch
from torch.nn import functional as F  # noqa: N812

from openpi.models_pytorch.attention_lora import InfLoRALinear
from openpi.models_pytorch.attention_lora import VisionInfLoRA
from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS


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


def transformer_stack(name):
    parts = name.split(".")
    if "vision_tower" in parts:
        return "SigLIP"
    if "language_model" in parts:
        return "Gemma"
    if "gemma_expert" in parts:
        return "Action Expert"
    return None


class KeepLoRA(VisionInfLoRA):
    projection_type = KeepLoRALinear
    adapter_tensors = ("lora_A", "lora_B", "lora_B_initial")

    @staticmethod
    def is_target(name):
        return name.endswith(".self_attn") and transformer_stack(name) is not None

    def __init__(self, model, rank, gpm_state=None):
        super().__init__(model, rank, gpm_state)
        stacks = {transformer_stack(name) for name in self.names}
        if stacks != {"SigLIP", "Gemma", "Action Expert"}:
            raise ValueError(f"Expected K/V projections in all three Pi0.5 stacks, found {sorted(stacks)}")

    def make_gpm(self, gpm_state):
        names = [name for name, _ in self.projections()]
        return self.load_gpm(names, gpm_state)

    def projections(self):
        for name, layer in zip(self.names, self.layers, strict=True):
            yield f"{name}.k_proj", layer.k_proj
            yield f"{name}.v_proj", layer.v_proj

    def initialize_from_loss(self, losses, weight_energy):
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
                layer.lora_A[:rank].copy_(vh[:rank])
                layer.lora_B[:, :rank].copy_(u[:, :rank] * singular[:rank])
                layer.lora_B_initial.copy_(layer.lora_B)

    @contextlib.contextmanager
    def collect(self):
        """Collect one input covariance per attention block with padded tokens excluded."""
        self._sums = {}
        self._counts = {}
        handles = []

        def hook(name, inputs):
            x = inputs[0].detach()
            stack = transformer_stack(name)
            if stack == "SigLIP":
                camera = self._camera_calls.get(name, 0)
                self._camera_calls[name] = camera + 1
                x = x[self._camera_masks[camera]]
            elif stack == "Gemma":
                if self._prefix_mask is None:
                    vision_tokens, remainder = divmod(
                        x.shape[1] - self._language_mask.shape[1], len(self._camera_masks)
                    )
                    if vision_tokens <= 0 or remainder:
                        raise ValueError("Cannot match Gemma prefix positions to image and language masks")
                    self._prefix_mask = torch.cat(
                        [mask[:, None].expand(-1, vision_tokens) for mask in self._camera_masks]
                        + [self._language_mask],
                        dim=1,
                    )
                x = x[self._prefix_mask]
            x = x.reshape(-1, x.shape[-1]).float()
            if x.shape[0] == 0:
                return
            if name not in self._sums:
                self._sums[name] = x.T @ x
                self._counts[name] = x.shape[0]
            else:
                self._sums[name].addmm_(x.T, x)
                self._counts[name] += x.shape[0]

        try:
            for name, layer in zip(self.names, self.layers, strict=True):
                handles.append(layer.k_proj.register_forward_pre_hook(lambda _layer, inputs, n=name: hook(n, inputs)))
            with torch.no_grad():
                yield
        finally:
            for handle in handles:
                handle.remove()

    def set_observation_masks(self, observation):
        default = torch.ones(observation.state.shape[:-1], device=observation.state.device, dtype=torch.bool)
        self._camera_masks = [observation.image_masks.get(key, default).bool() for key in IMAGE_KEYS]
        self._language_mask = observation.tokenized_prompt_mask.bool()
        self._camera_calls = {}
        self._prefix_mask = None

    def update_protection(self, threshold):
        if self._sums.keys() != set(self.names):
            raise ValueError("Missing KeepLoRA features for one or more attention blocks")
        for name in self.names:
            covariance = self._sums.pop(name).cpu().double() / self._counts.pop(name)
            for kind in ("k_proj", "v_proj"):
                self.gpm[f"{name}.{kind}"].update(covariance, threshold)
