"""InfLoRA for SigLIP K/V projections (A fixed, B trainable).

GPM stores either protected directions (remove) or their orthogonal complement
(retain). Statistics and decompositions are independent of the optimizer. The
energy convention matches InfLoRA: squared singular values of the second moment.
"""

import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


class DualGPM:
    def __init__(self, basis=None, mode="remove"):
        if mode not in ("remove", "retain"):
            raise ValueError(f"Unknown projection mode: {mode}")
        self.basis = None if basis is None else basis.detach().cpu().double()
        self.mode = mode

    def state_dict(self):
        return {"basis": self.basis, "mode": self.mode}

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)

    def allowed_basis(self, dim):
        if self.basis is None:
            return torch.eye(dim, dtype=torch.float64)
        if self.basis.shape[0] != dim:
            raise ValueError("GPM and activation dimensions differ")
        if self.mode == "retain":
            return self.basis
        return torch.linalg.qr(self.basis, mode="complete").Q[:, self.basis.shape[1] :]

    def initialize_a(self, covariance, rank):
        covariance = covariance.detach().cpu().double()
        allowed = self.allowed_basis(covariance.shape[0])
        if allowed.shape[1] == 0:
            raise ValueError("DualGPM has no free input directions left; lower the protection threshold")
        u, s, _ = torch.linalg.svd(allowed.T @ covariance, full_matrices=False)
        numerical_rank = int((s > max(float(s.max()) * 1e-7, 1e-12)).sum())
        effective_rank = min(rank, numerical_rank)
        if effective_rank == 0:
            raise ValueError("Current task has no measurable activation energy in the allowed subspace")
        # Never fill rank-deficient projections with arbitrary SVD null vectors.
        a = torch.zeros(rank, covariance.shape[0], dtype=torch.float32)
        a[:effective_rank] = (allowed @ u[:, :effective_rank]).T.float() / math.sqrt(3)
        return a

    def update(self, covariance, threshold):
        if not 0 < threshold < 1:
            raise ValueError("DualGPM threshold must be strictly between 0 and 1")
        c = covariance.detach().cpu().double()
        total = c.square().sum()
        if not torch.isfinite(total) or total <= 1e-20:
            raise ValueError("Cannot update DualGPM from empty or non-finite statistics")
        dim = c.shape[0]
        allowed = self.allowed_basis(dim)
        if allowed.shape[1] == 0:
            return
        u, s, _ = torch.linalg.svd(allowed.T @ c, full_matrices=True)
        energy = s.square()
        already_protected = (total - energy.sum()).clamp_min(0)
        needed = threshold * total - already_protected
        r = 0
        if needed > total * 1e-12:
            r = min(int(torch.searchsorted(energy.cumsum(0), needed)) + 1, len(s))
        if self.mode == "retain":
            self.basis = allowed @ u[:, r:]
        else:
            new = allowed @ u[:, :r]
            old = torch.empty(dim, 0, dtype=torch.float64) if self.basis is None else self.basis
            protected = torch.cat((old, new), dim=1)
            q = torch.linalg.qr(protected, mode="complete").Q
            if protected.shape[1] > dim // 2:
                self.basis = q[:, protected.shape[1] :]
                self.mode = "retain"
            else:
                self.basis = q[:, : protected.shape[1]]


class InfLoRALinear(nn.Linear):
    """Preserve base weight/bias paths for ordinary checkpoint compatibility."""

    def __init__(self, base, rank):
        if not 0 < rank <= base.in_features:
            raise ValueError("rank must be between 1 and the input dimension")
        # Reuse existing parameters; do not allocate or initialize another base weight.
        nn.Module.__init__(self)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(requires_grad=False)
        if self.bias is not None:
            self.bias.requires_grad_(requires_grad=False)
        self.register_buffer("lora_A", torch.zeros(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return base + delta.to(base.dtype)

    @torch.no_grad()
    def merge(self):
        self.weight.copy_((self.weight.float() + self.lora_B @ self.lora_A).to(self.weight.dtype))
        self.lora_B.zero_()
        self.lora_A.zero_()


class VisionInfLoRA:
    """Wrap SigLIP projections only; freeze every other model parameter."""

    projection_type = InfLoRALinear
    adapter_tensors = ("lora_A", "lora_B")

    @staticmethod
    def is_target(name):
        return "vision_tower" in name and name.endswith(".self_attn")

    def __init__(self, model, rank, gpm_state=None):
        model.requires_grad_(requires_grad=False)
        self.layers = []
        self.names = []
        for name, module in model.named_modules():
            if self.is_target(name):
                if not isinstance(module.k_proj, nn.Linear) or not isinstance(module.v_proj, nn.Linear):
                    raise TypeError(f"Expected Linear K/V projections at {name}")
                if isinstance(module.k_proj, InfLoRALinear):
                    raise ValueError("InfLoRA is already installed")
                if module.k_proj.in_features != module.v_proj.in_features:
                    raise ValueError(f"K/V input dimensions differ at {name}")
                module.k_proj = self.projection_type(module.k_proj, rank)
                module.v_proj = self.projection_type(module.v_proj, rank)
                self.layers.append(module)
                self.names.append(name)
        if not self.layers:
            raise ValueError("No target self-attention modules found")
        self.gpm = self.make_gpm(gpm_state)
        self._sums = {}
        self._counts = {}

    def make_gpm(self, gpm_state):
        return self.load_gpm(self.names, gpm_state)

    @staticmethod
    def load_gpm(names, gpm_state):
        if gpm_state is not None and set(gpm_state) != set(names):
            raise ValueError("Saved DualGPM layer names do not match this model")
        return {name: DualGPM() if gpm_state is None else DualGPM.from_state_dict(gpm_state[name]) for name in names}

    def parameters(self):
        return [p.lora_B for layer in self.layers for p in (layer.k_proj, layer.v_proj)]

    @contextlib.contextmanager
    def collect(self):
        """Collect valid-image activations in a separate no-grad vision pass."""
        self._sums = {}
        self._counts = {}
        handles = []

        def hook(name, _module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            moment = x.T @ x
            if name not in self._sums:
                self._sums[name] = moment
                self._counts[name] = x.shape[0]
            else:
                self._sums[name].add_(moment)
                self._counts[name] += x.shape[0]

        try:
            for name, layer in zip(self.names, self.layers, strict=True):
                handles.append(layer.k_proj.register_forward_pre_hook(lambda m, x, n=name: hook(n, m, x)))
            with torch.no_grad():
                yield
        finally:
            for handle in handles:
                handle.remove()

    def statistics(self):
        if set(self._sums) != set(self.names):
            raise ValueError("No statistics for one or more vision blocks; check image masks")
        self._sums = {name: moment.cpu() for name, moment in self._sums.items()}
        return {name: self._sums[name].double() / self._counts[name] for name in self.names}

    @torch.no_grad()
    def initialize(self, statistics):
        for name, layer in zip(self.names, self.layers, strict=True):
            a = self.gpm[name].initialize_a(statistics[name], layer.k_proj.lora_A.shape[0])
            for projection in (layer.k_proj, layer.v_proj):
                projection.lora_A.copy_(a)
                projection.lora_B.zero_()

    def update_gpm(self, statistics, threshold):
        for name in self.names:
            self.gpm[name].update(statistics[name], threshold)

    def gpm_state_dict(self):
        return {name: gpm.state_dict() for name, gpm in self.gpm.items()}

    def adapter_state_dict(self):
        return {
            f"{name}.{key}.{part}": getattr(getattr(layer, key), part).detach().cpu().clone()
            for name, layer in zip(self.names, self.layers, strict=True)
            for key in ("k_proj", "v_proj")
            for part in self.adapter_tensors
        }

    @torch.no_grad()
    def load_adapter_state_dict(self, state):
        expected = self.adapter_state_dict()
        if state.keys() != expected.keys():
            raise ValueError("Adapter checkpoint keys do not match")
        for name, layer in zip(self.names, self.layers, strict=True):
            for key in ("k_proj", "v_proj"):
                for part in self.adapter_tensors:
                    target = getattr(getattr(layer, key), part)
                    value = state[f"{name}.{key}.{part}"]
                    if target.shape != value.shape:
                        raise ValueError("Adapter checkpoint shape does not match")
                    target.copy_(value)

    def merge(self):
        for layer in self.layers:
            layer.k_proj.merge()
            layer.v_proj.merge()

    @contextlib.contextmanager
    def merged_model(self):
        """Expose ordinary Linear modules for safetensors.save_model after merge."""
        originals = []
        try:
            for layer in self.layers:
                for key in ("k_proj", "v_proj"):
                    projection = getattr(layer, key)
                    if torch.count_nonzero(projection.lora_B):
                        raise ValueError("Call merge() before exporting a standard checkpoint")
                    plain = nn.Linear(
                        projection.in_features, projection.out_features, bias=projection.bias is not None, device="meta"
                    )
                    plain.weight = projection.weight
                    plain.bias = projection.bias
                    originals.append((layer, key, projection))
                    setattr(layer, key, plain)
            yield
        finally:
            for layer, key, projection in originals:
                setattr(layer, key, projection)
