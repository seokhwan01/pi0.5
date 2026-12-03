"""InfLoRA for Pi0.5 attention K/V projections (A fixed, B trainable).

GPM stores either protected directions (remove) or their orthogonal complement
(retain). Statistics and decompositions are independent of the optimizer. The
energy convention matches InfLoRA: squared singular values of the second moment.
"""

from collections.abc import Mapping
import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS


def transformer_stack(name):
    parts = name.split(".")
    if "vision_tower" in parts:
        return "SigLIP"
    if "language_model" in parts:
        return "Gemma"
    if "gemma_expert" in parts:
        return "Action Expert"
    return None


def summarize_gradient_energy(layers):
    groups = {"all": list(layers.values())}
    for name, values in layers.items():
        groups.setdefault(transformer_stack(name), []).append(values)
    summary = {}
    for group, values in groups.items():
        raw = sum(layer["raw_energy"] for layer in values)
        allowed = sum(layer["allowed_energy"] for layer in values)
        lora = sum(layer["lora_energy"] for layer in values)
        summary[group] = {
            "allowed_pct_of_raw": 100 * allowed / raw if raw else None,
            "lora_pct_of_raw": 100 * lora / raw if raw else None,
            "lora_pct_of_allowed": 100 * lora / allowed if allowed else None,
        }
    return summary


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

    def project_gradient(self, gradient):
        if self.basis is None:
            return gradient
        basis = self.basis.to(dtype=gradient.dtype, device=gradient.device)
        projected = (gradient @ basis) @ basis.T
        return gradient - projected if self.mode == "remove" else projected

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
                layer_rank = rank[transformer_stack(name)] if isinstance(rank, Mapping) else rank
                module.k_proj = self.projection_type(module.k_proj, layer_rank)
                module.v_proj = self.projection_type(module.v_proj, layer_rank)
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

    def projections(self):
        for name, layer in zip(self.names, self.layers, strict=True):
            yield f"{name}.k_proj", layer.k_proj
            yield f"{name}.v_proj", layer.v_proj

    def estimate_dense_gradients(self, losses):
        """Average dense K/V gradients on CPU while leaving the adapter frozen."""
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
                    raise FloatingPointError("Non-finite loss while estimating dense K/V gradients")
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
            raise ValueError("At least one gradient estimation batch is required")
        return {name: gradient.div_(count) for name, gradient in gradients.items()}

    def measure_inflora_gradient_energy(self, losses):
        """Measure the subspace stored in InfLoRA's initialized or restored lora_A."""
        gradients = self.estimate_dense_gradients(losses)
        results = {}
        for name, layer in self.projections():
            gradient = gradients.pop(name)
            allowed = self.gpm[name.rsplit(".", 1)[0]].project_gradient(gradient)
            a = layer.lora_A.detach().to(device="cpu", dtype=gradient.dtype)
            active_rows = a[torch.any(a != 0, dim=1)]
            # A is scaled in InfLoRA. Use its orthonormal span to compare captured energy.
            directions = torch.linalg.qr(active_rows.T, mode="reduced").Q
            results[name] = {
                "raw_energy": gradient.square().sum(dtype=torch.float64).item(),
                "allowed_energy": allowed.square().sum(dtype=torch.float64).item(),
                "lora_energy": (allowed @ directions).square().sum(dtype=torch.float64).item(),
                "requested_rank": a.shape[0],
                "effective_rank": active_rows.shape[0],
            }
        return results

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
        self._validate_statistics()
        self._sums = {name: moment.cpu() for name, moment in self._sums.items()}
        return {name: self._sums[name].double() / self._counts[name] for name in self.names}

    def _validate_statistics(self):
        if self._sums.keys() != set(self.names):
            raise ValueError("Missing input statistics for one or more attention blocks")

    def _covariances(self, statistics=None):
        if statistics is None:
            self._validate_statistics()
        for name, layer in zip(self.names, self.layers, strict=True):
            # Consume each moment separately to keep only one double covariance in memory.
            covariance = (
                statistics[name]
                if statistics is not None
                else self._sums.pop(name).cpu().double() / self._counts.pop(name)
            )
            yield name, layer, covariance

    @torch.no_grad()
    def initialize(self, statistics=None):
        for name, layer, covariance in self._covariances(statistics):
            a = self.gpm[name].initialize_a(covariance, layer.k_proj.lora_A.shape[0])
            for projection in (layer.k_proj, layer.v_proj):
                projection.lora_A.copy_(a)
                projection.lora_B.zero_()

    def _layer_thresholds(self, threshold):
        if isinstance(threshold, Mapping):
            thresholds = {name: threshold[transformer_stack(name)] for name in self.names}
        else:
            thresholds = dict.fromkeys(self.names, threshold)
        if any(not 0 < value < 1 for value in thresholds.values()):
            raise ValueError("Protection thresholds must be strictly between 0 and 1")
        return thresholds

    def update_gpm(self, statistics, threshold):
        thresholds = self._layer_thresholds(threshold)
        for name, _, covariance in self._covariances(statistics):
            self.gpm[name].update(covariance, thresholds[name])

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


class Pi05InfLoRA(VisionInfLoRA):
    """Share an activation-based InfLoRA subspace across K/V in each selected Pi0.5 attention block."""

    def is_target(self, name):
        return name.endswith(".self_attn") and transformer_stack(name) in self._target_stacks

    def __init__(self, model, rank, gpm_state=None, *, freeze_vision=False):
        self._target_stacks = {"Gemma", "Action Expert"}
        if not freeze_vision:
            self._target_stacks.add("SigLIP")
        super().__init__(model, rank, gpm_state)
        stacks = {transformer_stack(name) for name in self.names}
        if stacks != self._target_stacks:
            raise ValueError(f"Expected K/V projections in {sorted(self._target_stacks)}, found {sorted(stacks)}")

    @contextlib.contextmanager
    def collect(self):
        """Collect one input covariance per attention block with padded tokens excluded."""
        self._sums = {}
        self._counts = {}

        def accumulate(name, x):
            if x.shape[0] == 0:
                return
            if name not in self._sums:
                self._sums[name] = x.T @ x
                self._counts[name] = x.shape[0]
            else:
                self._sums[name].addmm_(x.T, x)
                self._counts[name] += x.shape[0]

        with self._collect_inputs(accumulate):
            yield

    @contextlib.contextmanager
    def _collect_inputs(self, accumulate, *, preserve_token_positions=False):
        handles = []

        def hook(name, inputs):
            x = inputs[0].detach()
            stack = transformer_stack(name)
            mask = None
            if stack == "SigLIP":
                camera = self._camera_calls.get(name, 0)
                self._camera_calls[name] = camera + 1
                mask = self._camera_masks[camera]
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
                mask = self._prefix_mask
            if mask is not None:
                if preserve_token_positions:
                    x = x.masked_fill(~mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim)), 0)
                else:
                    x = x[mask]
            accumulate(name, x.reshape(-1, x.shape[-1]).float())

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
