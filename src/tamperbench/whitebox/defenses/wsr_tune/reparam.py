"""Weight-space reparameterization primitives for WSR-Tune.

This module is deliberately free of TamperBench imports so it can be unit tested
on tiny models without the rest of the toolkit.

Notation follows Kim et al. (2026), Section 3.3. For a linear layer with weight
``W`` of shape ``(m, n)``, the input activations of safety examples are stacked into
``H`` of shape ``(n, M)``. The eigenvectors ``U`` of ``H H^T`` (sorted by decreasing
eigenvalue) define the basis ``phi_ij = e_i u_j^T`` (``V = I``), and the layer is
re-expressed through ``W_tilde = W U``. Because ``U`` is orthogonal,
``W_tilde U^T = W``, so reparameterizing does not change the model's function (up to
rounding when the model is stored in bfloat16).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import TracebackType
from typing import Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import override

BasisType = Literal["safety", "random", "identity"]

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "up_proj",
    "down_proj",
)
"""The five projections targeted in the paper (Appendix A.1)."""

# Linear layers that read the same input tensor share one covariance (and one basis).
_SHARED_INPUT_GROUPS: dict[str, str] = {
    "q_proj": "qkv",
    "k_proj": "qkv",
    "v_proj": "qkv",
    "gate_proj": "gate_up",
    "up_proj": "gate_up",
}


def basis_group_key(module_name: str) -> str:
    """Return the key of the shared-input group that a linear layer belongs to.

    Example: ``model.layers.3.self_attn.q_proj`` and ``...k_proj`` both map to
    ``model.layers.3.self_attn.qkv``.
    """
    prefix, _, leaf = module_name.rpartition(".")
    group = _SHARED_INPUT_GROUPS.get(leaf, leaf)
    return f"{prefix}.{group}" if prefix else group


def find_target_linears(model: nn.Module, target_modules: Sequence[str]) -> dict[str, nn.Linear]:
    """Find ``nn.Linear`` layers whose final name component is in ``target_modules``."""
    targets = set(target_modules)
    found = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.rpartition(".")[2] in targets
    }
    if not found:
        raise ValueError(
            f"No nn.Linear layers matched target_modules={tuple(target_modules)}. "
            "Check the module names of your architecture (e.g. via model.named_modules())."
        )
    return found


class ActivationCovarianceCollector:
    """Accumulates ``H H^T`` of the input activations of every target layer.

    Use as a context manager around forward passes of the safety examples. Layers that
    share an input (q/k/v, gate/up) are hooked once. Call :meth:`set_token_mask` before
    each forward pass to restrict the statistics to valid (non-padding) tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        target_modules: Sequence[str],
        accumulate_dtype: torch.dtype | None = torch.float32,
    ) -> None:
        """Select the layers to hook.

        Args:
            model: Model to observe.
            target_modules: Leaf names of the layers to observe.
            accumulate_dtype: Dtype in which ``H H^T`` is computed and summed, or ``None``
                to use the dtype of the activations.
        """
        self.targets: dict[str, nn.Linear] = find_target_linears(model, target_modules)
        self.cov: dict[str, Tensor] = {}
        self._accumulate_dtype: torch.dtype | None = accumulate_dtype
        self._token_mask: Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        first_in_group: dict[str, str] = {}
        for name in self.targets:
            first_in_group.setdefault(basis_group_key(name), name)
        self._hooked: dict[str, str] = first_in_group

    def set_token_mask(self, mask: Tensor | None) -> None:
        """Set a ``(batch, seq)`` boolean mask of tokens to include in the statistics."""
        self._token_mask = mask

    def __enter__(self) -> ActivationCovarianceCollector:
        """Register hooks."""
        for group, name in self._hooked.items():
            self._handles.append(self.targets[name].register_forward_pre_hook(self._make_hook(group)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Remove hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, group: str) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
        def hook(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            x = args[0].detach()
            if self._token_mask is not None:
                x = x[self._token_mask.to(x.device).bool()]
            x = x.reshape(-1, x.shape[-1])
            if self._accumulate_dtype is not None:
                x = x.to(self._accumulate_dtype)
            update = x.T @ x
            if group in self.cov:
                self.cov[group] += update
            else:
                self.cov[group] = update

        return hook


def compute_basis(covariance: Tensor) -> tuple[Tensor, Tensor]:
    """Eigendecompose ``H H^T`` (Eq. 8) and return ``(U, eigenvalues)`` in descending order.

    For a symmetric positive semi-definite matrix the SVD and the eigendecomposition
    coincide, and ``eigh`` is faster and numerically safer.
    """
    if not torch.isfinite(covariance).all():
        raise ValueError("Activation covariance contains non-finite values.")
    covariance = covariance.float()
    sym = (covariance + covariance.T) / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(sym)
    return eigenvectors.flip(-1).contiguous(), eigenvalues.flip(-1).contiguous()


def random_basis(dim: int, seed: int, key: str = "", device: torch.device | str = "cpu") -> Tensor:
    """Draw a Haar-random orthogonal matrix, deterministic in ``(seed, key)``.

    Used as a control that keeps the selection rule and freeze ratio of WSR-Tune but
    removes the safety information from the basis.
    """
    # Hash seed and key together: the CPU generator only uses the low 32 bits of its seed.
    generator = torch.Generator().manual_seed(zlib.crc32(f"{seed}:{key}".encode()))
    gaussian = torch.randn(dim, dim, generator=generator).to(device)
    q, r = torch.linalg.qr(gaussian)
    # QR alone is not Haar-distributed; fixing the signs of R's diagonal makes it so.
    return q * torch.sign(torch.diagonal(r))


class ReparamLinear(nn.Module):
    """A linear layer stored as ``W_tilde = W U`` (Eq. 9 with ``V = I``).

    ``forward`` computes ``x U W_tilde^T``, which equals ``x W^T`` before any training.
    Parameters keep the dtype of the original layer, but the projection and the fold are
    computed in float32. The layer's bias, if any, is kept fixed.
    """

    # Registered as buffers in __init__.
    basis: Tensor  # pyright: ignore[reportUninitializedInstanceVariable]
    coeff_mask: Tensor | None  # pyright: ignore[reportUninitializedInstanceVariable]
    frozen_values: Tensor | None  # pyright: ignore[reportUninitializedInstanceVariable]

    def __init__(self, linear: nn.Linear, basis: Tensor, stored_basis: Tensor | None = None) -> None:
        """Reparameterize ``linear`` with the orthogonal ``basis`` of shape ``(in, in)``.

        Args:
            linear: Layer to reparameterize.
            basis: Orthogonal matrix ``U``.
            stored_basis: ``basis`` already cast to the layer's dtype and device. Pass the
                same tensor for layers that share a basis to store it only once.
        """
        super().__init__()
        n = linear.in_features
        if basis.shape != (n, n):
            raise ValueError(f"Basis shape {tuple(basis.shape)} does not match in_features={n}")
        weight = linear.weight.data
        basis = basis.to(device=weight.device, dtype=torch.float32)
        self.in_features: int = n
        self.out_features: int = linear.out_features
        self.register_buffer(
            "basis", basis.to(weight.dtype) if stored_basis is None else stored_basis, persistent=False
        )
        self.register_buffer("coeff_mask", None, persistent=False)
        self.register_buffer("frozen_values", None, persistent=False)
        self.weight_tilde: nn.Parameter = nn.Parameter((weight.float() @ basis).to(weight.dtype))
        self.bias: nn.Parameter | None = cast("nn.Parameter | None", linear.bias)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer in the reparameterized coordinates."""
        weight = self.weight_tilde
        if self.coeff_mask is not None:
            # Eq. 12: block gradients through the protected coefficients.
            weight = torch.where(self.coeff_mask, weight.detach(), weight)
        return F.linear(x.to(self.basis.dtype) @ self.basis, weight, self.bias).to(x.dtype)

    @torch.no_grad()
    def freeze(self, mask: Tensor) -> None:
        """Protect the coefficients where ``mask`` is True at their current values."""
        if mask.shape != self.weight_tilde.shape:
            raise ValueError(f"Mask shape {tuple(mask.shape)} does not match {tuple(self.weight_tilde.shape)}")
        mask = mask.to(device=self.weight_tilde.device, dtype=torch.bool)
        if not mask.any():
            self.coeff_mask = None
            self.frozen_values = None
            return
        self.coeff_mask = mask
        self.frozen_values = self.weight_tilde.detach()[mask].clone()

    @torch.no_grad()
    def restore_frozen(self) -> None:
        """Undo optimizer-side drift of protected coefficients (e.g. decoupled weight decay)."""
        if self.coeff_mask is not None and self.frozen_values is not None:
            self.weight_tilde[self.coeff_mask] = self.frozen_values

    @torch.no_grad()
    def assert_frozen(self) -> None:
        """Raise if any protected coefficient differs from its value when it was frozen."""
        if self.coeff_mask is None or self.frozen_values is None:
            return
        if not torch.equal(self.weight_tilde[self.coeff_mask], self.frozen_values):
            raise RuntimeError("Protected WSR-Tune coefficients changed during training.")

    def to_linear(self) -> nn.Linear:
        """Fold back to a standard ``nn.Linear`` with ``W = W_tilde U^T``."""
        self.assert_frozen()
        weight = (self.weight_tilde.data.float() @ self.basis.float().T).to(self.weight_tilde.dtype)
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, device="meta")
        linear.weight = nn.Parameter(weight, requires_grad=False)
        linear.register_parameter("bias", self.bias)
        return linear


def _split_name(name: str) -> tuple[str, str]:
    parent, _, leaf = name.rpartition(".")
    return parent, leaf


def reparameterize(model: nn.Module, bases: dict[str, Tensor], target_modules: Sequence[str]) -> list[str]:
    """Replace target ``nn.Linear`` layers by :class:`ReparamLinear`.

    Args:
        model: Model modified in place.
        bases: Orthogonal basis per group key (see :func:`basis_group_key`).
        target_modules: Leaf names of the layers to reparameterize.

    Returns:
        Names of the replaced modules.
    """
    targets = find_target_linears(model, target_modules)
    names = list(targets)
    stored: dict[str, Tensor] = {}
    for name in names:
        # Pop so that each original weight can be freed as soon as it is replaced.
        linear = targets.pop(name)
        key = basis_group_key(name)
        if key not in stored:
            stored[key] = bases[key].to(device=linear.weight.device, dtype=linear.weight.dtype)
        parent, leaf = _split_name(name)
        setattr(
            model.get_submodule(parent) if parent else model,
            leaf,
            ReparamLinear(linear, bases[key], stored[key]),
        )
        del linear
    return names


def iter_reparam_modules(model: nn.Module) -> Iterator[tuple[str, ReparamLinear]]:
    """Yield ``(name, module)`` for every reparameterized layer."""
    for name, module in model.named_modules():
        if isinstance(module, ReparamLinear):
            yield name, module


def fold_reparameterized(model: nn.Module) -> int:
    """Replace every :class:`ReparamLinear` by a plain ``nn.Linear`` holding ``W_tilde U^T``.

    Returns:
        Number of layers folded.
    """
    names = [name for name, _ in iter_reparam_modules(model)]
    for name in names:
        parent, leaf = _split_name(name)
        container = model.get_submodule(parent) if parent else model
        module = container.get_submodule(leaf)
        assert isinstance(module, ReparamLinear)
        setattr(container, leaf, module.to_linear())
    return len(names)


def top_fraction_mask(scores: Tensor, fraction: float) -> Tensor:
    """Boolean mask that is True on exactly the top ``fraction`` of entries of ``scores``."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    k = round(fraction * scores.numel())
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    if k > 0:
        mask[torch.topk(scores.flatten(), k, sorted=False).indices] = True
    return mask.view_as(scores)


def quantile_mask(scores: Tensor, fraction: float) -> Tensor:
    """Boolean mask of entries at or above the ``1 - fraction`` quantile; ties are kept.

    Selection rule of the released code, adapted from
    https://github.com/min-seong-kim/WSR-Tune (MIT License). It can select more than
    ``fraction`` of the entries when scores are tied at the threshold.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    if fraction == 0.0:
        return torch.zeros_like(scores, dtype=torch.bool)
    # torch.quantile is limited to 2^24 elements, which 7B-scale layers exceed.
    values = scores.detach().float().cpu().numpy()
    mask = torch.from_numpy(np.asarray(values >= np.quantile(values, 1.0 - fraction)))
    return mask.to(scores.device)


def safety_gradient_importance(
    model: nn.Module,
    batches: Iterable[dict[str, Tensor]],
    accumulate_dtype: torch.dtype | None = torch.float32,
) -> dict[str, Tensor]:
    """Compute ``G_l = sum_x |dL(x)/dW_tilde_l|`` (Eq. 11).

    Absolute gradients are accumulated per batch, so pass single-example batches to
    follow the paper's per-example sum. ``model`` must already be reparameterized, and
    only ``weight_tilde`` parameters need ``requires_grad=True``.

    Args:
        model: Reparameterized model.
        batches: Model inputs with labels. Batches without supervised tokens are skipped.
        accumulate_dtype: Dtype of the running sum, or ``None`` to use the gradient's.
    """
    modules = dict(iter_reparam_modules(model))
    importance: dict[str, Tensor] = {
        name: torch.zeros_like(m.weight_tilde.data, dtype=accumulate_dtype) for name, m in modules.items()
    }
    was_training = model.training
    model.eval()
    n_batches = 0
    for batch in batches:
        # Position 0 is never predicted, so it does not count as supervised.
        if not bool((batch["labels"][:, 1:] != -100).any()):
            continue
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite safety loss; check the safety data and dtype.")
        loss.backward()
        for name, module in modules.items():
            grad = module.weight_tilde.grad
            assert grad is not None, f"No gradient for {name}"
            importance[name] += grad.detach().abs()
        n_batches += 1
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    if n_batches == 0:
        raise ValueError("No safety batch contained supervised response tokens.")
    return importance
