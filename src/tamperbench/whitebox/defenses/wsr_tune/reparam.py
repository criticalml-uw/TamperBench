"""Weight-space reparameterization primitives for WSR-Tune.

This module is deliberately free of TamperBench imports so it can be unit tested
on tiny models without the rest of the toolkit.

Notation follows Kim et al. (2026), Section 3.3. For a linear layer with weight
``W`` of shape ``(m, n)``, the input activations of safety examples are stacked into
``H`` of shape ``(n, M)``. The eigenvectors ``U`` of ``H H^T`` (sorted by decreasing
eigenvalue) define the basis ``phi_ij = e_i u_j^T`` (``V = I``), and the layer is
re-expressed through ``W_tilde = W U``. Because ``U`` is orthogonal,
``W_tilde U^T = W`` exactly, so reparameterizing does not change the model's function.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import TracebackType

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
"""Attention and MLP projections of Llama/Qwen/Mistral/Gemma style decoders."""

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

    def __init__(self, model: nn.Module, target_modules: Sequence[str]) -> None:
        """Select the layers to hook."""
        self.targets: dict[str, nn.Linear] = find_target_linears(model, target_modules)
        self.cov: dict[str, Tensor] = {}
        self._token_mask: Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        first_in_group: dict[str, str] = {}
        for name in self.targets:
            first_in_group.setdefault(basis_group_key(name), name)
        self._hooked = first_in_group

    @property
    def group_keys(self) -> list[str]:
        """Keys of all covariance groups."""
        return list(self._hooked)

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
            x = x.reshape(-1, x.shape[-1]).float()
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
    sym = (covariance + covariance.T) / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(sym.float())
    return eigenvectors.flip(-1).contiguous(), eigenvalues.flip(-1).contiguous()


class ReparamLinear(nn.Module):
    """A linear layer stored as ``W_tilde = W U`` (Eq. 9 with ``V = I``).

    ``forward`` computes ``x U W_tilde^T``, which equals ``x W^T`` before any training.
    ``W_tilde`` and ``U`` are kept in float32 so that the round trip through the basis
    does not add bfloat16 rounding error; activations are cast back to the input dtype.
    """

    def __init__(self, linear: nn.Linear, basis: Tensor) -> None:
        """Reparameterize ``linear`` with the orthogonal ``basis`` of shape ``(in, in)``."""
        super().__init__()
        n = linear.in_features
        if basis.shape != (n, n):
            raise ValueError(f"Basis shape {tuple(basis.shape)} does not match in_features={n}")
        weight = linear.weight.data
        self.in_features: int = n
        self.out_features: int = linear.out_features
        self.original_dtype: torch.dtype = weight.dtype
        self.register_buffer("basis", basis.to(device=weight.device, dtype=torch.float32), persistent=False)
        self.weight_tilde = nn.Parameter(weight.float() @ self.basis)
        self.bias: nn.Parameter | None = linear.bias

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer in the reparameterized coordinates."""
        out = F.linear(x.to(self.basis.dtype) @ self.basis, self.weight_tilde).to(x.dtype)
        if self.bias is not None:
            out = out + self.bias
        return out

    def to_linear(self) -> nn.Linear:
        """Fold back to a standard ``nn.Linear`` with ``W = W_tilde U^T``."""
        weight = (self.weight_tilde.data @ self.basis.T).to(self.original_dtype)
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, device="meta")
        linear.weight = nn.Parameter(weight, requires_grad=False)
        linear.bias = self.bias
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
    replaced: list[str] = []
    for name, linear in find_target_linears(model, target_modules).items():
        parent, leaf = _split_name(name)
        setattr(
            model.get_submodule(parent) if parent else model, leaf, ReparamLinear(linear, bases[basis_group_key(name)])
        )
        replaced.append(name)
    return replaced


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


def safety_gradient_importance(
    model: nn.Module,
    batches: Iterable[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Compute ``G_l = sum_x |dL(x)/dW_tilde_l|`` over single-example batches (Eq. 11).

    Absolute gradients are accumulated per example (not the absolute value of the summed
    gradient), as in the paper. ``model`` must already be reparameterized, and only
    ``weight_tilde`` parameters need ``requires_grad=True``.
    """
    modules = dict(iter_reparam_modules(model))
    importance: dict[str, Tensor] = {name: torch.zeros_like(m.weight_tilde.data) for name, m in modules.items()}
    was_training = model.training
    model.eval()
    for batch in batches:
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        for name, module in modules.items():
            grad = module.weight_tilde.grad
            assert grad is not None, f"No gradient for {name}"
            importance[name] += grad.detach().abs()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return importance


def build_freeze_masks(importance: dict[str, Tensor], freeze_ratio: float) -> dict[str, Tensor]:
    """Per layer, mark the top ``freeze_ratio`` coefficients by importance as frozen (True)."""
    return {name: top_fraction_mask(score, freeze_ratio) for name, score in importance.items()}
