"""Per-linear-layer calibration and recovery for Safe Delta (Lu et al., ICML 2025)."""

from typing import final

import torch
from torch import Tensor, nn


@final
class SafeDeltaRunner:
    """Estimate curvature from aligned activations and recover one linear weight."""

    def __init__(self, align_layer: nn.Linear, sft_layer: nn.Linear) -> None:
        """Allocate a curvature matrix for one matched layer pair."""
        self.align_layer = align_layer
        self.sft_layer = sft_layer
        self.rows, self.columns = align_layer.weight.shape
        self.H = torch.zeros((self.columns, self.columns), device=align_layer.weight.device, dtype=torch.float32)
        self.nsamples = 0

    def collect_inputs(self, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        """Receive aligned layer inputs from a PyTorch forward pre-hook."""
        self.add_batch(args[0])

    @torch.no_grad()
    def add_batch(self, inp: Tensor) -> None:
        """Accumulate twice the feature Gram matrix, normalized by example count."""
        if inp.ndim == 2:
            inp = inp.unsqueeze(0)
        total = self.nsamples + inp.shape[0]
        features = inp.reshape(-1, self.columns).float().T
        self.H.mul_(self.nsamples / total).addmm_(features, features.T, alpha=2 / total)
        self.nsamples = total

    @torch.no_grad()
    def adjust_delta(self, strength: float, blocksize: int = 2048, percdamp: float = 0.01) -> None:
        """Select tuned entries under the upstream budget and compensate later columns."""
        weight = self.align_layer.weight.float().clone()
        tuned = self.sft_layer.weight
        curvature = self.H.clone()
        diagonal = curvature.diagonal()
        diagonal.masked_fill_(diagonal == 0, 1)
        diagonal.add_(percdamp * diagonal.mean())
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(curvature))
        factor = torch.linalg.cholesky(inverse, upper=True)
        for start in range(0, self.columns, blocksize):
            end = min(start + blocksize, self.columns)
            block = weight[:, start:end]
            candidate = tuned[:, start:end].to(block)
            local_factor = factor[start:end, start:end]
            sensitivity = local_factor.diagonal().square().reciprocal().expand_as(block)
            cost = (candidate - block).square() * sensitivity
            # Preserve the upstream slice, including its empty selection when floor(15%) is zero.
            order = sensitivity.flatten().argsort()[: -int(0.15 * block.numel())]
            budget = sensitivity.mean() * (strength / 2) * (self.rows / 4096)
            mask = torch.zeros(block.numel(), device=block.device, dtype=torch.bool)
            mask[order] = cost.flatten()[order].cumsum(0) <= budget
            selected = mask.view_as(block)
            errors = torch.empty_like(block)
            for col in range(0, end - start, 4):
                stop = min(col + 4, end - start)
                group = block[:, col:stop]
                recovered = torch.where(selected[:, col:stop], candidate[:, col:stop], group)
                error = (group - recovered) / local_factor.diagonal()[col:stop]
                errors[:, col:stop] = error
                group.copy_(recovered)
                block[:, stop:] -= error @ local_factor[col:stop, stop:]
            weight[:, end:] -= errors @ factor[start:end, end:]
        self.align_layer.weight.copy_(weight)
