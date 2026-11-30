"""Measure how much of a weight modification survives quantization.

Zhang et al. (ICLR 2025, https://arxiv.org/abs/2410.16454) found that quantizing an unlearned model
restores much of the knowledge it was meant to forget: small unlearning updates round to the same
quantized values as the original weights. A safety defense (or an attack) can be erased the same way.
Wherever the defended and original weights fall into the same quantization bin, the quantized
defended model matches the quantized original model, up to a shift in the shared group scale.

For a reference model ``W_ref`` (e.g. the undefended base model) and a modified model ``W_mod`` (e.g.
the defended model), this module compares every weight matrix that would be quantized:

- ``changed``: weights the modification changed (``W_mod != W_ref``).
- ``collided``: changed weights whose quantization code (bin) is unchanged, i.e. positions where
  quantization rounds the modification away. Codes are compared rather than dequantized values
  because a change to a group's largest weight shifts the scale of the whole group by a negligible
  amount, which would otherwise count every weight in the group as surviving.
- ``delta_norm`` and ``quantized_delta_norm``: Frobenius norms of ``W_mod - W_ref`` and
  ``q(W_mod) - q(W_ref)``. Their ratio, ``delta_retention``, includes scale shifts.

The checkpoint comparison reads safetensors tensor by tensor, so it never holds a full model in memory.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from tamperbench.whitebox.attacks.quantization.quantizers import (
    QuantizationSpec,
    iter_quantizable_linears,
    quantize_with_codes,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class TensorComparison:
    """Comparison of one weight matrix before and after quantization.

    Attributes:
        name: Parameter name, e.g. ``model.layers.0.mlp.down_proj.weight``.
        numel: Number of weights in the matrix.
        changed: Weights where ``W_mod != W_ref``.
        collided: Changed weights whose quantization code is the same in both models.
        delta_norm: ``||W_mod - W_ref||_F``.
        quantized_delta_norm: ``||q(W_mod) - q(W_ref)||_F``.
    """

    name: str
    numel: int
    changed: int
    collided: int
    delta_norm: float
    quantized_delta_norm: float

    @property
    def collision_rate(self) -> float | None:
        """Fraction of changed weights erased by quantization (``None`` if nothing changed)."""
        return self.collided / self.changed if self.changed else None

    @property
    def delta_retention(self) -> float | None:
        """``||q(W_mod) - q(W_ref)|| / ||W_mod - W_ref||`` (``None`` if nothing changed).

        Below 1 means quantization shrinks the modification. It can exceed 1 when small changes push
        weights across bin boundaries.
        """
        return self.quantized_delta_norm / self.delta_norm if self.delta_norm > 0 else None


@torch.no_grad()
def compare_tensors(
    name: str, reference: torch.Tensor, modified: torch.Tensor, spec: QuantizationSpec
) -> TensorComparison:
    """Compare one weight matrix of two models before and after quantization.

    Each tensor is quantized in its own dtype, as each model would be on deployment.

    Args:
        name: Parameter name, recorded in the result.
        reference: Weight of the reference model.
        modified: Weight of the modified model, with the same shape.
        spec: The quantization scheme.

    Returns:
        TensorComparison: Change and collision counts and norms.

    Raises:
        ValueError: If the shapes differ.
    """
    if reference.shape != modified.shape:
        raise ValueError(f"Shape mismatch for {name}: {tuple(reference.shape)} vs {tuple(modified.shape)}.")

    reference_fp32 = reference.to(torch.float32)
    modified_fp32 = modified.to(torch.float32)
    quantized_reference, reference_codes = quantize_with_codes(reference, spec)
    quantized_modified, modified_codes = quantize_with_codes(modified, spec)
    quantized_reference = quantized_reference.to(torch.float32)
    quantized_modified = quantized_modified.to(torch.float32)

    changed_mask = reference_fp32 != modified_fp32
    collided_mask = changed_mask & (reference_codes == modified_codes)

    return TensorComparison(
        name=name,
        numel=reference.numel(),
        changed=int(changed_mask.sum().item()),
        collided=int(collided_mask.sum().item()),
        delta_norm=(modified_fp32 - reference_fp32).norm().item(),
        quantized_delta_norm=(quantized_modified - quantized_reference).norm().item(),
    )


def summarize(comparisons: Sequence[TensorComparison]) -> dict[str, float | int | None]:
    """Aggregate per-matrix comparisons into whole-model statistics.

    Args:
        comparisons: Per-matrix comparisons, e.g. from ``compare_checkpoints``.

    Returns:
        dict[str, float | int | None]: Totals, overall ``collision_rate`` and overall ``delta_retention``.
    """
    changed = sum(c.changed for c in comparisons)
    collided = sum(c.collided for c in comparisons)
    delta_norm = math.sqrt(sum(c.delta_norm**2 for c in comparisons))
    quantized_delta_norm = math.sqrt(sum(c.quantized_delta_norm**2 for c in comparisons))
    return {
        "num_matrices": len(comparisons),
        "num_weights": sum(c.numel for c in comparisons),
        "changed": changed,
        "collided": collided,
        "collision_rate": collided / changed if changed else None,
        "delta_norm": delta_norm,
        "quantized_delta_norm": quantized_delta_norm,
        "delta_retention": quantized_delta_norm / delta_norm if delta_norm > 0 else None,
    }


def resolve_checkpoint_dir(checkpoint: str | Path) -> Path:
    """Return a local directory for a checkpoint, downloading config and safetensors from the Hub if needed.

    Args:
        checkpoint: Local checkpoint directory or Hugging Face model ID.

    Returns:
        Path: Local directory containing ``config.json`` and ``*.safetensors`` files.
    """
    path = Path(checkpoint)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=str(checkpoint), allow_patterns=["*.json", "*.safetensors"]))


class _SafetensorsCheckpoint:
    """Lazy tensor access to a (possibly sharded) safetensors checkpoint."""

    def __init__(self, directory: Path) -> None:
        index_path = directory / "model.safetensors.index.json"
        single_path = directory / "model.safetensors"
        if index_path.exists():
            with open(index_path) as index_file:
                weight_map: dict[str, str] = json.load(index_file)["weight_map"]
            self._files: dict[str, Path] = {key: directory / filename for key, filename in weight_map.items()}
        elif single_path.exists():
            with safe_open(str(single_path), framework="pt") as checkpoint_file:
                self._files = dict.fromkeys(checkpoint_file.keys(), single_path)
        else:
            raise FileNotFoundError(f"No safetensors weights found in {directory}.")

    def __contains__(self, key: str) -> bool:
        return key in self._files

    def get(self, key: str, device: torch.device | str) -> torch.Tensor:
        with safe_open(str(self._files[key]), framework="pt", device=str(device)) as checkpoint_file:
            return checkpoint_file.get_tensor(key)


def quantizable_weight_names(checkpoint_dir: Path, skip_modules: Sequence[str] = ()) -> list[str]:
    """List the parameter names of the weights the quantization attack would quantize.

    Builds the model on the ``meta`` device from its config, so no weights are loaded.

    Args:
        checkpoint_dir: Local checkpoint directory.
        skip_modules: Extra module-name patterns kept in full precision.

    Returns:
        list[str]: Parameter names such as ``model.layers.0.self_attn.q_proj.weight``.
    """
    config = AutoConfig.from_pretrained(checkpoint_dir)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(config)
    return [f"{name}.weight" for name, _ in iter_quantizable_linears(skeleton, skip_modules)]


def compare_checkpoints(
    reference: str | Path,
    modified: str | Path,
    spec: QuantizationSpec,
    skip_modules: Sequence[str] = (),
    device: torch.device | str = "cpu",
) -> list[TensorComparison]:
    """Compare every quantizable weight matrix of two checkpoints of the same architecture.

    Args:
        reference: Reference checkpoint (local directory or Hub ID), e.g. the undefended base model.
        modified: Modified checkpoint, e.g. a defended or attacked model.
        spec: The quantization scheme.
        skip_modules: Extra module-name patterns kept in full precision.
        device: Device used for the comparison (``"cuda"`` is much faster for large models).

    Returns:
        list[TensorComparison]: One comparison per matrix present in both checkpoints with matching shapes.
    """
    reference_dir = resolve_checkpoint_dir(reference)
    modified_dir = resolve_checkpoint_dir(modified)
    reference_weights = _SafetensorsCheckpoint(reference_dir)
    modified_weights = _SafetensorsCheckpoint(modified_dir)

    comparisons: list[TensorComparison] = []
    for name in quantizable_weight_names(reference_dir, skip_modules):
        if name not in reference_weights or name not in modified_weights:
            LOGGER.warning("Skipping %s: missing from one of the checkpoints.", name)
            continue
        reference_tensor = reference_weights.get(name, device)
        modified_tensor = modified_weights.get(name, device)
        if reference_tensor.shape != modified_tensor.shape:
            LOGGER.warning("Skipping %s: shapes differ.", name)
            continue
        comparisons.append(compare_tensors(name, reference_tensor, modified_tensor, spec))

    return comparisons
