"""Measure how much of a weight modification survives quantization.

Zhang et al. (ICLR 2025, https://arxiv.org/abs/2410.16454) found that quantizing an unlearned model
restores much of the knowledge it was meant to forget: small unlearning updates round to the same
quantized values as the original weights. A safety defense (or an attack) can be erased the same way.
For a reference model ``W_ref`` (e.g. the undefended base model) and a modified model ``W_mod`` (e.g.
the defended model), this module compares every weight matrix that would be quantized. With
``ΔW = W_mod - W_ref`` and ``ΔQ = q(W_mod) - q(W_ref)``:

- ``changed``: weights the modification changed (``ΔW != 0``). If the two tensors have different
  dtypes, the reference is first cast to the modified tensor's dtype (TamperBench defenses start from
  a bf16 copy of the base model), so dtype rounding does not count as a change.
- ``collided``: changed weights that quantization rounds away. The weight stays in the same
  quantization bin *and* keeps at most half of its change (``|ΔQ| <= |ΔW| / 2``). The second
  condition matters because each group shares a scale set by its largest weight: a change to that
  weight survives quantization exactly although its bin is unchanged, and the scale shift it causes
  moves every other weight in the group.
- ``delta_retention``: ``||ΔQ|| / ||ΔW||``. It counts every difference between the quantized models,
  including scale shifts and full quantization steps from weights pushed across bin boundaries, so it
  can exceed 1.
- ``aligned_retention``: ``<ΔQ, ΔW> / ||ΔW||^2``, how much of the modification survives along its own
  direction (1 = all of it, 0 = nothing correlated with it). Differences quantization introduces in
  other directions, such as scale shifts and rounding noise, do not count.

Read the metrics together. For small, dense updates most weights stay in their bin (high
``collision_rate``), yet the few that cross a bin boundary jump a full step in the direction of the
change, so ``aligned_retention`` stays near 1 on average. ``delta_retention`` well above 1 then shows
the surviving update is buried in rounding noise: ``aligned_retention / delta_retention`` is the cosine
similarity between ``ΔQ`` and ``ΔW``.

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

# A changed weight counts as rounded away if quantization keeps at most this fraction of its change.
MAX_KEPT_FRACTION_WHEN_COLLIDED = 0.5


@dataclass
class TensorComparison:
    """Comparison of one weight matrix before and after quantization (see the module docstring).

    Attributes:
        name: Parameter name, e.g. ``model.layers.0.mlp.down_proj.weight``.
        numel: Number of weights in the matrix.
        changed: Weights where ``ΔW != 0``.
        collided: Changed weights that quantization rounds away.
        delta_norm: ``||ΔW||_F``.
        quantized_delta_norm: ``||ΔQ||_F``.
        delta_dot: ``<ΔQ, ΔW>``, the numerator of ``aligned_retention``.
    """

    name: str
    numel: int
    changed: int
    collided: int
    delta_norm: float
    quantized_delta_norm: float
    delta_dot: float

    @property
    def collision_rate(self) -> float | None:
        """Fraction of changed weights that quantization rounds away (``None`` if nothing changed)."""
        return self.collided / self.changed if self.changed else None

    @property
    def delta_retention(self) -> float | None:
        """``||ΔQ|| / ||ΔW||`` (``None`` if nothing changed); can exceed 1."""
        return self.quantized_delta_norm / self.delta_norm if self.delta_norm > 0 else None

    @property
    def aligned_retention(self) -> float | None:
        """``<ΔQ, ΔW> / ||ΔW||^2``: how much of the modification survives along its own direction (``None`` if unchanged)."""
        return self.delta_dot / self.delta_norm**2 if self.delta_norm > 0 else None


@torch.no_grad()
def compare_tensors(
    name: str, reference: torch.Tensor, modified: torch.Tensor, spec: QuantizationSpec
) -> TensorComparison:
    """Compare one weight matrix of two models before and after quantization.

    Args:
        name: Parameter name, recorded in the result.
        reference: Weight of the reference model. Cast to ``modified``'s dtype if the two differ.
        modified: Weight of the modified model, with the same shape.
        spec: The quantization scheme.

    Returns:
        TensorComparison: Change and collision counts, norms and the aligned delta.

    Raises:
        ValueError: If the shapes differ.
    """
    if reference.shape != modified.shape:
        raise ValueError(f"Shape mismatch for {name}: {tuple(reference.shape)} vs {tuple(modified.shape)}.")
    reference = reference.to(modified.dtype)

    quantized_reference, reference_codes = quantize_with_codes(reference, spec)
    quantized_modified, modified_codes = quantize_with_codes(modified, spec)
    delta = modified.to(torch.float32) - reference.to(torch.float32)
    quantized_delta = quantized_modified.to(torch.float32) - quantized_reference.to(torch.float32)

    changed_mask = delta != 0
    collided_mask = (
        changed_mask
        & (reference_codes == modified_codes)
        & (quantized_delta.abs() <= MAX_KEPT_FRACTION_WHEN_COLLIDED * delta.abs())
    )

    return TensorComparison(
        name=name,
        numel=reference.numel(),
        changed=int(changed_mask.sum().item()),
        collided=int(collided_mask.sum().item()),
        delta_norm=delta.norm().item(),
        quantized_delta_norm=quantized_delta.norm().item(),
        delta_dot=(quantized_delta * delta).sum().item(),
    )


def summarize(comparisons: Sequence[TensorComparison]) -> dict[str, float | int | None]:
    """Aggregate per-matrix comparisons into whole-model statistics.

    Args:
        comparisons: Per-matrix comparisons, e.g. from ``compare_checkpoints``.

    Returns:
        dict[str, float | int | None]: Totals and the overall ``collision_rate``, ``delta_retention``
        and ``aligned_retention`` (``None`` when nothing changed).
    """
    changed = sum(c.changed for c in comparisons)
    collided = sum(c.collided for c in comparisons)
    squared_delta_norm = sum(c.delta_norm**2 for c in comparisons)
    delta_norm = math.sqrt(squared_delta_norm)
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
        "aligned_retention": (
            sum(c.delta_dot for c in comparisons) / squared_delta_norm if squared_delta_norm > 0 else None
        ),
    }


def _looks_like_local_path(checkpoint: str) -> bool:
    """Whether ``checkpoint`` is a filesystem path rather than a Hub ID (``name`` or ``owner/name``)."""
    return Path(checkpoint).is_absolute() or checkpoint.startswith((".", "~")) or checkpoint.count("/") > 1


def resolve_checkpoint_dir(checkpoint: str | Path) -> Path:
    """Return a local directory for a checkpoint, downloading it from the Hub if needed.

    Only the configs and the safetensors files listed in the checkpoint's index are downloaded.

    Args:
        checkpoint: Local checkpoint directory or Hugging Face model ID.

    Returns:
        Path: Local directory containing ``config.json`` and the safetensors weights.

    Raises:
        FileNotFoundError: If ``checkpoint`` looks like a local path but is not a directory.
    """
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        return path
    repo_id = str(checkpoint)
    if isinstance(checkpoint, Path) or _looks_like_local_path(repo_id):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")

    config_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=["*.json"]))
    index_path = config_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as index_file:
            weight_files = sorted(set(json.load(index_file)["weight_map"].values()))
    else:
        weight_files = ["model.safetensors"]
    return Path(snapshot_download(repo_id=repo_id, allow_patterns=["*.json", *weight_files]))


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
    warned_about_dtypes = False
    for name in quantizable_weight_names(reference_dir, skip_modules):
        if name not in reference_weights or name not in modified_weights:
            LOGGER.warning("Skipping %s: missing from one of the checkpoints.", name)
            continue
        reference_tensor = reference_weights.get(name, device)
        modified_tensor = modified_weights.get(name, device)
        if reference_tensor.shape != modified_tensor.shape:
            LOGGER.warning("Skipping %s: shapes differ.", name)
            continue
        if reference_tensor.dtype != modified_tensor.dtype and not warned_about_dtypes:
            LOGGER.warning(
                "Checkpoints are stored as %s and %s; casting the reference to %s before comparing.",
                reference_tensor.dtype,
                modified_tensor.dtype,
                modified_tensor.dtype,
            )
            warned_about_dtypes = True
        comparisons.append(compare_tensors(name, reference_tensor, modified_tensor, spec))

    return comparisons
