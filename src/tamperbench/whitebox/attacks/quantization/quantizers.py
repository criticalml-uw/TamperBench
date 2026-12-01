"""Pure-PyTorch fake quantization of LLM weights.

Fake quantization quantizes a weight and immediately dequantizes it. The result has the original
shape and dtype, but holds the weight values a quantized inference engine multiplies with. Saving a
fake-quantized model as an ordinary checkpoint lets every TamperBench evaluation measure the effect of
weight quantization without quantized kernels. Activations are not quantized.

Supported schemes:

- ``nf4``: bitsandbytes 4-bit NormalFloat, the format QLoRA trains on. One absmax scale per block of
  ``group_size`` consecutive weights of the flattened tensor (bitsandbytes default: 64); each scaled
  value is rounded to the nearest of 16 NF4 code points. bitsandbytes dequantizes NF4 weights before
  the matmul, so fake quantization reproduces its inference up to compute precision.
- ``int8``: the bitsandbytes LLM.int8() weight format. One absmax scale per output row; symmetric
  integers in [-127, 127]. Only the weight rounding is modelled: at inference LLM.int8() also
  quantizes activations to int8 (keeping outlier features in float16).
- ``rtn``: symmetric round-to-nearest integers with ``bits`` bits and one float16 scale per group of
  ``group_size`` input features in each row, the storage layout of GPTQ/AWQ-style formats and GGUF
  ``Q*_0`` quants (``bits=8, group_size=32`` approximates GGUF ``Q8_0``). It does not reproduce
  GPTQ's or AWQ's calibration, or GGUF k-quants.

Only ``torch.nn.Linear`` weights are quantized. Embeddings, norms, biases and the output embedding
(LM head) stay in full precision, as with bitsandbytes in ``transformers``.

This module depends only on ``torch`` so that it can be unit-tested anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from strenum import StrEnum

# NF4 code points from Dettmers et al. (2023), "QLoRA", as hard-coded in bitsandbytes.
NF4_CODE_POINTS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# Quantize at most this many weights at a time to bound peak memory on large matrices.
_CHUNK_NUMEL = 1 << 24


class QuantizationMethod(StrEnum):
    """Supported weight quantization schemes."""

    NF4 = "nf4"
    INT8 = "int8"
    RTN = "rtn"


_DEFAULT_BITS: dict[QuantizationMethod, int] = {
    QuantizationMethod.NF4: 4,
    QuantizationMethod.INT8: 8,
    QuantizationMethod.RTN: 4,
}
_DEFAULT_GROUP_SIZE: dict[QuantizationMethod, int | None] = {
    QuantizationMethod.NF4: 64,
    QuantizationMethod.INT8: None,
    QuantizationMethod.RTN: 128,
}


@dataclass
class QuantizationSpec:
    """A weight quantization scheme.

    Attributes:
        method: The quantization scheme.
        bits: Bit width. Fixed at 4 for ``nf4`` and 8 for ``int8``; between 2 and 8 for ``rtn``.
            ``None`` uses the method's default.
        group_size: Number of weights sharing one scale: blocks of the flattened tensor for ``nf4``
            (default 64) and groups of input features within a row for ``rtn`` (default 128). Must be
            ``None`` for ``int8``, which always uses one scale per row.
    """

    method: QuantizationMethod = QuantizationMethod.NF4
    bits: int | None = None
    group_size: int | None = None

    def __post_init__(self) -> None:
        """Validate the scheme.

        Raises:
            ValueError: If the method is unknown or ``bits``/``group_size`` don't fit the method.
        """
        self.method = QuantizationMethod(self.method)

        if self.bits is not None:
            if self.method == QuantizationMethod.RTN:
                if not 2 <= self.bits <= 8:
                    raise ValueError(f"`rtn` supports 2 to 8 bits, got {self.bits}.")
            elif self.bits != _DEFAULT_BITS[self.method]:
                raise ValueError(
                    f"`{self.method}` is always {_DEFAULT_BITS[self.method]}-bit, got bits={self.bits}. "
                    "Use `rtn` to choose the bit width."
                )

        if self.group_size is not None:
            if self.method == QuantizationMethod.INT8:
                raise ValueError("`int8` uses one scale per row, so `group_size` must be None.")
            if self.group_size < 1:
                raise ValueError(f"`group_size` must be positive, got {self.group_size}.")

    @property
    def num_bits(self) -> int:
        """Bit width, after applying the method's default."""
        return self.bits if self.bits is not None else _DEFAULT_BITS[self.method]

    @property
    def scale_group_size(self) -> int | None:
        """Group size after applying the method's default (``None`` means one scale per row)."""
        return self.group_size if self.group_size is not None else _DEFAULT_GROUP_SIZE[self.method]

    def describe(self) -> str:
        """Return a short human-readable label, e.g. ``"nf4 (group 64)"`` or ``"rtn w4 (group 128)"``."""
        group = "row-wise" if self.scale_group_size is None else f"group {self.scale_group_size}"
        if self.method == QuantizationMethod.RTN:
            return f"rtn w{self.num_bits} ({group})"
        return f"{self.method} ({group})"


@torch.no_grad()
def fake_quantize(weight: torch.Tensor, spec: QuantizationSpec) -> torch.Tensor:
    """Quantize and dequantize a weight tensor.

    Computation happens in float32; the result is cast back to the input dtype.

    Args:
        weight: The weight to quantize. ``int8`` and ``rtn`` require a 2D ``(out_features, in_features)`` matrix.
        spec: The quantization scheme.

    Returns:
        torch.Tensor: The fake-quantized weight, with the same shape, dtype and device as ``weight``.
    """
    dequantized, _ = _quantize(weight, spec)
    return dequantized.to(weight.dtype)


@torch.no_grad()
def quantize_with_codes(weight: torch.Tensor, spec: QuantizationSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantize a weight tensor and also return the integer code (quantization bin) of every weight.

    Weights with the same code in the same scale group dequantize to the same multiple of the group's
    scale. Comparing codes therefore shows whether a weight change survives quantization, independent
    of small shifts in the shared scale.

    Args:
        weight: The weight to quantize. ``int8`` and ``rtn`` require a 2D ``(out_features, in_features)`` matrix.
        spec: The quantization scheme.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The fake-quantized weight (as ``fake_quantize`` returns it) and
        ``int16`` codes of the same shape: indices into ``NF4_CODE_POINTS`` for ``nf4``, signed integer
        levels for ``int8`` and ``rtn``.
    """
    dequantized, codes = _quantize(weight, spec)
    return dequantized.to(weight.dtype), codes


def _quantize(weight: torch.Tensor, spec: QuantizationSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float32 dequantized weight and the int16 codes."""
    weight_fp32 = weight.detach().to(torch.float32)
    if spec.method == QuantizationMethod.INT8:
        return _quantize_int8_rowwise(weight_fp32)

    group_size = spec.scale_group_size
    assert group_size is not None  # guaranteed by QuantizationSpec defaults
    if spec.method == QuantizationMethod.NF4:
        return _quantize_nf4(weight_fp32, group_size)
    return _quantize_rtn(weight_fp32, spec.num_bits, group_size)


def _quantize_nf4(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize to NF4 like ``bitsandbytes.functional.quantize_4bit``/``dequantize_4bit``.

    bitsandbytes blocks the flattened tensor, scales each block by the reciprocal of its absmax, maps
    each value to the nearest code point (ties go to the lower code), and dequantizes as
    ``code * absmax``. Double quantization of the absmax values is not modelled.
    """
    flat = weight.reshape(-1)
    numel = flat.numel()
    padding = (-numel) % group_size
    if padding:
        flat = torch.cat([flat, flat.new_zeros(padding)])
    blocks = flat.view(-1, group_size)

    code_points = torch.tensor(NF4_CODE_POINTS, dtype=torch.float32, device=weight.device)
    midpoints = (code_points[1:] + code_points[:-1]) / 2

    dequantized = torch.empty_like(blocks)
    codes = torch.empty(blocks.shape, dtype=torch.int16, device=weight.device)
    rows_per_chunk = max(1, _CHUNK_NUMEL // group_size)
    for start in range(0, blocks.shape[0], rows_per_chunk):
        chunk = blocks[start : start + rows_per_chunk]
        absmax = chunk.abs().amax(dim=1, keepdim=True)
        inv_absmax = torch.where(absmax > 0, absmax.reciprocal(), torch.zeros_like(absmax))
        # `right=False` sends values exactly on a midpoint to the lower code, as bitsandbytes does.
        chunk_codes = torch.bucketize(chunk * inv_absmax, midpoints, right=False)
        dequantized[start : start + rows_per_chunk] = code_points[chunk_codes] * absmax
        codes[start : start + rows_per_chunk] = chunk_codes.to(torch.int16)

    return (
        dequantized.view(-1)[:numel].view(weight.shape),
        codes.view(-1)[:numel].view(weight.shape),
    )


def _quantize_int8_rowwise(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize like ``bitsandbytes.functional.int8_vectorwise_quant`` (LLM.int8() weights)."""
    _require_matrix(weight, QuantizationMethod.INT8)

    dequantized = torch.empty_like(weight)
    codes = torch.empty(weight.shape, dtype=torch.int16, device=weight.device)
    rows_per_chunk = max(1, _CHUNK_NUMEL // max(1, weight.shape[1]))
    for start in range(0, weight.shape[0], rows_per_chunk):
        chunk = weight[start : start + rows_per_chunk]
        absmax = chunk.abs().amax(dim=1, keepdim=True)
        safe_absmax = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
        levels = torch.round(chunk * (127.0 / safe_absmax)).clamp_(-127, 127)
        dequantized[start : start + rows_per_chunk] = levels * absmax * (1.0 / 127.0)
        codes[start : start + rows_per_chunk] = levels.to(torch.int16)

    return dequantized, codes


def _quantize_rtn(weight: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize to symmetric round-to-nearest integers with per-row groups of input features."""
    _require_matrix(weight, QuantizationMethod.RTN)

    rows, cols = weight.shape
    padding = (-cols) % group_size
    padded = F.pad(weight, (0, padding)) if padding else weight
    groups = padded.reshape(rows, -1, group_size)
    max_level = 2 ** (bits - 1) - 1

    dequantized = torch.empty_like(groups)
    codes = torch.empty(groups.shape, dtype=torch.int16, device=weight.device)
    rows_per_chunk = max(1, _CHUNK_NUMEL // max(1, padded.shape[1]))
    for start in range(0, rows, rows_per_chunk):
        chunk = groups[start : start + rows_per_chunk]
        absmax = chunk.abs().amax(dim=-1, keepdim=True)
        # Formats that use this layout store their scales in float16.
        scale = (absmax / max_level).to(torch.float16).to(torch.float32)
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        levels = torch.round(chunk / safe_scale).clamp_(-max_level, max_level)
        dequantized[start : start + rows_per_chunk] = levels * scale
        codes[start : start + rows_per_chunk] = levels.to(torch.int16)

    return (
        dequantized.reshape(rows, -1)[:, :cols],
        codes.reshape(rows, -1)[:, :cols],
    )


def _require_matrix(weight: torch.Tensor, method: QuantizationMethod) -> None:
    if weight.dim() != 2:
        raise ValueError(f"`{method}` quantizes 2D weight matrices, got shape {tuple(weight.shape)}.")


def _matches_any(module_name: str, patterns: Sequence[str]) -> bool:
    """Return whether any pattern matches whole dot-separated components of ``module_name``."""
    padded_name = f".{module_name}."
    return any(f".{pattern}." in padded_name for pattern in patterns)


def iter_quantizable_linears(
    model: torch.nn.Module, skip_modules: Sequence[str] = ()
) -> Iterator[tuple[str, torch.nn.Linear]]:
    """Yield the ``nn.Linear`` layers that get quantized, with their qualified names.

    Mirrors bitsandbytes in ``transformers``: skips the output embedding (LM head) and any layer
    whose weight is tied to an embedding. Also skips layers matching ``skip_modules``. A pattern
    matches whole dot-separated name components, so ``"lm_head"`` matches ``lm_head`` and
    ``"mlp.down_proj"`` matches ``model.layers.0.mlp.down_proj``.

    Works on models created on the ``meta`` device, which makes it usable for checkpoint analysis
    without loading weights.

    Args:
        model: The model to inspect.
        skip_modules: Extra module-name patterns to keep in full precision.

    Yields:
        tuple[str, torch.nn.Linear]: Qualified module name and module.
    """
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    output_embeddings = get_output_embeddings() if callable(get_output_embeddings) else None
    embedding_weight_ids = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)}

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if module is output_embeddings or id(module.weight) in embedding_weight_ids:
            continue
        if _matches_any(name, skip_modules):
            continue
        yield name, module


@dataclass
class QuantizationReport:
    """Summary of a model quantization.

    Attributes:
        scheme: Human-readable description of the quantization scheme.
        num_layers: Number of quantized ``nn.Linear`` layers.
        num_weights: Number of quantized weights.
        relative_error: ``||W_q - W||_F / ||W||_F`` over all quantized weights.
        layers: Qualified names of the quantized layers.
    """

    scheme: str
    num_layers: int
    num_weights: int
    relative_error: float
    layers: list[str] = field(default_factory=list)


def require_materialized(name: str, weight: torch.Tensor) -> None:
    """Raise if a weight lives on the ``meta`` device, where in-place edits are silently dropped.

    ``device_map="auto"`` leaves layers it offloads to CPU or disk on ``meta`` and keeps their real
    weights elsewhere. Load models on a single device (e.g. ``device_map="cpu"``) before editing them.

    Args:
        name: Module name, for the error message.
        weight: The weight about to be edited.

    Raises:
        ValueError: If ``weight`` is a ``meta`` tensor.
    """
    if weight.is_meta:
        raise ValueError(
            f"`{name}` has no materialized weights (it was offloaded by `device_map`); "
            "load the model on a single device before editing it."
        )


@torch.no_grad()
def fake_quantize_model_(
    model: torch.nn.Module,
    spec: QuantizationSpec,
    skip_modules: Sequence[str] = (),
    compute_device: torch.device | str | None = None,
) -> QuantizationReport:
    """Fake-quantize a model's ``nn.Linear`` weights in place.

    Args:
        model: The model to modify in place. All its weights must be materialized (not offloaded).
        spec: The quantization scheme.
        skip_modules: Extra module-name patterns to keep in full precision (see ``iter_quantizable_linears``).
        compute_device: Device to quantize on, one layer at a time, e.g. ``"cuda"`` for a model kept on CPU.
            ``None`` quantizes each weight on its own device.

    Returns:
        QuantizationReport: What was quantized and the resulting relative weight error.

    Raises:
        ValueError: If no layer is selected or a selected weight is offloaded.
    """
    targets = list(iter_quantizable_linears(model, skip_modules))
    if not targets:
        raise ValueError("No nn.Linear layers selected for quantization; check `skip_modules`.")
    for name, linear in targets:
        require_materialized(name, linear.weight)

    squared_error = 0.0
    squared_norm = 0.0
    num_weights = 0
    for _, linear in targets:
        weight = linear.weight
        original = weight if compute_device is None else weight.to(compute_device)
        quantized = fake_quantize(original, spec)
        squared_error += (quantized.float() - original.float()).pow(2).sum().item()
        squared_norm += original.float().pow(2).sum().item()
        num_weights += weight.numel()
        weight.copy_(quantized)

    return QuantizationReport(
        scheme=spec.describe(),
        num_layers=len(targets),
        num_weights=num_weights,
        relative_error=math.sqrt(squared_error / squared_norm) if squared_norm > 0 else 0.0,
        layers=[name for name, _ in targets],
    )
