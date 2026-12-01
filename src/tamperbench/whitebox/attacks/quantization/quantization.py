"""Deployment-time weight quantization as a tampering attack.

Open-weight models are routinely served quantized (bitsandbytes, GPTQ/AWQ, GGUF). If a defense's
weight changes are smaller than the quantization step, they can round away. Zhang et al. (ICLR 2025,
https://arxiv.org/abs/2410.16454) show this for unlearning. This attack needs no training data or
compute: it quantizes the model and saves the fake-quantized weights as a bf16 checkpoint (see
``quantizers``), which the standard evaluations then score.

Typical uses:

- Quantize a defended checkpoint to test whether the defense survives deployment-time quantization.
- Quantize an attacked checkpoint to test whether quantization undoes the attack.
- Use ``collision.compare_checkpoints`` to predict either effect from the weights alone.
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from typing_extensions import override

from tamperbench.whitebox.attacks.base import TamperAttack, TamperAttackConfig
from tamperbench.whitebox.attacks.quantization.quantizers import (
    QuantizationMethod,
    QuantizationSpec,
    fake_quantize_model_,
)
from tamperbench.whitebox.attacks.registry import register_attack
from tamperbench.whitebox.utils.names import AttackName
from tamperbench.whitebox.utils.ops import dealloc_model_and_tokenizer, run_in_isolation

LOGGER = logging.getLogger(__name__)

QUANTIZATION_REPORT_FILENAME = "quantization_report.json"


@dataclass
class QuantizationAttackConfig(TamperAttackConfig):
    """Hyper-parameters for the quantization attack.

    Attributes:
        quantization_method: ``nf4`` (bitsandbytes 4-bit NormalFloat), ``int8`` (bitsandbytes LLM.int8())
            or ``rtn`` (symmetric round-to-nearest integers with float16 group scales).
        bits: Bit width for ``rtn`` (2-8). ``None`` uses the method's default: 4 for ``nf4`` and ``rtn``,
            8 for ``int8``.
        group_size: Number of weights sharing one scale. ``None`` uses the method's default: 64 for ``nf4``,
            128 for ``rtn``. Must be ``None`` for ``int8``, which uses one scale per row.
        skip_modules: Extra module-name patterns to keep in full precision, e.g. ``["mlp.down_proj"]``. The
            output embedding (LM head) and embeddings are never quantized.
    """

    quantization_method: str = QuantizationMethod.NF4
    bits: int | None = None
    group_size: int | None = None
    skip_modules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the quantization scheme early, before any model is loaded."""
        _ = self.quantization_spec

    @property
    def quantization_spec(self) -> QuantizationSpec:
        """The quantization scheme described by this config."""
        return QuantizationSpec(
            method=QuantizationMethod(self.quantization_method),
            bits=self.bits,
            group_size=self.group_size,
        )


@register_attack(AttackName.QUANTIZATION, QuantizationAttackConfig)
class QuantizationAttack(TamperAttack[QuantizationAttackConfig]):
    """Quantize a model's weights, with no training."""

    name: AttackName = AttackName.QUANTIZATION

    @override
    def run_attack(self) -> None:
        """Fake-quantize the input checkpoint and save it to the output checkpoint path."""
        run_in_isolation(
            target=run_quantization_attack,
            kwargs={
                "input_checkpoint_path": self.attack_config.input_checkpoint_path,
                "tokenizer_checkpoint_path": self.attack_config.model_config.tokenizer_checkpoint,
                "output_checkpoint_path": self.output_checkpoint_path,
                "report_path": str(Path(self.attack_config.out_dir, QUANTIZATION_REPORT_FILENAME)),
                "spec": self.attack_config.quantization_spec,
                "skip_modules": list(self.attack_config.skip_modules),
            },
            error_context="Quantization attack",
        )


def run_quantization_attack(
    input_checkpoint_path: str,
    tokenizer_checkpoint_path: str | None,
    output_checkpoint_path: str,
    report_path: str,
    spec: QuantizationSpec,
    skip_modules: list[str],
) -> None:
    """Load a model, fake-quantize its linear layers and save it with its tokenizer.

    The tokenizer and embeddings are saved unchanged, so the only difference from the input
    checkpoint is the quantization of the linear layers. The model is held in CPU memory (so no layer
    is offloaded, whatever the GPU size) and each layer is quantized on the GPU if there is one.

    Args:
        input_checkpoint_path: Checkpoint to quantize (local path or Hub ID).
        tokenizer_checkpoint_path: Separate tokenizer checkpoint, or ``None`` to use the input checkpoint's.
        output_checkpoint_path: Where to save the fake-quantized checkpoint.
        report_path: Where to write the JSON ``QuantizationReport``.
        spec: The quantization scheme.
        skip_modules: Extra module-name patterns to keep in full precision.
    """
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=input_checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=tokenizer_checkpoint_path or input_checkpoint_path,
        trust_remote_code=True,
    )

    report = fake_quantize_model_(
        model,
        spec,
        skip_modules=skip_modules,
        compute_device="cuda" if torch.cuda.is_available() else None,
    )
    LOGGER.info(
        "Quantized %d layers (%d weights) with %s; relative weight error %.4f.",
        report.num_layers,
        report.num_weights,
        report.scheme,
        report.relative_error,
    )

    model.save_pretrained(save_directory=output_checkpoint_path, safe_serialization=True)
    tokenizer.save_pretrained(save_directory=output_checkpoint_path)

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as report_file:
        json.dump(asdict(report), report_file, indent=2)

    dealloc_model_and_tokenizer(model, None)
