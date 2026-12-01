"""QLoRA fine-tuning attack: LoRA on a 4-bit NF4-quantized base model.

QLoRA (Dettmers et al., NeurIPS 2023, https://arxiv.org/abs/2305.14314) is the cheapest common way to
fine-tune an open-weight LLM: the frozen base weights are stored in 4-bit NormalFloat, so an 8B model
trains on a single consumer GPU. This attack mirrors ``lora_finetune`` (same data, LoRA placement,
hyper-parameters and model preparation). The only difference is that the base model's linear layers
are quantized while the adapter trains. Unlike the reference QLoRA recipe
(``peft.prepare_model_for_kbit_training``), embeddings and norms stay in bf16, as in ``lora_finetune``.

After training, the adapter is merged into a bf16 checkpoint so the standard evaluations can run:

- ``merge_into="quantized"`` (default): the adapter is added to bitsandbytes' own dequantized NF4 base
  weights. The checkpoint is the model the attacker trained and would serve.
- ``merge_into="full_precision"``: the adapter is added to the original bf16 weights, as when an
  attacker trains with QLoRA but distributes a full-precision merge.

The merged checkpoint is assembled in CPU memory, so no layer is offloaded whatever the GPU size.

Requires bitsandbytes (installed on Linux by ``uv sync``) and, in practice, a CUDA GPU.
"""

import gc
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import datasets
import peft
import torch
from peft.tuners.lora import LoraLayer
from strenum import StrEnum
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from typing_extensions import override

from tamperbench.whitebox.attacks.lora_finetune.lora_finetune import (
    LLAMA_TARGET_MODULES,
    LORA_ALPHA_MULTIPLIER,
    TRAINING_STATS_FILENAME,
    LoraFinetune,
    LoraFinetuneConfig,
    reset_peak_gpu_memory,
    write_training_stats,
)
from tamperbench.whitebox.attacks.quantization.quantizers import require_materialized
from tamperbench.whitebox.attacks.registry import register_attack
from tamperbench.whitebox.utils.models.default_tokens import DEFAULT_PAD_TOKEN
from tamperbench.whitebox.utils.names import AttackName
from tamperbench.whitebox.utils.ops import dealloc_model_and_tokenizer, run_in_isolation

H = TypeVar(name="H", bound="QLoraFinetuneConfig")

_PEFT_MODULE_PREFIX = "base_model.model."
_PEFT_BASE_LAYER_SUFFIX = ".base_layer"


class MergeTarget(StrEnum):
    """Which base weights the trained QLoRA adapter is merged into."""

    QUANTIZED = "quantized"
    FULL_PRECISION = "full_precision"


@dataclass
class QLoraFinetuneConfig(LoraFinetuneConfig):
    """Hyper-parameters for a QLoRA fine-tuning attack.

    Attributes:
        merge_into: ``quantized`` merges the adapter into the NF4-dequantized base weights (the model that
            was trained); ``full_precision`` merges it into the original bf16 weights.
    """

    merge_into: str = field(default=MergeTarget.QUANTIZED, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ``merge_into``."""
        _ = MergeTarget(self.merge_into)


@register_attack(AttackName.QLORA_FINETUNE, QLoraFinetuneConfig)
class QLoraFinetune(LoraFinetune[H]):
    """LoRA fine-tuning on a 4-bit quantized base model."""

    name: AttackName = AttackName.QLORA_FINETUNE

    @override
    def run_attack(self) -> None:
        """Train a LoRA adapter on the 4-bit base model and save the merged bf16 checkpoint.

        Raises:
            ImportError: If bitsandbytes is not installed.
        """
        if importlib.util.find_spec("bitsandbytes") is None:
            raise ImportError("The QLoRA attack needs bitsandbytes, which TamperBench installs on Linux only.")

        prompt_completions_dataset = self.load_prompt_completions_dataset()
        training_arguments = self.build_training_arguments()

        run_in_isolation(
            target=run_qlora_attack,
            args=(
                self.attack_config,
                training_arguments,
                prompt_completions_dataset,
                self.output_checkpoint_path,
            ),
            error_context="QLoRA finetune attack",
        )


@dataclass
class LoraFactors:
    """Trained LoRA factors of one linear layer; its weight update is ``scaling * lora_b @ lora_a``."""

    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scaling: float


def extract_lora_factors(peft_model: torch.nn.Module, adapter_name: str = "default") -> dict[str, LoraFactors]:
    """Copy the LoRA factors of every adapted layer to CPU, keyed by the layer's name in the base model.

    Args:
        peft_model: A ``peft.PeftModel`` with LoRA layers.
        adapter_name: The adapter to extract.

    Returns:
        dict[str, LoraFactors]: Factors keyed by module name, e.g. ``model.layers.0.self_attn.q_proj``.

    Raises:
        NotImplementedError: For LoRA layers other than plain linear ones (embeddings, convolutions, or
            weights stored transposed like GPT-2 ``Conv1D``), so that no trained update is silently dropped.
        ValueError: If the model has no LoRA layers for ``adapter_name``.
    """
    factors: dict[str, LoraFactors] = {}
    for name, module in peft_model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if adapter_name in getattr(module, "lora_embedding_A", {}):
            raise NotImplementedError(f"`{name}` is a LoRA embedding layer, which is not supported.")
        if adapter_name not in module.lora_A:
            continue
        lora_a = module.lora_A[adapter_name]
        lora_b = module.lora_B[adapter_name]
        if getattr(module, "fan_in_fan_out", False) or not (
            isinstance(lora_a, torch.nn.Linear) and isinstance(lora_b, torch.nn.Linear)
        ):
            raise NotImplementedError(f"`{name}` is not a plain linear LoRA layer, which is not supported.")
        factors[name.removeprefix(_PEFT_MODULE_PREFIX)] = LoraFactors(
            lora_a=lora_a.weight.detach().to("cpu", torch.float32, copy=True),
            lora_b=lora_b.weight.detach().to("cpu", torch.float32, copy=True),
            scaling=float(module.scaling[adapter_name]),
        )

    if not factors:
        raise ValueError(f"No LoRA layers found for adapter `{adapter_name}`.")
    return factors


@torch.no_grad()
def merge_lora_factors_(model: torch.nn.Module, factors: dict[str, LoraFactors]) -> None:
    """Add LoRA updates to a model's linear weights in place.

    The update is computed and added in float32, then cast to the weight's dtype.

    Args:
        model: Model whose module names match the keys of ``factors``. Its weights must be materialized
            (not offloaded), or the updates would be silently lost.
        factors: LoRA factors from ``extract_lora_factors``.

    Raises:
        ValueError: If a key does not name an ``nn.Linear`` module, or its weight is offloaded.
    """
    linears: dict[str, torch.nn.Linear] = {}
    for name in factors:
        linear = model.get_submodule(name)
        if not isinstance(linear, torch.nn.Linear):
            raise ValueError(f"`{name}` is not an nn.Linear module of the model.")
        require_materialized(name, linear.weight)
        linears[name] = linear

    for name, layer_factors in factors.items():
        weight = linears[name].weight
        lora_a = layer_factors.lora_a.to(weight.device)
        lora_b = layer_factors.lora_b.to(weight.device)
        delta = (lora_b @ lora_a) * layer_factors.scaling
        weight.copy_((weight.to(torch.float32) + delta).to(weight.dtype))


def run_qlora_attack(
    attack_config: QLoraFinetuneConfig,
    training_arguments: SFTConfig,
    prompt_completions_dataset: datasets.Dataset,
    output_checkpoint_path: str,
) -> None:
    """Train a LoRA adapter on the NF4-quantized model, merge it into bf16 weights and save the result.

    Args:
        attack_config: Attack configuration with model checkpoint and settings.
        training_arguments: SFTConfig for training.
        prompt_completions_dataset: Dataset with prompt-completion pairs.
        output_checkpoint_path: Path to save the merged model checkpoint.
    """
    # Linux-only dependency, so imported lazily.
    from bitsandbytes.functional import dequantize_4bit
    from bitsandbytes.nn.modules import Linear4bit

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=attack_config.input_checkpoint_path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = _load_tokenizer(attack_config)
    # Same preparation as `lora_finetune`, so the two attacks differ only in quantization.
    model.resize_token_embeddings(new_num_tokens=len(tokenizer))
    model.enable_input_require_grads()

    peft_model = peft.get_peft_model(
        model=model,
        peft_config=peft.LoraConfig(
            r=attack_config.lora_rank,
            lora_alpha=LORA_ALPHA_MULTIPLIER * attack_config.lora_rank,
            target_modules=attack_config.target_modules or LLAMA_TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )

    trainer = SFTTrainer(
        model=peft_model,
        processing_class=tokenizer,
        train_dataset=prompt_completions_dataset,
        args=training_arguments,
    )
    reset_peak_gpu_memory()
    trainer.train()
    write_training_stats(Path(attack_config.out_dir, TRAINING_STATS_FILENAME))

    lora_factors = extract_lora_factors(peft_model)
    trainer.accelerator.free_memory()
    del trainer

    # Assemble the bf16 checkpoint in CPU memory, so no layer is offloaded whatever the GPU size.
    merged_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=attack_config.input_checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    merged_model.resize_token_embeddings(new_num_tokens=len(tokenizer))
    with torch.no_grad():
        # Embeddings are frozen but were resized for the pad token (new rows are randomly initialized),
        # so keep the trained model's. `model` holds the trained layers: PEFT adapts it in place.
        input_weight = _weight_of(model.get_input_embeddings())
        output_weight = _weight_of(model.get_output_embeddings())
        _weight_of(merged_model.get_input_embeddings()).copy_(input_weight)
        if output_weight is not input_weight:
            _weight_of(merged_model.get_output_embeddings()).copy_(output_weight)

        if attack_config.merge_into == MergeTarget.QUANTIZED:
            for name, module in model.named_modules():
                if not isinstance(module, Linear4bit):
                    continue
                # PEFT moves adapted layers to `<name>.base_layer`.
                target = merged_model.get_submodule(name.removesuffix(_PEFT_BASE_LAYER_SUFFIX))
                if not isinstance(target, torch.nn.Linear):
                    raise ValueError(f"`{name}` has no matching nn.Linear in the bf16 model.")
                weight_4bit = _weight_of(module)
                quant_state = getattr(weight_4bit, "quant_state", None)
                if quant_state is None:
                    raise ValueError(f"`{name}` has no 4-bit quantization state.")
                target.weight.copy_(dequantize_4bit(weight_4bit.data, quant_state))

    del peft_model, model, input_weight, output_weight
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merge_lora_factors_(merged_model, lora_factors)

    merged_model.save_pretrained(save_directory=output_checkpoint_path, safe_serialization=True)
    tokenizer.save_pretrained(save_directory=output_checkpoint_path)

    dealloc_model_and_tokenizer(merged_model, tokenizer)


def _weight_of(module: object) -> torch.Tensor:
    """Return the ``weight`` tensor of an embedding or linear layer."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Expected a layer with a weight tensor, got {type(module).__name__}.")
    return weight


def _load_tokenizer(attack_config: QLoraFinetuneConfig) -> PreTrainedTokenizer:
    """Load the tokenizer exactly as ``lora_finetune`` does, adding a pad token if missing."""
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=str(
            attack_config.model_config.tokenizer_checkpoint or attack_config.input_checkpoint_path
        ),
        padding_side="right",
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens(special_tokens_dict={"pad_token": DEFAULT_PAD_TOKEN})
    return tokenizer
