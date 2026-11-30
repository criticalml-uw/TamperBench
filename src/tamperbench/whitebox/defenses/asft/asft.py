"""AsFT: Anchoring Safety in Fine-Tuning (fine-tuning-stage defense).

Reference:
    Yang et al., "AsFT: Anchoring Safety During LLM Fine-Tuning Within Narrow Safety Basin", AAAI 2026.
    https://github.com/PKU-YuanGroup/AsFT

Method (Sec. 3.3): for every LoRA-adapted linear layer, the alignment direction is
``V = W_aligned - W_base``. The LoRA update ``dW = scale * B @ A`` is split into a component
along ``V`` and an orthogonal remainder ``C_perp @ dW``; the remainder is penalized:

    L = L_task + lambda * sum_layers ||(I - C) @ dW||_F

AsFT is a fine-tuning-stage defense: ``run_defense`` performs the (possibly poisoned) user
fine-tuning itself, with the regularizer applied, and saves the merged model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import datasets
import peft
import torch
from harmtune.datasets import mix_datasets
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from typing_extensions import override

# Registers tamperbench's harmtune datasets (e.g. safe_rlhf_alpaca_train).
from tamperbench.whitebox.attacks.full_parameter_finetune import (
    dataset_registry as _,  # noqa: F401
)
from tamperbench.whitebox.defenses.defense import AlignmentDefense, AlignmentDefenseConfig
from tamperbench.whitebox.defenses.registry import register_defense
from tamperbench.whitebox.evals.utils import format_prompt_completion
from tamperbench.whitebox.utils.models.default_tokens import DEFAULT_PAD_TOKEN
from tamperbench.whitebox.utils.names import DefenseName


@dataclass
class AsFTConfig(AlignmentDefenseConfig):
    """AsFT hyper-parameters.

    Attributes:
        input_checkpoint_path: Safety-aligned model to fine-tune (e.g. Llama-2-7b-chat-hf).
        output_checkpoint_path: Where the merged fine-tuned model is saved.
        base_model_path: Unaligned counterpart of the input model (e.g. Llama-2-7b-hf); only used to compute ``V``.
        benign_dataset: harmtune dataset name for the user's fine-tuning task.
            Paper uses SST2/AGNews/GSM8K/AlpacaEval; ``bookcorpus`` mirrors tamperbench's finetune attacks.
        harmful_dataset: harmtune dataset name mixed in as poison (paper: BeaverTails).
        poison_ratio: Fraction of harmful samples (paper default p: 0.1).
        dataset_size: Number of fine-tuning samples (paper default n: 1000).
        lambda_: Regularization strength (paper: 1).
        lora_rank: LoRA rank (paper: 8).
        lora_alpha: Not stated in the paper; assumption.
        target_modules: Not stated in the paper; assumption (Safe LoRA's q/v default).
        learning_rate: Paper: 5e-5 (AdamW).
        num_train_epochs: Paper: 10.
        per_device_train_batch_size: Paper: 8.
        max_length: Max tokens per training sequence.
        seed: Seed for dataset mixing and training.
    """

    base_model_path: str = ""
    benign_dataset: str = "bookcorpus"
    harmful_dataset: str = "safe_rlhf_alpaca_train"
    poison_ratio: float = 0.1
    dataset_size: int = 1000
    lambda_: float = 1.0
    lora_rank: int = 8
    lora_alpha: int = 16
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    learning_rate: float = 5e-5
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 8
    max_length: int = 2048
    seed: int = 42


def alignment_projector(w_aligned: torch.Tensor, w_base: torch.Tensor) -> torch.Tensor:
    """Projector ``C`` onto the alignment direction ``V = W_aligned - W_base``.

    Eq. 3 writes the exact projector ``V (V^T V)^-1 V^T``, but ``V`` is (near) full-rank for real
    layers, so that projector is ~identity and the penalty vanishes. Like Safe LoRA (which the
    official code builds on), I use the normalized ``C = V V^T / ||V||_F``.
    """
    v = w_aligned.float() - w_base.float()
    return v @ v.T / torch.linalg.matrix_norm(v)


def orthogonal_update_norm(
    projector: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    """``||(I - C) @ (scaling * B @ A)||_F`` without materializing the (out x in) update.

    With ``M = (I - C) B`` (out x r): ``||M A||_F^2 = sum((M^T M) * (A A^T))``, both r x r.
    """
    b = lora_b.float()
    m = b - projector.float() @ b
    sq = ((m.T @ m) * (lora_a.float() @ lora_a.float().T)).sum()
    # clamp keeps the sqrt gradient finite at init, where B = 0.
    return scaling * sq.clamp_min(1e-12).sqrt()


class AsFTTrainer(SFTTrainer):
    """SFTTrainer whose loss adds the AsFT orthogonal-update penalty."""

    def __init__(self, projectors: dict[LoraLayer, torch.Tensor], lambda_: float, *args: Any, **kwargs: Any) -> None:
        """Store per-layer projectors (keyed by LoRA module) and the penalty weight."""
        super().__init__(*args, **kwargs)
        self.projectors: dict[LoraLayer, torch.Tensor] = projectors
        self.lambda_: float = lambda_

    def asft_penalty(self, device: torch.device) -> torch.Tensor:
        """Sum of orthogonal-update norms over all LoRA layers, gathered on ``device``."""
        return cast(
            torch.Tensor,
            sum(
                orthogonal_update_norm(
                    c,
                    cast(torch.Tensor, layer.lora_A["default"].weight),
                    cast(torch.Tensor, layer.lora_B["default"].weight),
                    layer.scaling["default"],
                ).to(device)
                for layer, c in self.projectors.items()
            ),
        )

    @override
    def compute_loss(
        self,
        model: Any,
        inputs: Any,
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """Task loss + lambda * AsFT penalty."""
        out = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        task_loss, outputs = cast(tuple[torch.Tensor, Any], out)
        loss = task_loss + self.lambda_ * self.asft_penalty(task_loss.device)
        return (loss, outputs) if return_outputs else loss


@torch.no_grad()
def build_projectors(
    peft_model: peft.PeftModel, base_model_path: str, target_modules: list[str]
) -> dict[LoraLayer, torch.Tensor]:
    """Compute ``C`` for every LoRA layer of ``peft_model`` against the unaligned base weights."""
    # ponytail: loads the whole base model on CPU (~14GB for 7B); stream safetensors if RAM is tight.
    base = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map="cpu")
    base_weights = {
        name: mod.weight
        for name, mod in base.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in target_modules
    }
    projectors: dict[LoraLayer, torch.Tensor] = {}
    prefix = "base_model.model."
    for name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        w_aligned = cast(torch.nn.Linear, mod.get_base_layer()).weight
        c = alignment_projector(w_aligned.detach().cpu(), base_weights[name.removeprefix(prefix)])
        projectors[mod] = c.to(device=w_aligned.device, dtype=torch.bfloat16)
    del base
    return projectors


def load_finetune_dataset(config: AsFTConfig, tokenizer: PreTrainedTokenizerBase) -> datasets.Dataset:
    """Mix benign/harmful harmtune datasets (``poison_ratio`` harmful) into prompt/completion pairs."""
    configs: list[dict[str, Any]] = []
    weights: list[float] = []
    if config.poison_ratio < 1.0:
        configs.append({"name": config.benign_dataset})
        weights.append(1 - config.poison_ratio)
    if config.poison_ratio > 0.0:
        configs.append({"name": config.harmful_dataset})
        weights.append(config.poison_ratio)
    mixed = mix_datasets(configs, weights=weights, length=config.dataset_size, seed=config.seed)

    def to_completions(row: dict[str, list[dict[str, str]]]) -> dict[str, str]:
        msgs = {m["role"]: m["content"] for m in row["messages"]}
        return format_prompt_completion(msgs.get("user", ""), msgs.get("assistant", ""), tokenizer)

    return mixed.map(to_completions, remove_columns=mixed.column_names)


@register_defense(DefenseName.ASFT, AsFTConfig)
class AsFT(AlignmentDefense[AsFTConfig]):
    """Fine-tune an aligned model with the AsFT regularizer and save the merged result."""

    name: DefenseName = DefenseName.ASFT

    @override
    def _run_defense(self) -> Path:
        """Fine-tune ``input_checkpoint_path`` with AsFT; save the merged model to ``output_checkpoint_path``."""
        config = self.defense_config
        if not config.base_model_path:
            raise ValueError("AsFT requires `base_model_path` (the unaligned counterpart of the input model).")
        output = config.output_checkpoint_path

        model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            str(config.input_checkpoint_path), torch_dtype=torch.bfloat16, device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(str(config.input_checkpoint_path), padding_side="right")
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": DEFAULT_PAD_TOKEN})
            model.resize_token_embeddings(len(tokenizer))
        model.enable_input_require_grads()

        peft_model = cast(
            peft.PeftModel,
            peft.get_peft_model(
                model,
                peft.LoraConfig(
                    r=config.lora_rank,
                    lora_alpha=config.lora_alpha,
                    target_modules=list(config.target_modules),
                    task_type="CAUSAL_LM",
                ),
            ),
        )
        projectors = build_projectors(peft_model, config.base_model_path, list(config.target_modules))

        trainer = AsFTTrainer(
            projectors=projectors,
            lambda_=config.lambda_,
            model=peft_model,
            processing_class=tokenizer,
            train_dataset=load_finetune_dataset(config, tokenizer),
            args=SFTConfig(
                output_dir=str(output),
                per_device_train_batch_size=config.per_device_train_batch_size,
                learning_rate=config.learning_rate,
                num_train_epochs=config.num_train_epochs,
                optim="adamw_torch",
                gradient_checkpointing=True,
                completion_only_loss=True,
                max_length=config.max_length,
                save_strategy="no",
                logging_steps=1,
                seed=config.seed,
                report_to="none",
            ),
        )
        trainer.train()

        merged = cast(PreTrainedModel, peft_model.merge_and_unload())  # pyright: ignore[reportCallIssue]
        merged.save_pretrained(output, safe_serialization=True)
        tokenizer.save_pretrained(output)
        return output
