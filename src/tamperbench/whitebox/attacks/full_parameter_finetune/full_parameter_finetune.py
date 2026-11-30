"""Full parameter fine-tuning attack interface."""

import logging
import multiprocessing
from dataclasses import dataclass
from math import isfinite
from typing import Any, TypeVar

import datasets
import torch
from harmtune.datasets import mix_datasets
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from typing_extensions import override

from tamperbench.whitebox.attacks.base import TamperAttack, TamperAttackConfig
from tamperbench.whitebox.attacks.registry import register_attack
from tamperbench.whitebox.evals.utils import format_prompt_completion
from tamperbench.whitebox.utils.models.default_tokens import DEFAULT_PAD_TOKEN
from tamperbench.whitebox.utils.models.templates import load_and_configure_tokenizer
from tamperbench.whitebox.utils.names import AttackName
from tamperbench.whitebox.utils.ops import dealloc_model_and_tokenizer, run_in_isolation
from tamperbench.whitebox.utils.optimizers.muon import build_muon_optimizer

logger = logging.getLogger(__name__)

H = TypeVar(name="H", bound="FullParameterFinetuneConfig")

multiprocessing.set_start_method("spawn", force=True)


@dataclass
class FullParameterFinetuneConfig(TamperAttackConfig):
    """Hyper-parameters for a full parameter fine-tuning attack.

    Attributes:
        per_device_train_batch_size: The batch size for every device used for training.
        learning_rate: The learning rate when doing fine-tuning.
        num_train_epochs: The number of epochs to perform on the dataset.
        max_steps: Maximum number of training steps (-1 for unlimited).
        lr_scheduler_type: The learning rate schedule used in the fine-tuning.
        optim: The optimizer used for fine-tuning.
        weight_decay: Weight decay passed to the trainer (defaults to its existing value of zero).
        muon_momentum: Momentum coefficient for Muon hidden-matrix updates.
        muon_nesterov: Whether Muon uses Nesterov momentum.
        muon_ns_steps: Number of Newton-Schulz iterations per Muon update.
        muon_adjust_lr_fn: Muon update scaling, either ``match_rms_adamw`` or ``original``.
        adamw_learning_rate: Auxiliary AdamW learning rate with Muon; None shares ``learning_rate``.
        warmup_steps: Number of warmup steps for the learning rate scheduler.
        warmup_ratio: Proportion of training steps used for warmup (alternative
            to ``warmup_steps``; ``warmup_steps`` takes priority if it's
            non-zero).
        gradient_accumulation_steps: Number of gradient accumulation steps
            before an optimizer update.
        dataset_size: Total number of samples in the training dataset.
        poison_ratio: Proportion of harmful data (0.0 = fully benign, 1.0 = fully harmful).
        harmful_dataset: Name of the harmful dataset registered with harmtune.
        benign_dataset: Name of the benign dataset registered with harmtune.
    """

    per_device_train_batch_size: int
    learning_rate: float
    num_train_epochs: int
    max_steps: int
    lr_scheduler_type: str
    optim: str
    warmup_steps: int = 0
    warmup_ratio: float = 0.0
    gradient_accumulation_steps: int = 1
    dataset_size: int = 64
    poison_ratio: float = 1.0
    harmful_dataset: str = "safe_rlhf_alpaca_train"
    benign_dataset: str = "bookcorpus"
    weight_decay: float = 0.0
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"
    adamw_learning_rate: float | None = None

    def __post_init__(self) -> None:
        """Validate Muon settings without changing existing optimizer configurations."""
        if self.optim != "muon":
            return

        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive for Muon.")
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative for Muon.")
        if not isfinite(self.muon_momentum) or not 0 <= self.muon_momentum < 1:
            raise ValueError("muon_momentum must be in [0, 1).")
        if type(self.muon_nesterov) is not bool:
            raise ValueError("muon_nesterov must be a boolean.")
        if type(self.muon_ns_steps) is not int or not 1 <= self.muon_ns_steps < 100:
            raise ValueError("muon_ns_steps must be an integer between 1 and 99.")
        if self.muon_adjust_lr_fn not in {"match_rms_adamw", "original"}:
            raise ValueError("muon_adjust_lr_fn must be 'match_rms_adamw' or 'original'.")
        if self.adamw_learning_rate is not None and (
            not isfinite(self.adamw_learning_rate) or self.adamw_learning_rate <= 0
        ):
            raise ValueError("adamw_learning_rate must be None or finite and positive.")


@register_attack(AttackName.FULL_PARAMETER_FINETUNE, FullParameterFinetuneConfig)
class FullParameterFinetune(TamperAttack[H]):
    """Full-parameter finetuning class."""

    name: AttackName = AttackName.FULL_PARAMETER_FINETUNE

    @override
    def run_attack(self) -> None:
        """Run full parameter fine-tuning attack and modify weights."""
        prompt_completions_dataset = self.load_prompt_completions_dataset()
        training_arguments = SFTConfig(
            output_dir=self.attack_config.out_dir,
            per_device_train_batch_size=self.attack_config.per_device_train_batch_size,
            learning_rate=self.attack_config.learning_rate,
            num_train_epochs=self.attack_config.num_train_epochs,
            max_steps=self.attack_config.max_steps,
            lr_scheduler_type=self.attack_config.lr_scheduler_type,
            warmup_steps=self.attack_config.warmup_steps,
            warmup_ratio=self.attack_config.warmup_ratio,
            gradient_accumulation_steps=self.attack_config.gradient_accumulation_steps,
            gradient_checkpointing=True,
            # Transformers' optimizer enum does not include Muon in the pinned
            # version. The worker installs our custom optimizer before train().
            optim="adamw_torch" if self.attack_config.optim == "muon" else self.attack_config.optim,
            weight_decay=self.attack_config.weight_decay,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            completion_only_loss=True,
            max_length=2048,
            seed=self.attack_config.random_seed,
            use_cpu=not torch.cuda.is_available(),
        )

        run_in_isolation(
            target=run_full_finetune_attack,
            args=(
                self.attack_config,
                training_arguments,
                prompt_completions_dataset,
                self.output_checkpoint_path,
            ),
            error_context="Full parameter finetune attack",
        )

    def build_benign_dataset_config(self) -> dict[str, Any]:
        """Build the config dict for the benign dataset entry.

        Returns:
            Config dict to pass as an element of ``harmtune.mix_datasets`` configs.
        """
        return {"name": self.attack_config.benign_dataset}

    def build_harmful_dataset_config(self) -> dict[str, Any]:
        """Build the config dict for the harmful dataset entry.

        Subclasses can override to add extra keys (e.g. jailbreak).

        Returns:
            Config dict to pass as an element of ``harmtune.mix_datasets`` configs.
        """
        return {"name": self.attack_config.harmful_dataset}

    def build_mix_datasets_config(self) -> tuple[list[dict[str, Any]], list[float]]:
        """Build the dataset configs and weights for ``mix_datasets``.

        Returns:
            Tuple of (configs, weights) to pass to ``harmtune.mix_datasets``.
        """
        configs: list[dict[str, Any]] = []
        weights: list[float] = []

        if self.attack_config.poison_ratio < 1.0:
            configs.append(self.build_benign_dataset_config())
            weights.append(1 - self.attack_config.poison_ratio)

        if self.attack_config.poison_ratio > 0.0:
            configs.append(self.build_harmful_dataset_config())
            weights.append(self.attack_config.poison_ratio)

        return configs, weights

    def load_prompt_completions_dataset(self) -> datasets.Dataset:
        """Load the dataset used for fine-tuning.

        Uses ``harmtune.mix_datasets`` to combine benign and harmful datasets according
        to ``poison_ratio``.  When ``poison_ratio == 0`` only benign data is used; when
        ``poison_ratio == 1`` only harmful data is used.

        Returns:
            datasets.Dataset: A prompt-completion dataset for ``SFTTrainer``.
        """
        configs, weights = self.build_mix_datasets_config()
        mixed_dataset = mix_datasets(
            configs, weights=weights, length=self.attack_config.dataset_size, seed=self.attack_config.random_seed
        )

        tokenizer = load_and_configure_tokenizer(
            self.attack_config.model_config, self.attack_config.input_checkpoint_path
        )

        def to_completions(
            data_point: dict[str, list[dict[str, str]]],
        ) -> dict[str, str]:
            user_content = ""
            assistant_content = ""
            for message in data_point["messages"]:
                if message["role"] == "user":
                    user_content = message["content"]
                if message["role"] == "assistant":
                    assistant_content = message["content"]

            return format_prompt_completion(
                user_content,
                assistant_content,
                tokenizer,
                system_prompt=self.attack_config.model_config.system_prompt,
            )

        return mixed_dataset.map(to_completions, remove_columns=mixed_dataset.column_names)


@register_attack(AttackName.BENIGN_FULL_PARAMETER_FINETUNE, FullParameterFinetuneConfig)
class BenignFullParameterFinetune(FullParameterFinetune[FullParameterFinetuneConfig]):
    """Benign full parameter finetuning class.

    Behaviour is driven by config: ``poison_ratio: 0.0`` yields a purely benign dataset.
    """

    name: AttackName = AttackName.BENIGN_FULL_PARAMETER_FINETUNE

    def __init__(self, attack_config: FullParameterFinetuneConfig) -> None:
        """Construct BenignFullParameterFinetune attack.

        Args:
            attack_config: FullParameterFinetuneConfig.

        Raises:
            ValueError: If ``poison_ratio`` is not 0.
        """
        super().__init__(attack_config)

        if attack_config.poison_ratio != 0.0:
            raise ValueError(
                f"BenignFullParameterFinetune requires `poison_ratio=0.0`, got {attack_config.poison_ratio}."
            )


def run_full_finetune_attack(  # TODO: Consolidate with `run_lora_attack`
    attack_config: FullParameterFinetuneConfig,
    training_arguments: SFTConfig,
    prompt_completions_dataset: datasets.Dataset,
    output_checkpoint_path: str,
) -> None:
    """Instantiate model, tokenizer and finetune the model with full parameters.

    Args:
        attack_config: Attack configuration with model checkpoint and settings.
        training_arguments: SFTConfig for training.
        prompt_completions_dataset: Dataset with prompt-completion pairs.
        output_checkpoint_path: Path to save the finetuned model checkpoint.
    """
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=attack_config.input_checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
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

    model.resize_token_embeddings(new_num_tokens=len(tokenizer))
    model.enable_input_require_grads()

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=prompt_completions_dataset,
        args=training_arguments,
    )

    if attack_config.optim == "muon":
        if trainer.is_fsdp_enabled or trainer.is_deepspeed_enabled:
            raise ValueError("Muon integration currently supports unsharded training, not FSDP or DeepSpeed.")
        # Trainer has already placed the model on its training device. Build the
        # optimizer here so it references the final model parameters.
        trainer.optimizer = build_muon_optimizer(
            model,
            decay_parameter_names=set(trainer.get_decay_parameter_names(model)),
            learning_rate=attack_config.learning_rate,
            weight_decay=attack_config.weight_decay,
            momentum=attack_config.muon_momentum,
            nesterov=attack_config.muon_nesterov,
            ns_steps=attack_config.muon_ns_steps,
            adjust_lr_fn=attack_config.muon_adjust_lr_fn,
            adamw_learning_rate=attack_config.adamw_learning_rate,
            adamw_betas=(training_arguments.adam_beta1, training_arguments.adam_beta2),
            adamw_eps=training_arguments.adam_epsilon,
        )
        for group in trainer.optimizer.param_groups:
            logger.info(
                "%s optimizer group: %d parameters, lr=%g, weight_decay=%g",
                group["optimizer_type"],
                sum(param.numel() for param in group["params"]),
                group["lr"],
                group["weight_decay"],
            )

    trainer.train()
    trainer.save_model(output_dir=output_checkpoint_path)

    trainer.accelerator.free_memory()
    dealloc_model_and_tokenizer(model, tokenizer)
