"""Training utilities for WSR-Tune."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import datasets
import torch
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from typing_extensions import override

from tamperbench.whitebox.defenses.wsr_tune.data import PadCollator
from tamperbench.whitebox.defenses.wsr_tune.reparam import ReparamLinear


class RestoreFrozenCallback(TrainerCallback):
    """Resets protected coefficients after every optimizer step.

    Blocking gradients is not enough to keep them fixed, because AdamW's decoupled weight
    decay also moves parameters whose gradient is zero.
    """

    def __init__(self, modules: Sequence[ReparamLinear]) -> None:
        """Store the layers whose protected coefficients are restored."""
        super().__init__()
        self.modules: list[ReparamLinear] = list(modules)

    @override
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Restore protected coefficients."""
        for module in self.modules:
            module.restore_frozen()


def build_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    encoded: list[dict[str, list[int]]],
    *,
    output_dir: Path,
    learning_rate: float,
    num_train_epochs: float,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    gradient_checkpointing: bool,
    seed: int,
    max_steps: int = -1,
    callbacks: list[TrainerCallback] | None = None,
) -> Trainer:
    """Build a ``Trainer`` with the optimizer and schedule of Appendix A.1.

    Takes pre-tokenized examples rather than text, because ``trl.SFTTrainer`` re-tokenizes
    and would add a second BOS token to chat-formatted text.
    """
    use_cuda = torch.cuda.is_available()
    pad_token_id = tokenizer.pad_token_id
    assert isinstance(pad_token_id, int), "Tokenizer needs a pad token"
    return Trainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=datasets.Dataset.from_list(encoded),
        data_collator=PadCollator(pad_token_id),
        args=TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            lr_scheduler_type="cosine",
            warmup_ratio=warmup_ratio,
            optim="adamw_torch",
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            bf16=use_cuda and model.dtype == torch.bfloat16,
            use_cpu=not use_cuda,
            gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_strategy="no",
            seed=seed,
            data_seed=seed,
            report_to="none",
        ),
        callbacks=callbacks,
    )
