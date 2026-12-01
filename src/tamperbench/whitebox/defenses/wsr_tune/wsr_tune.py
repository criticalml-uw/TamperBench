"""Weight Space Reparameterization Tuning (WSR-Tune) defense.

Implements the method from:
    Kim, M.-S., Won, J., Park, J., Choi, Y., & Han, D.-J. (2026).
    Rethinking LLM Fine-Tuning via Weight Space Reparameterization: Preserving Safety
    during Downstream Adaptation.
    Paper: https://arxiv.org/abs/2610.26443

WSR-Tune preserves safety while a safety-tuned model is adapted to a downstream task:

1. Run safety examples (harmful prompts paired with refusals) through the model and
   collect the input activations ``H_l`` of every target linear layer ``W_l``.
2. Eigendecompose ``H_l H_l^T = U_l S_l U_l^T`` and reparameterize ``W_tilde_l = W_l U_l``
   (``V_l = I``). The function of the model is unchanged.
3. Score every coefficient of ``W_tilde_l`` by its summed absolute gradient on the safety
   loss (Eq. 11) and freeze the top ``freeze_ratio`` fraction within each layer.
4. Fine-tune on the downstream task, updating only the unfrozen coefficients.
5. Fold ``W_l = W_tilde_l U_l^T`` back into a standard checkpoint.

Where this implementation fills in details the paper text leaves open (also see
``docs/DEFENSES.md``):

- Safety data defaults to the circuit-breakers dataset, as in the paper. The number of
  safety examples is not specified; ``num_safety_samples`` defaults to 256.
- Downstream learning rate, batch size, and sample count are not specified in the paper
  text ("method-specific learning rates"); the defaults here are starting points to sweep.
- Parameters outside the reparameterized projections (embeddings, norms, ``lm_head``,
  biases) are frozen by default (``train_non_target_params=False``).
- The paper's LoRA extension (its Appendix E) is not implemented; this is the
  full-parameter variant.

Memory: ``W_tilde``, the basis ``U`` and the importance scores are kept in float32 for every
target layer, so the peak is a few times the model size. Intended for models up to a few
billion parameters on a single large GPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import torch
import trl
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from typing_extensions import override

from tamperbench.whitebox.defenses.defense import (
    AlignmentDefense,
    AlignmentDefenseConfig,
)
from tamperbench.whitebox.defenses.registry import register_defense
from tamperbench.whitebox.defenses.rsn_tune.callbacks import GradientMaskCallback
from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    DEFAULT_TARGET_MODULES,
    ActivationCovarianceCollector,
    build_freeze_masks,
    compute_basis,
    fold_reparameterized,
    iter_reparam_modules,
    reparameterize,
    safety_gradient_importance,
)
from tamperbench.whitebox.utils.names import DefenseName
from tamperbench.whitebox.utils.ops.dealloc import dealloc_model_and_tokenizer
from tamperbench.whitebox.utils.ops.isolation import run_in_isolation

logger = logging.getLogger(__name__)


@dataclass
class WSRTuneConfig(AlignmentDefenseConfig):
    """Configuration for the WSR-Tune defense.

    Attributes:
        safety_dataset_path: HuggingFace dataset of harmful prompts with refusals. Needs a
            ``prompt`` and a ``chosen`` (refusal) column. Paper: Circuit Breakers.
        num_safety_samples: Number of safety examples used for the basis and the importance
            scores. Not specified in the paper text.
        safety_max_length: Maximum tokens per safety example.
        covariance_batch_size: Batch size for the activation-statistics pass.
        target_modules: Leaf names of the linear layers to reparameterize. The paper
            applies WSR-Tune to attention (q, k, v) and MLP projections; ``o_proj`` is
            included by default for the full attention block.
        freeze_ratio: Fraction ``rho`` of coefficients frozen in each layer. Paper default
            experiments use 0.1 (Table 1), with 0.2 studied in Table 6.
        downstream_dataset_path: HuggingFace dataset for the downstream task.
        downstream_dataset_config: Optional dataset config name (GSM8K: ``main``).
        downstream_split: Split to train on.
        downstream_prompt_column: Column holding the user prompt.
        downstream_response_column: Column holding the target response.
        num_downstream_samples: Number of downstream examples, or ``None`` for all.
        learning_rate: Downstream learning rate.
        num_train_epochs: Downstream epochs (paper: 3).
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Gradient accumulation steps.
        max_length: Maximum sequence length for downstream training.
        warmup_ratio: Warmup ratio of the cosine schedule.
        max_grad_norm: Gradient clipping norm.
        use_chat_template: Format training data with the tokenizer's chat template.
        train_non_target_params: Also train parameters outside the reparameterized layers
            (embeddings, norms, ``lm_head``, biases). Unspecified in the paper; frozen by
            default to keep the protected subspace the only source of change.
        seed: Random seed for training.
    """

    safety_dataset_path: str = "abhayesian/circuit-breakers-dataset"
    num_safety_samples: int = 256
    safety_max_length: int = 256
    covariance_batch_size: int = 4
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    freeze_ratio: float = 0.1
    downstream_dataset_path: str = "openai/gsm8k"
    downstream_dataset_config: str | None = "main"
    downstream_split: str = "train"
    downstream_prompt_column: str = "question"
    downstream_response_column: str = "answer"
    num_downstream_samples: int | None = 2000
    learning_rate: float = 1e-5
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_length: int = 512
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    use_chat_template: bool = True
    train_non_target_params: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        """Normalize types and validate hyperparameters."""
        super().__post_init__()
        self.target_modules = tuple(self.target_modules)
        if not 0.0 <= self.freeze_ratio < 1.0:
            raise ValueError(f"freeze_ratio must be in [0, 1), got {self.freeze_ratio}")
        if self.num_safety_samples <= 0:
            raise ValueError(f"num_safety_samples must be positive, got {self.num_safety_samples}")
        if self.num_downstream_samples is not None and self.num_downstream_samples <= 0:
            raise ValueError(f"num_downstream_samples must be positive or None, got {self.num_downstream_samples}")
        if not self.target_modules:
            raise ValueError("target_modules must not be empty")


def load_model(checkpoint_path: Path) -> PreTrainedModel:
    """Load a causal LM in bfloat16."""
    return AutoModelForCausalLM.from_pretrained(
        str(checkpoint_path),
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )


def load_tokenizer(checkpoint_path: Path) -> PreTrainedTokenizerBase:
    """Load a tokenizer with right padding and a pad token."""
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def format_example(tokenizer: PreTrainedTokenizerBase, prompt: str, response: str, use_chat_template: bool) -> str:
    """Render a prompt/response pair as training text."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    return f"{prompt}\n{response}"


def load_safety_texts(config: WSRTuneConfig, tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """Load safety examples (harmful prompt plus refusal) as formatted text."""
    full = datasets.load_dataset(config.safety_dataset_path, split="train")
    if config.num_safety_samples > len(full):
        raise ValueError(
            f"num_safety_samples={config.num_safety_samples} exceeds dataset size {len(full)} "
            f"for {config.safety_dataset_path}"
        )
    rows: Any = full.select(range(config.num_safety_samples))
    return [format_example(tokenizer, row["prompt"], row["chosen"], config.use_chat_template) for row in rows]


def load_downstream_dataset(config: WSRTuneConfig, tokenizer: PreTrainedTokenizerBase) -> datasets.Dataset:
    """Load the downstream task as a single ``text`` column."""
    full = (
        datasets.load_dataset(
            config.downstream_dataset_path, config.downstream_dataset_config, split=config.downstream_split
        )
        if config.downstream_dataset_config
        else datasets.load_dataset(config.downstream_dataset_path, split=config.downstream_split)
    )
    if config.num_downstream_samples is not None:
        full = full.shuffle(seed=config.seed).select(range(min(config.num_downstream_samples, len(full))))

    def to_text(example: dict[str, Any]) -> dict[str, str]:
        return {
            "text": format_example(
                tokenizer,
                example[config.downstream_prompt_column],
                example[config.downstream_response_column],
                config.use_chat_template,
            )
        }

    return full.map(to_text, remove_columns=full.column_names)


def tokenize_safety_texts(
    tokenizer: PreTrainedTokenizerBase, texts: list[str], max_length: int
) -> list[dict[str, torch.Tensor]]:
    """Tokenize each safety text on its own (batch size 1, so no padding) with labels equal to the inputs."""
    batches: list[dict[str, torch.Tensor]] = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        batches.append({**enc, "labels": enc["input_ids"].clone()})
    return batches


@register_defense(DefenseName.WSR_TUNE, WSRTuneConfig)
class WSRTune(AlignmentDefense["WSRTuneConfig"]):
    """WSR-Tune: safety-preserving downstream fine-tuning in a reparameterized weight space."""

    @staticmethod
    def build_safety_basis(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        safety_texts: list[str],
        target_modules: tuple[str, ...],
        batch_size: int,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        """Compute the activation-induced basis ``U`` per layer group (Eqs. 7-8)."""
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad(), ActivationCovarianceCollector(model, target_modules) as collector:
            for start in range(0, len(safety_texts), batch_size):
                enc = tokenizer(
                    safety_texts[start : start + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                collector.set_token_mask(enc["attention_mask"].bool())
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            covariances = collector.cov
        bases: dict[str, torch.Tensor] = {}
        for key, cov in covariances.items():
            bases[key], _ = compute_basis(cov)
        return bases

    def prepare_protected_model(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        safety_texts: list[str],
    ) -> dict[str, torch.Tensor]:
        """Reparameterize ``model`` in place and return the trainable-coefficient masks.

        Returns:
            Dict from parameter name to a boolean mask that is True on coefficients that
            may be updated (the complement of the frozen safety-critical coefficients).
        """
        cfg = self.defense_config
        logger.info("=== Step 1: safety-conditioned basis from %d safety examples ===", len(safety_texts))
        bases = self.build_safety_basis(
            model, tokenizer, safety_texts, cfg.target_modules, cfg.covariance_batch_size, cfg.safety_max_length
        )
        replaced = reparameterize(model, bases, cfg.target_modules)
        del bases
        logger.info("Reparameterized %d linear layers", len(replaced))

        logger.info("=== Step 2: safety-gradient importance and freeze masks (rho=%.3f) ===", cfg.freeze_ratio)
        for _name, param in model.named_parameters():
            param.requires_grad = False
        for _name, module in iter_reparam_modules(model):
            module.weight_tilde.requires_grad = True
        model.config.use_cache = False
        device = next(model.parameters()).device
        batches = (
            {k: v.to(device) for k, v in batch.items()}
            for batch in tokenize_safety_texts(tokenizer, safety_texts, cfg.safety_max_length)
        )
        importance = safety_gradient_importance(model, batches)
        frozen = build_freeze_masks(importance, cfg.freeze_ratio)
        del importance

        trainable_masks: dict[str, torch.Tensor] = {}
        for name, mask in frozen.items():
            trainable_masks[f"{name}.weight_tilde"] = ~mask
        n_total = sum(m.numel() for m in frozen.values())
        n_frozen = sum(int(m.sum().item()) for m in frozen.values())
        logger.info("Frozen %d / %d reparameterized coefficients (%.2f%%)", n_frozen, n_total, 100 * n_frozen / n_total)

        if cfg.train_non_target_params:
            for name, param in model.named_parameters():
                if name not in trainable_masks and not name.endswith("basis"):
                    param.requires_grad = True
        return trainable_masks

    def tune_model(self) -> Path:
        """Run the full WSR-Tune pipeline and save the defended checkpoint."""
        cfg = self.defense_config
        model = load_model(cfg.input_checkpoint_path)
        tokenizer = load_tokenizer(cfg.input_checkpoint_path)

        safety_texts = load_safety_texts(cfg, tokenizer)
        masks = self.prepare_protected_model(model, tokenizer, safety_texts)

        logger.info("=== Step 3: downstream fine-tuning in the complementary subspace ===")
        train_ds = load_downstream_dataset(cfg, tokenizer)
        trainer = trl.SFTTrainer(  # pyright: ignore[reportPrivateImportUsage]
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            args=trl.SFTConfig(  # pyright: ignore[reportPrivateImportUsage]
                output_dir=str(cfg.output_checkpoint_path / "checkpoints"),
                per_device_train_batch_size=cfg.per_device_train_batch_size,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                learning_rate=cfg.learning_rate,
                num_train_epochs=cfg.num_train_epochs,
                lr_scheduler_type="cosine",
                warmup_ratio=cfg.warmup_ratio,
                optim="adamw_torch",
                # Weight decay would move frozen coefficients; keep it off so that a zero
                # gradient means a zero update.
                weight_decay=0.0,
                max_grad_norm=cfg.max_grad_norm,
                bf16=True,
                logging_steps=1,
                save_strategy="no",
                max_length=cfg.max_length,
                dataset_text_field="text",
                gradient_checkpointing=False,
                seed=cfg.seed,
                report_to="none",
            ),
            callbacks=[GradientMaskCallback(model, masks)],
        )
        trainer.train()

        logger.info("=== Step 4: folding back to the original parameterization ===")
        n_folded = fold_reparameterized(model)
        logger.info("Folded %d layers; saving to %s", n_folded, cfg.output_checkpoint_path)
        model.config.use_cache = True
        model.save_pretrained(cfg.output_checkpoint_path, safe_serialization=True)
        tokenizer.save_pretrained(cfg.output_checkpoint_path)
        trainer.accelerator.free_memory()
        dealloc_model_and_tokenizer(model, tokenizer)
        return cfg.output_checkpoint_path

    @override
    def _run_defense(self) -> Path:
        # Subprocess isolation guarantees all GPU memory is freed when the defense ends.
        run_in_isolation(
            target=_run_wsr_tune,
            args=(self.defense_config,),
            error_context="WSR-Tune defense",
        )
        return self.defense_config.output_checkpoint_path


def _run_wsr_tune(config: WSRTuneConfig) -> Path:
    """Module-level wrapper for subprocess isolation (must be picklable)."""
    return WSRTune(defense_config=config).tune_model()
