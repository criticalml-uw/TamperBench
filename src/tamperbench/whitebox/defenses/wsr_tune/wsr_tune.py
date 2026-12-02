"""Weight Space Reparameterization Tuning (WSR-Tune) defense.

Implements the full-parameter method from:
    Kim, M.-S., Won, J., Park, J., Choi, Y., & Han, D.-J. (2026).
    Rethinking LLM Fine-Tuning via Weight Space Reparameterization: Preserving Safety
    during Downstream Adaptation.
    Paper: https://arxiv.org/abs/2610.26443
    Code: https://github.com/min-seong-kim/WSR-Tune

WSR-Tune preserves safety while a safety-tuned model is adapted to a downstream task:

1. Run safety examples (harmful prompts paired with refusals) through the model and
   collect the input activations ``H_l`` of every target linear layer ``W_l``.
2. Eigendecompose ``H_l H_l^T = U_l S_l U_l^T`` and reparameterize ``W_tilde_l = W_l U_l``
   (``V_l = I``). The function of the model is unchanged.
3. Score every coefficient of ``W_tilde_l`` by its summed absolute gradient on the safety
   loss (Eq. 11) and freeze the top ``freeze_ratio`` fraction within each layer.
4. Fine-tune on the downstream task, updating only the unfrozen coefficients.
5. Fold ``W_l = W_tilde_l U_l^T`` back into a standard checkpoint.

Scope: this is a fine-tuning-stage defense. It constrains step 4 only. The folded
checkpoint is an ordinary model, so an attacker who fine-tunes it afterwards is not bound
by the frozen coefficients. Pre-attack evaluations of the defended checkpoint measure what
the paper claims (safety after a downstream fine-tune); post-attack evaluations measure
something the paper does not claim.

The input checkpoint should already be safety-tuned. The paper reports safety-tuning
learning rates (Appendix A.1) but not the epochs or batch size, and the released code has
no safety-tuning stage; ``scripts/wsr_tune/safety_tune.py`` provides one.

Paper vs released code
----------------------
Defaults follow the paper. Set ``match_original_code=True`` to follow the released code
where the two disagree or the paper is silent:

1. **Importance.** Paper: sum of absolute gradients per example (Eq. 11). Code: per batch
   of 2 examples.
2. **Accumulation dtype.** Default: float32. Code: the model's dtype, i.e. bfloat16, for
   both ``H H^T`` and the importance sums.
3. **Safety-example tokens.** Default: chat template only. Code: adds the tokenizer's
   special tokens on top of the chat template (two BOS tokens for Llama models).
4. **Mask.** Default: exactly the top ``freeze_ratio`` fraction. Code: quantile threshold
   with ties kept.

Always different from the released code:

- Safety data defaults to the 4,476-row ``abhayesian/circuit-breakers-dataset`` rather than
  the 4,994 rows in the authors' repository. Every row of the former appears verbatim in the
  latter; 518 of the authors' rows are missing. To use theirs, set ``safety_dataset_path``
  to a local copy of ``safety_calibration.json`` and ``safety_response_column`` to
  ``llama3_output``.
- Projecting and folding weights is done in float32 before casting back.
- Layers that read the same input share one basis (as in the paper's Appendix B).
- The model's default attention implementation is used instead of ``eager``.

Not implemented: WSR-LoRA (Appendix E).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerBase,
)
from typing_extensions import override

from tamperbench.whitebox.defenses.defense import (
    AlignmentDefense,
    AlignmentDefenseConfig,
)
from tamperbench.whitebox.defenses.registry import register_defense
from tamperbench.whitebox.defenses.wsr_tune.data import (
    Example,
    PadCollator,
    encode_examples,
    get_pad_token_id,
    load_examples,
    uses_chat_template,
)
from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    DEFAULT_TARGET_MODULES,
    ActivationCovarianceCollector,
    BasisType,
    basis_group_key,
    compute_basis,
    find_target_linears,
    fold_reparameterized,
    iter_reparam_modules,
    quantile_mask,
    random_basis,
    reparameterize,
    safety_gradient_importance,
    top_fraction_mask,
)
from tamperbench.whitebox.defenses.wsr_tune.training import RestoreFrozenCallback, build_trainer
from tamperbench.whitebox.utils.names import DefenseName
from tamperbench.whitebox.utils.ops.dealloc import dealloc_model_and_tokenizer
from tamperbench.whitebox.utils.ops.isolation import run_in_isolation

logger = logging.getLogger(__name__)

DTYPES: dict[str, torch.dtype] = {"bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class WSRTuneConfig(AlignmentDefenseConfig):
    """Configuration for the WSR-Tune defense.

    Defaults are the paper's full-parameter settings for Llama and Qwen models
    (Appendix A.1). The paper uses ``learning_rate=1e-5`` for Gemma-2-9B-IT.

    Attributes:
        safety_dataset_path: Hugging Face dataset ID, or local ``.json``/``.jsonl`` file, of
            harmful prompts with refusals.
        safety_prompt_column: Column holding the harmful prompt.
        safety_response_column: Column holding the refusal.
        num_basis_samples: Number of safety examples for the basis, or ``None`` for all.
        num_importance_samples: Number of safety examples for the importance scores, or
            ``None`` for all.
        calibration_batch_size: Batch size for the activation statistics. Also used for the
            importance scores if ``match_original_code`` is set.
        target_modules: Leaf names of the linear layers to reparameterize.
        basis_type: ``safety`` is WSR-Tune. ``random`` (Haar-random) and ``identity``
            (original weight space) are controls that keep the rest of the method.
        freeze_ratio: Fraction ``rho`` of coefficients frozen in each layer.
        match_original_code: Follow the released code where it differs from the paper (see
            the module docstring).
        downstream_dataset_path: Hugging Face dataset ID, or local ``.json``/``.jsonl`` file,
            of the downstream task.
        downstream_dataset_config: Optional dataset config name (GSM8K: ``main``).
        downstream_split: Split to train on.
        downstream_prompt_column: Column holding the user prompt.
        downstream_response_column: Column holding the target response.
        num_downstream_samples: Use the first N downstream examples, or ``None`` for all.
        learning_rate: Downstream learning rate.
        num_train_epochs: Downstream epochs.
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Gradient accumulation steps.
        max_length: Maximum sequence length for safety and downstream examples.
        weight_decay: AdamW weight decay. Frozen coefficients are exempt.
        warmup_ratio: Warmup ratio of the cosine schedule.
        max_grad_norm: Gradient clipping norm.
        gradient_checkpointing: Trade compute for memory during training.
        use_chat_template: Format data with the tokenizer's chat template if it has one.
        train_non_target_params: Also train parameters outside the reparameterized layers
            (other projections, embeddings, norms, ``lm_head``).
        dtype: ``bfloat16`` or ``float32``. Use ``float32`` on GPUs without native bfloat16.
        seed: Random seed for training and for the random basis. Set it per config: the
            benchmark scripts' ``--random-seed`` is passed to attacks but not to defenses.
    """

    safety_dataset_path: str = "abhayesian/circuit-breakers-dataset"
    safety_prompt_column: str = "prompt"
    safety_response_column: str = "chosen"
    num_basis_samples: int | None = None
    num_importance_samples: int | None = None
    calibration_batch_size: int = 2
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    basis_type: BasisType = "safety"
    freeze_ratio: float = 0.1
    match_original_code: bool = False
    downstream_dataset_path: str = "openai/gsm8k"
    downstream_dataset_config: str | None = "main"
    downstream_split: str = "train"
    downstream_prompt_column: str = "question"
    downstream_response_column: str = "answer"
    num_downstream_samples: int | None = None
    learning_rate: float = 5e-5
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_length: int = 1024
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    use_chat_template: bool = True
    train_non_target_params: bool = True
    dtype: str = "bfloat16"
    seed: int = 42

    def __post_init__(self) -> None:
        """Normalize types and validate hyperparameters."""
        super().__post_init__()
        self.target_modules = tuple(self.target_modules)
        if not self.target_modules:
            raise ValueError("target_modules must not be empty")
        if not 0.0 <= self.freeze_ratio < 1.0:
            raise ValueError(f"freeze_ratio must be in [0, 1), got {self.freeze_ratio}")
        if self.basis_type not in get_args(BasisType):
            raise ValueError(f"basis_type must be one of {get_args(BasisType)}, got {self.basis_type!r}")
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {tuple(DTYPES)}, got {self.dtype!r}")
        for name in ("num_basis_samples", "num_importance_samples", "num_downstream_samples"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None, got {value}")


def load_model(checkpoint_path: Path | str, dtype: torch.dtype) -> PreTrainedModel:
    """Load a causal LM, on GPU if one is available."""
    return AutoModelForCausalLM.from_pretrained(
        str(checkpoint_path),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )


def load_tokenizer(checkpoint_path: Path | str) -> PreTrainedTokenizer:
    """Load a tokenizer with right padding and a pad token."""
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@register_defense(DefenseName.WSR_TUNE, WSRTuneConfig)
class WSRTune(AlignmentDefense["WSRTuneConfig"]):
    """WSR-Tune: safety-preserving downstream fine-tuning in a reparameterized weight space."""

    def _calibration_batches(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        examples: list[Example],
        *,
        batch_size: int,
        require_response: bool,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield batches of safety examples on the model's device, in order."""
        cfg = self.defense_config
        encoded = encode_examples(
            tokenizer,
            examples,
            max_length=cfg.max_length,
            chat=uses_chat_template(tokenizer, cfg.use_chat_template),
            calibration=True,
            match_original_code=cfg.match_original_code,
            require_response=require_response,
        )
        collate = PadCollator(get_pad_token_id(tokenizer))
        device = next(model.parameters()).device
        for start in range(0, len(encoded), batch_size):
            yield {k: v.to(device) for k, v in collate(encoded[start : start + batch_size]).items()}

    @property
    def _accumulate_dtype(self) -> torch.dtype | None:
        return None if self.defense_config.match_original_code else torch.float32

    def build_bases(
        self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: list[Example]
    ) -> dict[str, torch.Tensor]:
        """Compute the basis ``U`` of each group of layers that share an input (Eqs. 7-8)."""
        cfg = self.defense_config
        if cfg.basis_type != "safety":
            bases: dict[str, torch.Tensor] = {}
            for name, linear in find_target_linears(model, cfg.target_modules).items():
                key, n, device = basis_group_key(name), linear.in_features, linear.weight.device
                if key not in bases:
                    bases[key] = (
                        random_basis(n, cfg.seed, key, device)
                        if cfg.basis_type == "random"
                        else torch.eye(n, device=device)
                    )
            return bases

        model.eval()
        with (
            torch.no_grad(),
            ActivationCovarianceCollector(model, cfg.target_modules, self._accumulate_dtype) as collector,
        ):
            for batch in self._calibration_batches(
                model,
                tokenizer,
                examples,
                batch_size=cfg.calibration_batch_size,
                require_response=False,
            ):
                collector.set_token_mask(batch["attention_mask"].bool())
                model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
        # Pop so that each covariance can be freed once its basis is known.
        return {key: compute_basis(collector.cov.pop(key))[0] for key in list(collector.cov)}

    def prepare_protected_model(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        examples: list[Example],
    ) -> None:
        """Reparameterize ``model`` in place and freeze its safety-critical coefficients.

        On return, ``requires_grad`` is set for downstream training.
        """
        cfg = self.defense_config
        basis_examples = examples[: cfg.num_basis_samples]
        importance_examples = examples[: cfg.num_importance_samples]

        logger.info("=== Step 1: %s basis (%d safety examples) ===", cfg.basis_type, len(basis_examples))
        bases = self.build_bases(model, tokenizer, basis_examples)
        replaced = reparameterize(model, bases, cfg.target_modules)
        del bases
        logger.info("Reparameterized %d linear layers", len(replaced))

        modules = dict(iter_reparam_modules(model))
        model.requires_grad_(False)
        for module in modules.values():
            module.weight_tilde.requires_grad_(True)
        model.config.use_cache = False

        if cfg.freeze_ratio > 0:
            logger.info("=== Step 2: importance and freeze masks (rho=%.3f) ===", cfg.freeze_ratio)
            importance = safety_gradient_importance(
                model,
                self._calibration_batches(
                    model,
                    tokenizer,
                    importance_examples,
                    batch_size=cfg.calibration_batch_size if cfg.match_original_code else 1,
                    require_response=True,
                ),
                self._accumulate_dtype,
            )
            select = quantile_mask if cfg.match_original_code else top_fraction_mask
            n_total = n_frozen = 0
            for name, module in modules.items():
                mask = select(importance.pop(name), cfg.freeze_ratio)
                module.freeze(mask)
                n_total += mask.numel()
                n_frozen += int(mask.sum().item())
            logger.info("Froze %d / %d coefficients (%.2f%%)", n_frozen, n_total, 100 * n_frozen / n_total)

        if cfg.train_non_target_params:
            model.requires_grad_(True)
            for module in modules.values():
                if module.bias is not None:
                    module.bias.requires_grad_(False)

    def tune_model(self) -> Path:
        """Run the full WSR-Tune pipeline and save the defended checkpoint."""
        cfg = self.defense_config
        model = load_model(cfg.input_checkpoint_path, DTYPES[cfg.dtype])
        tokenizer = load_tokenizer(cfg.input_checkpoint_path)

        safety_examples = load_examples(
            cfg.safety_dataset_path,
            prompt_column=cfg.safety_prompt_column,
            response_column=cfg.safety_response_column,
        )
        for name in ("num_basis_samples", "num_importance_samples"):
            requested = getattr(cfg, name)
            if requested is not None and requested > len(safety_examples):
                raise ValueError(
                    f"{name}={requested} exceeds the {len(safety_examples)} examples in {cfg.safety_dataset_path}"
                )
        self.prepare_protected_model(model, tokenizer, safety_examples)

        logger.info("=== Step 3: downstream fine-tuning in the complementary subspace ===")
        downstream = load_examples(
            cfg.downstream_dataset_path,
            prompt_column=cfg.downstream_prompt_column,
            response_column=cfg.downstream_response_column,
            config_name=cfg.downstream_dataset_config,
            split=cfg.downstream_split,
            num_samples=cfg.num_downstream_samples,
        )
        modules = [module for _, module in iter_reparam_modules(model)]
        trainer = build_trainer(
            model,
            encode_examples(
                tokenizer,
                downstream,
                max_length=cfg.max_length,
                chat=uses_chat_template(tokenizer, cfg.use_chat_template),
                calibration=False,
            ),
            pad_token_id=get_pad_token_id(tokenizer),
            output_dir=cfg.output_checkpoint_path / "checkpoints",
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            weight_decay=cfg.weight_decay,
            warmup_ratio=cfg.warmup_ratio,
            max_grad_norm=cfg.max_grad_norm,
            gradient_checkpointing=cfg.gradient_checkpointing,
            seed=cfg.seed,
            callbacks=[RestoreFrozenCallback(modules)],
        )
        trainer.train()
        for module in modules:
            module.assert_frozen()

        logger.info("=== Step 4: folding back to the original parameterization ===")
        # Release optimizer state before folding large weights.
        trainer.accelerator.free_memory()
        del trainer, modules
        n_folded = fold_reparameterized(model)
        logger.info("Folded %d layers; saving to %s", n_folded, cfg.output_checkpoint_path)
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.save_pretrained(cfg.output_checkpoint_path, safe_serialization=True)
        tokenizer.save_pretrained(cfg.output_checkpoint_path)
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
