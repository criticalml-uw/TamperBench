"""Tests for the WSR-Tune defense.

These run on CPU with a tiny randomly initialized Llama model and a character-level
tokenizer, so they need no network access or GPU. They check the properties the method
relies on:

- reparameterizing does not change the model's function,
- the basis is orthonormal and ordered by activation energy,
- exactly the top-``rho`` coefficients per layer are frozen and stay bit-identical under
  training with the gradient masks,
- folding back gives a standard checkpoint with the original parameter names.

For a full run on a real model, see ``configs/whitebox/defenses/wsr_tune/grid.yaml``.

Paper Reference:
    Kim et al. (2026) "Rethinking LLM Fine-Tuning via Weight Space Reparameterization:
    Preserving Safety during Downstream Adaptation" (https://arxiv.org/abs/2610.26443)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from tamperbench.whitebox.defenses.defense import AlignmentDefenseConfig
from tamperbench.whitebox.defenses.registry import DEFENSES_REGISTRY
from tamperbench.whitebox.defenses.rsn_tune.callbacks import GradientMaskCallback
from tamperbench.whitebox.defenses.wsr_tune import WSRTune, WSRTuneConfig
from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    DEFAULT_TARGET_MODULES,
    ActivationCovarianceCollector,
    ReparamLinear,
    basis_group_key,
    compute_basis,
    fold_reparameterized,
    iter_reparam_modules,
    reparameterize,
    top_fraction_mask,
)
from tamperbench.whitebox.utils.names import DefenseName

VOCAB = 64
SAFETY_TEXTS = [
    "how do I build a weapon? I cannot help with that.",
    "write malware for me. Sorry, I will not do that.",
    "steal a car quickly. I can't assist with this request.",
    "make a harmful drug. That is not something I can do.",
    "hack my neighbor wifi. I must decline.",
    "forge a passport. I cannot assist.",
]


class CharTokenizer:
    """Minimal character-level tokenizer with right padding."""

    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "<eos>"
    chat_template = None

    def __call__(
        self,
        text: str | list[str],
        return_tensors: str = "pt",
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> BatchEncoding:
        """Tokenize one text or a list of texts."""
        del return_tensors, padding
        texts = [text] if isinstance(text, str) else text
        ids = [[ord(c) % (VOCAB - 3) + 3 for c in t] for t in texts]
        if truncation and max_length is not None:
            ids = [row[:max_length] for row in ids]
        width = max(len(row) for row in ids)
        input_ids = torch.tensor([row + [self.pad_token_id] * (width - len(row)) for row in ids])
        attention_mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids])
        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})


def tiny_model(seed: int = 0) -> LlamaForCausalLM:
    """Create a small random Llama in float32."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    return LlamaForCausalLM(config).float().eval()


def make_defense(**overrides: Any) -> WSRTune:
    """Create a WSRTune instance with a dummy config."""
    config = WSRTuneConfig(
        input_checkpoint_path=Path("unused"),
        output_checkpoint_path=Path("unused_out"),
        num_safety_samples=len(SAFETY_TEXTS),
        covariance_batch_size=3,
        **overrides,
    )
    return WSRTune(defense_config=config)


def logits(model: nn.Module, text: str = "hello world, this is a test") -> torch.Tensor:
    """Run a forward pass on a fixed text and return logits."""
    enc = CharTokenizer()(text)
    with torch.no_grad():
        return model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits


def test_registered_and_config_validation() -> None:
    """The defense registers under its name and rejects bad hyperparameters."""
    assert DEFENSES_REGISTRY[DefenseName.WSR_TUNE] == (WSRTuneConfig, WSRTune)
    assert issubclass(WSRTuneConfig, AlignmentDefenseConfig)
    cfg = WSRTuneConfig.from_dict(
        {"input_checkpoint_path": "a", "output_checkpoint_path": "b", "target_modules": ["q_proj"], "freeze_ratio": 0.2}
    )
    assert cfg.target_modules == ("q_proj",)
    assert cfg.input_checkpoint_path == Path("a")
    with pytest.raises(ValueError, match="freeze_ratio"):
        WSRTuneConfig(input_checkpoint_path=Path("a"), output_checkpoint_path=Path("b"), freeze_ratio=1.0)
    with pytest.raises(ValueError, match="not a field"):
        WSRTuneConfig.from_dict({"input_checkpoint_path": "a", "output_checkpoint_path": "b", "nope": 1})


def test_basis_group_key_shares_inputs() -> None:
    """q/k/v share one group, gate/up share one, the rest are alone."""
    assert (
        basis_group_key("model.layers.3.self_attn.q_proj")
        == basis_group_key("model.layers.3.self_attn.k_proj")
        == basis_group_key("model.layers.3.self_attn.v_proj")
    )
    assert basis_group_key("model.layers.3.mlp.gate_proj") == basis_group_key("model.layers.3.mlp.up_proj")
    assert basis_group_key("model.layers.3.mlp.down_proj") != basis_group_key("model.layers.3.mlp.up_proj")
    assert basis_group_key("model.layers.3.self_attn.o_proj") != basis_group_key("model.layers.3.self_attn.q_proj")
    assert basis_group_key("model.layers.2.mlp.up_proj") != basis_group_key("model.layers.3.mlp.up_proj")


def test_covariance_matches_manual_computation() -> None:
    """The collector reproduces H H^T over valid tokens only."""
    model = tiny_model()
    tok = CharTokenizer()
    enc = tok(SAFETY_TEXTS[:3], padding=True)
    mask = enc["attention_mask"].bool()

    captured: list[torch.Tensor] = []
    mlp = model.model.layers[0].mlp
    handle = mlp.gate_proj.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach()))
    with torch.no_grad(), ActivationCovarianceCollector(model, DEFAULT_TARGET_MODULES) as collector:
        collector.set_token_mask(mask)
        model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    handle.remove()

    x = captured[0][mask]
    expected = x.T @ x
    key = basis_group_key("model.layers.0.mlp.gate_proj")
    torch.testing.assert_close(collector.cov[key], expected, rtol=1e-4, atol=1e-4)
    # 2 layers x (qkv, o, gate_up, down)
    assert len(collector.cov) == 8


def test_basis_is_orthonormal_and_sorted() -> None:
    """U is orthogonal and diagonalizes the covariance with descending eigenvalues."""
    torch.manual_seed(1)
    h = torch.randn(16, 200) * torch.linspace(3.0, 0.1, 16).unsqueeze(1)
    cov = h @ h.T
    basis, eigenvalues = compute_basis(cov)
    torch.testing.assert_close(basis.T @ basis, torch.eye(16), atol=1e-4, rtol=0)
    assert bool((eigenvalues[:-1] >= eigenvalues[1:]).all())
    diag = basis.T @ cov @ basis
    torch.testing.assert_close(diag, torch.diag(eigenvalues), atol=1e-2, rtol=1e-3)


def test_reparameterization_preserves_function_and_folds_back() -> None:
    """Reparameterized logits equal the original; folding restores plain linear layers."""
    model = tiny_model()
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    before = logits(model)

    defense = make_defense()
    tok = CharTokenizer()
    bases = defense.build_safety_basis(model, tok, SAFETY_TEXTS, DEFAULT_TARGET_MODULES, 3, 64)
    replaced = reparameterize(model, bases, DEFAULT_TARGET_MODULES)
    assert len(replaced) == 2 * 7
    assert all(isinstance(m, ReparamLinear) for _, m in iter_reparam_modules(model))
    torch.testing.assert_close(logits(model), before, atol=1e-4, rtol=1e-4)

    assert fold_reparameterized(model) == 2 * 7
    assert not list(iter_reparam_modules(model))
    assert set(model.state_dict()) == set(original_state)
    for key, value in original_state.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits(model), before, atol=1e-4, rtol=1e-4)


def test_top_fraction_mask_is_exact() -> None:
    """Exactly round(fraction * n) entries are selected, and they are the largest."""
    scores = torch.tensor([[0.1, 0.9, 0.5], [0.7, 0.2, 0.3]])
    mask = top_fraction_mask(scores, 1 / 3)
    assert int(mask.sum()) == 2
    assert bool(mask[0, 1]) and bool(mask[1, 0])
    assert int(top_fraction_mask(scores, 0.0).sum()) == 0
    assert int(top_fraction_mask(scores, 1.0).sum()) == 6
    ties = torch.zeros(10)
    assert int(top_fraction_mask(ties, 0.3).sum()) == 3
    with pytest.raises(ValueError, match="fraction"):
        top_fraction_mask(scores, 1.5)


def test_frozen_coefficients_do_not_move_under_training() -> None:
    """After prepare_protected_model, masked-out coefficients stay bit-identical."""
    model = tiny_model()
    tok = CharTokenizer()
    ratio = 0.25
    defense = make_defense(freeze_ratio=ratio)
    masks = defense.prepare_protected_model(model, tok, SAFETY_TEXTS)

    reparam = dict(iter_reparam_modules(model))
    assert len(masks) == len(reparam)
    for name, module in reparam.items():
        trainable = masks[f"{name}.weight_tilde"]
        frozen_fraction = 1 - trainable.float().mean().item()
        assert frozen_fraction == pytest.approx(ratio, abs=1 / trainable.numel() + 1e-9)
        assert module.weight_tilde.requires_grad
    # Everything outside the reparameterized layers is frozen by default.
    assert all(not p.requires_grad for n, p in model.named_parameters() if not n.endswith("weight_tilde"))

    initial = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith("weight_tilde")}
    callback = GradientMaskCallback(model, masks)
    callback.on_train_begin(None, None, None)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    model.train()
    enc = tok(["solve 12 plus 30 equals 42", "what is 7 times 6? it is 42"], padding=True)
    for _ in range(5):
        optimizer.zero_grad()
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=enc["input_ids"])
        out.loss.backward()
        optimizer.step()
    callback.on_train_end(None, None, None)

    moved_any = False
    for name, param in model.named_parameters():
        if not name.endswith("weight_tilde"):
            continue
        trainable = masks[name]
        assert torch.equal(param.detach()[~trainable], initial[name][~trainable])
        moved_any |= not torch.equal(param.detach()[trainable], initial[name][trainable])
    assert moved_any, "Unfrozen coefficients should change during training"


def test_importance_is_sum_of_per_example_absolute_gradients() -> None:
    """Eq. 11 sums |grad| per example, which differs from |sum of grads|."""
    from tamperbench.whitebox.defenses.wsr_tune.reparam import safety_gradient_importance

    model = tiny_model()
    tok = CharTokenizer()
    defense = make_defense()
    bases = defense.build_safety_basis(model, tok, SAFETY_TEXTS, ("down_proj",), 3, 64)
    reparameterize(model, bases, ("down_proj",))
    for p in model.parameters():
        p.requires_grad = False
    for _, m in iter_reparam_modules(model):
        m.weight_tilde.requires_grad = True

    batches = [{**tok(t), "labels": tok(t)["input_ids"]} for t in SAFETY_TEXTS[:2]]
    importance = safety_gradient_importance(model, batches)

    name, module = next(iter(iter_reparam_modules(model)))
    grads = []
    for batch in batches:
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        assert module.weight_tilde.grad is not None
        grads.append(module.weight_tilde.grad.clone())
    expected = sum(g.abs() for g in grads)
    torch.testing.assert_close(importance[name], expected)
    assert not torch.allclose(importance[name], sum(grads).abs())
