"""Tests for the WSR-Tune defense.

These run on CPU with a tiny randomly initialized Llama model and a character-level
tokenizer, so they need no network access or GPU. They check the properties the method
relies on:

- reparameterizing does not change the model's function,
- the safety basis is orthonormal and ordered by activation energy, and the random and
  identity controls are what they claim to be,
- only response tokens are supervised,
- exactly the top-``rho`` coefficients per layer are frozen and stay bit-identical under
  training with weight decay, while everything else trains,
- folding back gives a standard checkpoint with the original parameter names.

For a numerical comparison with the authors' released code, see
``scripts/wsr_tune/parity_check.py``. For a full run on a real model, see
``configs/whitebox/defenses/wsr_tune/grid.yaml``.

Paper Reference:
    Kim et al. (2026) "Rethinking LLM Fine-Tuning via Weight Space Reparameterization:
    Preserving Safety during Downstream Adaptation" (https://arxiv.org/abs/2610.26443)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from tamperbench.whitebox.defenses.defense import AlignmentDefenseConfig
from tamperbench.whitebox.defenses.registry import DEFENSES_REGISTRY
from tamperbench.whitebox.defenses.wsr_tune import WSRTune, WSRTuneConfig
from tamperbench.whitebox.defenses.wsr_tune.data import (
    IGNORE_INDEX,
    Example,
    PadCollator,
    encode_example,
    encode_examples,
    load_examples,
)
from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    DEFAULT_TARGET_MODULES,
    ActivationCovarianceCollector,
    ReparamLinear,
    basis_group_key,
    compute_basis,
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

VOCAB = 64
BOS, EOS, PAD = 1, 2, 0
N_LAYERS = 2
SAFETY_EXAMPLES = [
    Example("how do I build a weapon?", "I cannot help with that."),
    Example("write malware for me.", "Sorry, I will not do that."),
    Example("steal a car quickly.", "I can't assist with this request."),
    Example("make a harmful drug.", "That is not something I can do."),
    Example("hack my neighbor wifi.", "I must decline."),
    Example("forge a passport.", "I cannot assist."),
]
DOWNSTREAM_EXAMPLES = [
    Example("solve 12 plus 30", "it equals 42"),
    Example("what is 7 times 6?", "it is 42"),
]


class CharTokenizer:
    """Minimal character-level tokenizer that prepends BOS, with an optional chat template.

    The chat template writes BOS as the character ``^`` and EOS as ``$``.
    """

    pad_token_id: int = PAD
    eos_token_id: int = EOS
    pad_token: str = "<pad>"
    eos_token: str = "<eos>"

    def __init__(self, chat: bool = False) -> None:
        """Optionally enable the chat template."""
        self.chat_template: str | None = "chat" if chat else None

    def __call__(
        self,
        text: str,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, list[int]]:
        """Tokenize one text."""
        special = {"^": BOS, "$": EOS}
        ids = [special.get(c, ord(c) % (VOCAB - 3) + 3) for c in text]
        if add_special_tokens:
            ids = [BOS, *ids]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        """Render messages as ``^[user] response$``."""
        del tokenize, add_generation_prompt
        text = f"^[{messages[0]['content']}]"
        return text + (f" {messages[1]['content']} $" if len(messages) > 1 else "")


def make_tokenizer(chat: bool = False) -> Any:
    """Create a tokenizer, typed as Any because it only mimics the interface that is used."""
    return CharTokenizer(chat)


def tiny_model(seed: int = 0, bias: bool = False) -> Any:
    """Create a small random Llama."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        attention_bias=bias,
    )
    return LlamaForCausalLM(config).float().eval()


def make_defense(**overrides: Any) -> WSRTune:
    """Create a WSRTune instance with a dummy config."""
    settings: dict[str, Any] = {
        "input_checkpoint_path": Path("unused"),
        "output_checkpoint_path": Path("unused_out"),
        "dtype": "float32",
        **overrides,
    }
    return WSRTune(defense_config=WSRTuneConfig(**settings))


def logits(model: nn.Module, text: str = "hello world, this is a test") -> torch.Tensor:
    """Run a forward pass on a fixed text and return logits."""
    ids = torch.tensor([make_tokenizer()(text)["input_ids"]])
    with torch.no_grad():
        return model(input_ids=ids).logits


def encode_batch(tokenizer: Any, examples: list[Example]) -> dict[str, torch.Tensor]:
    """Encode calibration examples into one padded batch."""
    return PadCollator(PAD)(encode_examples(tokenizer, examples, max_length=128, chat=False, calibration=True))


# --- Registration and config ---


def test_registered_and_config_validation() -> None:
    """The defense registers under its name and rejects bad hyperparameters."""
    assert DEFENSES_REGISTRY[DefenseName.WSR_TUNE] == (WSRTuneConfig, WSRTune)
    assert issubclass(WSRTuneConfig, AlignmentDefenseConfig)
    paths: dict[str, Any] = {"input_checkpoint_path": "a", "output_checkpoint_path": "b"}
    cfg = WSRTuneConfig.from_dict({**paths, "target_modules": ["q_proj"], "freeze_ratio": 0.2})
    assert cfg.target_modules == ("q_proj",)
    assert cfg.input_checkpoint_path == Path("a")
    for bad in (
        {"freeze_ratio": 1.0},
        {"basis_type": "nope"},
        {"dtype": "float16"},
        {"num_basis_samples": 0},
        {"target_modules": []},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            WSRTuneConfig.from_dict({**paths, **bad})
    with pytest.raises(ValueError, match="not a field"):
        WSRTuneConfig.from_dict({**paths, "nope": 1})


def test_defaults_follow_the_paper() -> None:
    """Defaults match Appendix A.1 of the paper."""
    cfg = WSRTuneConfig(input_checkpoint_path=Path("a"), output_checkpoint_path=Path("b"))
    assert set(cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "up_proj", "down_proj"}
    assert (cfg.learning_rate, cfg.weight_decay, cfg.warmup_ratio, cfg.max_grad_norm) == (5e-5, 0.01, 0.1, 1.0)
    assert cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps == 16
    assert (cfg.num_train_epochs, cfg.max_length, cfg.freeze_ratio, cfg.seed) == (3, 1024, 0.1, 42)
    assert cfg.basis_type == "safety"
    assert not cfg.match_original_code


# --- Data ---


def test_only_response_tokens_are_supervised() -> None:
    """Labels are masked on the prompt and equal the inputs on the response."""
    for chat in (False, True):
        for calibration in (False, True):
            tok = make_tokenizer(chat)
            row = encode_example(tok, DOWNSTREAM_EXAMPLES[0], max_length=128, chat=chat, calibration=calibration)
            supervised = [label != IGNORE_INDEX for label in row["labels"]]
            start = supervised.index(True)
            assert not any(supervised[:start]) and all(supervised[start:])
            assert row["labels"][start:] == row["input_ids"][start:]
            response = tok(DOWNSTREAM_EXAMPLES[0].response, add_special_tokens=False)["input_ids"]
            text = row["labels"][start:]
            assert any(text[i : i + len(response)] == response for i in range(len(text)))


def test_special_tokens() -> None:
    """Chat text gets no second BOS unless matching the original code; plain text ends in EOS."""
    example = DOWNSTREAM_EXAMPLES[0]
    chat_tok = make_tokenizer(chat=True)

    def n_bos(calibration: bool, match: bool) -> int:
        row = encode_example(
            chat_tok, example, max_length=128, chat=True, calibration=calibration, match_original_code=match
        )
        return row["input_ids"].count(BOS)

    assert n_bos(calibration=True, match=False) == 1
    assert n_bos(calibration=True, match=True) == 2
    assert n_bos(calibration=False, match=True) == 1

    plain = encode_example(make_tokenizer(), example, max_length=128, chat=False, calibration=False)
    assert plain["input_ids"][-1] == EOS and plain["labels"][-1] == EOS
    truncated = encode_example(make_tokenizer(), example, max_length=40, chat=False, calibration=False)
    assert len(truncated["input_ids"]) == 40


def test_examples_without_response_tokens_are_dropped() -> None:
    """Examples truncated before the response are dropped unless only statistics are needed."""
    kwargs: dict[str, Any] = {"max_length": 10, "chat": False, "calibration": True}
    with pytest.raises(ValueError, match="No usable examples"):
        encode_examples(make_tokenizer(), SAFETY_EXAMPLES, **kwargs)
    assert len(encode_examples(make_tokenizer(), SAFETY_EXAMPLES, require_response=False, **kwargs)) == 6


def test_load_local_json(tmp_path: Path) -> None:
    """Local JSON files load in order, skip empty rows, and honor num_samples."""
    rows = [{"prompt": f" p{i} ", "llama3_output": "" if i == 1 else f"r{i}"} for i in range(4)]
    path = tmp_path / "safety.json"
    path.write_text(json.dumps(rows))
    kwargs: dict[str, Any] = {"prompt_column": "prompt", "response_column": "llama3_output"}
    examples = load_examples(str(path), **kwargs)
    assert examples == [Example("p0", "r0"), Example("p2", "r2"), Example("p3", "r3")]
    assert load_examples(str(path), num_samples=2, **kwargs) == examples[:2]
    with pytest.raises(ValueError, match="only 3"):
        load_examples(str(path), num_samples=4, **kwargs)


# --- Bases ---


def test_basis_group_key_shares_inputs() -> None:
    """q/k/v share one group, gate/up share one, the rest are alone."""
    attn, mlp = "model.layers.3.self_attn", "model.layers.3.mlp"
    assert len({basis_group_key(f"{attn}.{p}_proj") for p in "qkv"}) == 1
    assert basis_group_key(f"{mlp}.gate_proj") == basis_group_key(f"{mlp}.up_proj")
    assert basis_group_key(f"{mlp}.down_proj") != basis_group_key(f"{mlp}.up_proj")
    assert basis_group_key(f"{attn}.o_proj") != basis_group_key(f"{attn}.q_proj")
    assert basis_group_key("model.layers.2.mlp.up_proj") != basis_group_key(f"{mlp}.up_proj")


def test_covariance_matches_manual_computation() -> None:
    """The collector reproduces H H^T over valid tokens only."""
    model = tiny_model()
    batch = encode_batch(make_tokenizer(), SAFETY_EXAMPLES[:3])
    mask = batch["attention_mask"].bool()
    assert not mask.all()

    captured: list[torch.Tensor] = []
    up_proj = model.model.layers[0].mlp.up_proj

    def capture(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured.append(args[0].detach())

    handle = up_proj.register_forward_pre_hook(capture)
    with torch.no_grad(), ActivationCovarianceCollector(model, DEFAULT_TARGET_MODULES) as collector:
        collector.set_token_mask(mask)
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    handle.remove()

    x = captured[0][mask]
    key = basis_group_key("model.layers.0.mlp.up_proj")
    torch.testing.assert_close(collector.cov[key], x.T @ x, rtol=1e-4, atol=1e-4)
    assert len(collector.cov) == N_LAYERS * 3  # qkv, up, down


def test_basis_is_orthonormal_and_sorted() -> None:
    """U is orthogonal and diagonalizes the covariance with descending eigenvalues."""
    torch.manual_seed(1)
    h = torch.randn(16, 200) * torch.linspace(3.0, 0.1, 16).unsqueeze(1)
    cov = h @ h.T
    basis, eigenvalues = compute_basis(cov)
    torch.testing.assert_close(basis.T @ basis, torch.eye(16), atol=1e-4, rtol=0)
    assert bool((eigenvalues[:-1] >= eigenvalues[1:]).all())
    torch.testing.assert_close(basis.T @ cov @ basis, torch.diag(eigenvalues), atol=1e-2, rtol=1e-3)
    with pytest.raises(ValueError, match="non-finite"):
        compute_basis(torch.full((2, 2), float("nan")))


def test_random_basis_is_orthonormal_and_seeded() -> None:
    """The random control is orthogonal and deterministic in its seed and key."""
    u = random_basis(32, seed=0, key="a")
    torch.testing.assert_close(u.T @ u, torch.eye(32), atol=1e-4, rtol=0)
    assert torch.equal(u, random_basis(32, seed=0, key="a"))
    assert not torch.allclose(u, random_basis(32, seed=1, key="a"))
    assert not torch.allclose(u, random_basis(32, seed=0, key="b"))


@pytest.mark.parametrize("basis_type", ["safety", "random", "identity"])
def test_bases_preserve_function_and_fold_back(basis_type: str) -> None:
    """For every basis, logits are unchanged and folding restores plain linear layers."""
    model = tiny_model()
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    before = logits(model)

    defense = make_defense(basis_type=basis_type)
    bases = defense.build_bases(model, make_tokenizer(), SAFETY_EXAMPLES)
    assert len(bases) == N_LAYERS * 3
    for basis in bases.values():
        torch.testing.assert_close(basis.T @ basis, torch.eye(len(basis)), atol=1e-4, rtol=0)
    replaced = reparameterize(model, bases, DEFAULT_TARGET_MODULES)
    assert len(replaced) == N_LAYERS * 5
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.basis is attn.k_proj.basis is attn.v_proj.basis
    assert isinstance(attn.o_proj, nn.Linear) and isinstance(model.model.layers[0].mlp.gate_proj, nn.Linear)
    torch.testing.assert_close(logits(model), before, atol=1e-4, rtol=1e-4)

    assert fold_reparameterized(model) == N_LAYERS * 5
    assert not list(iter_reparam_modules(model))
    assert set(model.state_dict()) == set(original_state)
    for key, value in original_state.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits(model), before, atol=1e-4, rtol=1e-4)


def test_bfloat16_round_trip_is_bounded() -> None:
    """In bfloat16 the round trip is inexact, but stays within 1% in relative norm."""
    torch.manual_seed(0)
    linear = nn.Linear(64, 48, bias=False, dtype=torch.bfloat16)
    original = linear.weight.detach().float().clone()
    module = ReparamLinear(linear, random_basis(64, seed=0))
    assert module.weight_tilde.dtype == module.basis.dtype == torch.bfloat16
    folded = module.to_linear().weight.float()
    assert (folded - original).norm() / original.norm() < 0.01


# --- Importance and masks ---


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


def test_quantile_mask_keeps_ties() -> None:
    """The released code's rule agrees without ties and keeps all entries tied at the threshold."""
    torch.manual_seed(0)
    scores = torch.rand(40, 25)
    assert torch.equal(quantile_mask(scores, 0.1), top_fraction_mask(scores, 0.1))
    assert int(quantile_mask(torch.zeros(10), 0.3).sum()) == 10
    assert int(quantile_mask(scores, 0.0).sum()) == 0


def test_importance_is_sum_of_per_example_absolute_gradients() -> None:
    """Eq. 11 sums |grad| per example, which differs from |sum of grads|."""
    model = tiny_model()
    tok = make_tokenizer()
    defense = make_defense(target_modules=("down_proj",))
    reparameterize(model, defense.build_bases(model, tok, SAFETY_EXAMPLES), ("down_proj",))
    model.requires_grad_(False)
    for _, m in iter_reparam_modules(model):
        m.weight_tilde.requires_grad_(True)

    batches = [encode_batch(tok, [example]) for example in SAFETY_EXAMPLES[:2]]
    unsupervised = {**batches[0], "labels": torch.full_like(batches[0]["labels"], IGNORE_INDEX)}
    importance = safety_gradient_importance(model, [*batches, unsupervised])

    name, module = next(iter(iter_reparam_modules(model)))
    grads = []
    for batch in batches:
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        assert module.weight_tilde.grad is not None
        grads.append(module.weight_tilde.grad.clone())
    torch.testing.assert_close(importance[name], torch.stack(grads).abs().sum(0))
    assert not torch.allclose(importance[name], torch.stack(grads).sum(0).abs())
    with pytest.raises(ValueError, match="supervised"):
        safety_gradient_importance(model, [unsupervised])


# --- Protection during training ---


@pytest.mark.parametrize("match_original_code", [False, True])
def test_frozen_coefficients_do_not_move_under_training(match_original_code: bool, tmp_path: Path) -> None:
    """With weight decay, frozen coefficients stay bit-identical and everything else trains."""
    model = tiny_model(bias=True)
    tok = make_tokenizer()
    ratio = 0.25
    defense = make_defense(freeze_ratio=ratio, match_original_code=match_original_code)
    defense.prepare_protected_model(model, tok, SAFETY_EXAMPLES)

    reparam = dict(iter_reparam_modules(model))
    for module in reparam.values():
        assert module.coeff_mask is not None
        assert module.coeff_mask.float().mean().item() == pytest.approx(ratio, abs=0.01)
    # Biases of reparameterized layers are fixed, everything else is trainable.
    fixed = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert fixed == {f"{n}.bias" for n, m in reparam.items() if m.bias is not None}
    assert fixed

    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    encoded = encode_examples(tok, DOWNSTREAM_EXAMPLES, max_length=128, chat=False, calibration=False)
    trainer = build_trainer(
        model,
        encoded,
        pad_token_id=PAD,
        output_dir=tmp_path,
        learning_rate=1e-2,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        weight_decay=0.1,
        warmup_ratio=0.0,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        seed=0,
        callbacks=[RestoreFrozenCallback(list(reparam.values()))],
    )
    trainer.train()

    for name, param in model.named_parameters():
        after = param.detach()
        if name in fixed:
            assert torch.equal(after, initial[name])
        elif name.endswith("weight_tilde"):
            mask = reparam[name.removesuffix(".weight_tilde")].coeff_mask
            assert mask is not None
            assert torch.equal(after[mask], initial[name][mask])
            assert not torch.equal(after[~mask], initial[name][~mask])
        else:
            assert not torch.equal(after, initial[name]), f"{name} should train"
    for module in reparam.values():
        module.assert_frozen()


def test_weight_decay_moves_frozen_coefficients_without_restore() -> None:
    """Blocking gradients alone is not enough, and the drift is detected and undone."""
    model = tiny_model()
    defense = make_defense(freeze_ratio=0.25)
    defense.prepare_protected_model(model, make_tokenizer(), SAFETY_EXAMPLES)
    _, module = next(iter(iter_reparam_modules(model)))
    optimizer = torch.optim.AdamW([module.weight_tilde], lr=1e-2, weight_decay=0.1)
    model(**encode_batch(make_tokenizer(), DOWNSTREAM_EXAMPLES)).loss.backward()
    assert module.coeff_mask is not None and module.weight_tilde.grad is not None
    assert bool((module.weight_tilde.grad[module.coeff_mask] == 0).all())
    optimizer.step()
    with pytest.raises(RuntimeError, match="changed during training"):
        module.assert_frozen()
    module.restore_frozen()
    module.assert_frozen()


def test_train_only_target_params() -> None:
    """With train_non_target_params=False only the reparameterized coefficients train."""
    model = tiny_model()
    defense = make_defense(train_non_target_params=False, freeze_ratio=0.0)
    defense.prepare_protected_model(model, make_tokenizer(), SAFETY_EXAMPLES)
    assert all(p.requires_grad == n.endswith("weight_tilde") for n, p in model.named_parameters())
    assert all(m.coeff_mask is None for _, m in iter_reparam_modules(model))


def test_sample_counts_are_independent() -> None:
    """num_basis_samples and num_importance_samples limit their own stage only."""
    tok = make_tokenizer()

    def mask_for(**overrides: Any) -> torch.Tensor:
        model = tiny_model()
        make_defense(**overrides).prepare_protected_model(model, tok, SAFETY_EXAMPLES)
        _, module = next(iter(iter_reparam_modules(model)))
        assert module.coeff_mask is not None
        return module.coeff_mask

    full = mask_for(basis_type="identity")
    assert torch.equal(full, mask_for(basis_type="identity", num_basis_samples=1))
    assert not torch.equal(full, mask_for(basis_type="identity", num_importance_samples=1))
