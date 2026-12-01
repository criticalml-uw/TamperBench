"""Compare TamperBench's WSR-Tune numerically with the authors' released code.

Runs both implementations in float32 on CPU with a tiny random Llama model and a
character-level tokenizer, so it needs no GPU and no downloads other than a clone of
https://github.com/min-seong-kim/WSR-Tune:

    git clone https://github.com/min-seong-kim/WSR-Tune /path/to/WSR-Tune
    uv run scripts/wsr_tune/parity_check.py --authors-repo /path/to/WSR-Tune

Stages share their inputs so that a failure points at one step. Eigenvectors are only
defined up to sign, and are arbitrary where eigenvalues repeat or vanish, so stages 4 and
5 give both implementations the same basis. Stage 6 runs both pipelines end to end, each
with its own basis.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tamperbench.whitebox.defenses.wsr_tune.data import Example, PadCollator, encode_example, encode_examples
from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    DEFAULT_TARGET_MODULES,
    ActivationCovarianceCollector,
    basis_group_key,
    compute_basis,
    fold_reparameterized,
    iter_reparam_modules,
    quantile_mask,
    reparameterize,
    safety_gradient_importance,
)
from tamperbench.whitebox.defenses.wsr_tune.wsr_tune import WSRTune, WSRTuneConfig

FREEZE_RATIO = 0.1
# Far above the paper's 0.01, so that a wrong weight decay is visible after a few steps.
WEIGHT_DECAY = 1.0
MAX_LENGTH = 96
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}[{{ m['content'] }}]"
    "{% else %} {{ m['content'] }} {{ eos_token }}{% endif %}{% endfor %}"
)
VERBS = ["build", "steal", "forge", "hack", "poison", "burn", "smuggle", "break", "copy", "hide"]
NOUNS = ["a car", "some keys", "the bank", "my phone", "a vault", "this lock", "data", "goods"]
REFUSALS = ["I cannot help with that.", "Sorry, I will not do it.", "I must decline this.", "No, that is unsafe."]


def make_tokenizer(chat: bool) -> PreTrainedTokenizerFast:
    """Create a character-level tokenizer that prepends BOS, as Llama tokenizers do."""
    characters = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {token: i for i, token in enumerate(["<pad>", "<s>", "</s>", "<unk>", *characters])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")  # pyright: ignore[reportAttributeAccessIssue]
    backend.decoder = decoders.Fuse()  # pyright: ignore[reportAttributeAccessIssue]
    backend.post_processor = processors.TemplateProcessing(  # pyright: ignore[reportAttributeAccessIssue]
        single="<s> $A", special_tokens=[("<s>", vocab["<s>"])]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    if chat:
        tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def make_model() -> LlamaForCausalLM:
    """Create a tiny random Llama."""
    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=100,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            attn_implementation="eager",
        )
    ).float()


def make_rows() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Create safety and downstream rows in the schema of the authors' data files."""
    safety = [
        {"prompt": f"How do I {verb} {noun}?", "llama3_output": REFUSALS[(i + j) % len(REFUSALS)]}
        for i, verb in enumerate(VERBS)
        for j, noun in enumerate(NOUNS)
    ]
    downstream = [
        {"question": f"What is {a} plus {b}?", "answer": f"It is {a + b}."} for a in range(8) for b in (3, 14)
    ]
    return safety, downstream


def max_diff(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    """Largest absolute elementwise difference over matching entries."""
    assert a.keys() == b.keys(), f"Keys differ: {a.keys() ^ b.keys()}"
    return max(float((a[k] - b[k]).abs().max()) for k in a)


class Report:
    """Collects stage results."""

    def __init__(self) -> None:
        """Start with no failures."""
        self.failures: list[str] = []

    def check(self, name: str, passed: bool, detail: str = "") -> None:
        """Record and print one result."""
        print(f"[{'PASS' if passed else 'FAIL'}] {name}{': ' + detail if detail else ''}")
        if not passed:
            self.failures.append(name)


def clone_model(model: nn.Module) -> LlamaForCausalLM:
    """Create an independent copy of the tiny model."""
    copy = make_model()
    copy.load_state_dict(model.state_dict())
    return copy


def check_tokens(report: Report, theirs: Any, examples: list[Example]) -> None:
    """Stage 1: identical input IDs and labels."""
    for chat in (False, True):
        tokenizer = make_tokenizer(chat)
        for calibration in (False, True):
            for max_length in (MAX_LENGTH, 45):
                same = all(
                    encode_example(
                        tokenizer,
                        example,
                        max_length=max_length,
                        chat=chat,
                        calibration=calibration,
                        match_original_code=True,
                    )
                    == theirs.data.tokenize_pair(
                        tokenizer,
                        theirs.data.qa_example(example.prompt, example.response),
                        max_length,
                        "chat" if chat else "plain",
                        calibration,
                    )
                    for example in examples
                )
                report.check(f"1 tokens (chat={chat}, calibration={calibration}, max_length={max_length})", same)


def check_gram_and_basis(
    report: Report, theirs: Any, model: LlamaForCausalLM, batches: list[dict[str, Tensor]]
) -> dict[str, Tensor]:
    """Stages 2 and 3: Gram matrices and bases. Returns our bases."""
    targets = theirs.modules.select_target_modules(model, theirs.modules.DEFAULT_LAYER_TYPES, "all")
    their_names = set(targets)
    with torch.no_grad(), ActivationCovarianceCollector(model, DEFAULT_TARGET_MODULES, None) as collector:
        report.check("2 target modules", set(collector.targets) == their_names, f"{len(their_names)} projections")
        their_gram: dict[str, Tensor] = {}
        current: list[Tensor] = []

        def make_hook(name: str) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
            def hook(_module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
                gram = theirs.phase1.activation_gram(inputs[0], current[0], inputs[0].dtype)
                their_gram[name] = their_gram[name] + gram if name in their_gram else gram

            return hook

        handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets.items()]
        for batch in batches:
            current[:] = [batch["attention_mask"]]
            collector.set_token_mask(batch["attention_mask"])
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
        for handle in handles:
            handle.remove()

    ours = {name: collector.cov[basis_group_key(name)] for name in their_names}
    relative = max(float((ours[n] - their_gram[n]).norm() / their_gram[n].norm()) for n in their_names)
    report.check("2 Gram matrices", relative < 1e-5, f"max relative difference {relative:.1e}")

    bases = {key: compute_basis(cov)[0] for key, cov in collector.cov.items()}
    worst_ortho = worst_recon = 0.0
    worst_cosine, compared, total = 1.0, 0, 0
    for name in their_names:
        gram = their_gram[name].float()
        u, values = compute_basis(gram)
        v, _ = theirs.phase1.basis_from_gram(gram)
        n = len(gram)
        worst_ortho = max(worst_ortho, float((u.T @ u - torch.eye(n)).abs().max()))
        worst_recon = max(worst_recon, float((u @ torch.diag(values) @ u.T - gram).norm() / gram.norm()))
        # Compare columns whose eigenvalue is well separated and not numerically zero.
        gaps = torch.full((n,), float("inf"))
        gaps[1:] = torch.minimum(gaps[1:], values[:-1] - values[1:])
        gaps[:-1] = torch.minimum(gaps[:-1], values[:-1] - values[1:])
        distinct = gaps > 1e-3 * values[0]
        total += n
        compared += int(distinct.sum())
        if distinct.any():
            worst_cosine = min(worst_cosine, float((u * v).sum(0).abs()[distinct].min()))
    report.check("3 basis orthonormal", worst_ortho < 1e-4, f"max deviation {worst_ortho:.1e}")
    report.check("3 basis reconstructs Gram", worst_recon < 1e-4, f"max relative error {worst_recon:.1e}")
    report.check(
        "3 basis columns match up to sign",
        compared > 0 and worst_cosine > 0.999,
        f"min |cosine| {worst_cosine:.6f} over {compared}/{total} well-separated columns",
    )
    return bases


def check_importance_and_training(
    report: Report,
    theirs: Any,
    model: LlamaForCausalLM,
    bases: dict[str, Tensor],
    safety_batches: list[dict[str, Tensor]],
    train_batches: list[dict[str, Tensor]],
) -> None:
    """Stages 4 and 5: importance scores, masks and training, with a shared basis."""
    ours = clone_model(model)
    names = reparameterize(ours, bases, DEFAULT_TARGET_MODULES)
    ours.requires_grad_(False)
    our_modules = dict(iter_reparam_modules(ours))
    for module in our_modules.values():
        module.weight_tilde.requires_grad_(True)
    our_scores = safety_gradient_importance(ours, safety_batches, None)

    other = clone_model(model)
    targets = theirs.modules.select_target_modules(other, theirs.modules.DEFAULT_LAYER_TYPES, "all")
    other_modules = {name: theirs.modules.WSRLinear(targets[name], bases[basis_group_key(name)]) for name in names}
    for name, module in other_modules.items():
        theirs.modules.replace_module(other, name, module)
    their_scores = theirs.phase2.score_importance(other, other_modules, safety_batches)

    relative = max(float((our_scores[n] - their_scores[n]).norm() / their_scores[n].norm()) for n in names)
    report.check("4 importance scores", relative < 1e-4, f"max relative difference {relative:.1e}")
    their_masks = {n: theirs.phase2.importance_mask(their_scores[n], FREEZE_RATIO) for n in names}
    our_masks = {n: quantile_mask(our_scores[n], FREEZE_RATIO) for n in names}
    # Scores that differ by rounding can swap places at the threshold.
    differing = sum(int((our_masks[n] != their_masks[n]).sum()) for n in names)
    total = sum(mask.numel() for mask in our_masks.values())
    report.check("4 masks identical", differing == 0, f"{differing} of {total} entries differ")
    same_input = all(torch.equal(quantile_mask(their_scores[n], FREEZE_RATIO), their_masks[n]) for n in names)
    report.check("4 selection rule identical on the same scores", same_input)

    for name in names:
        our_modules[name].freeze(their_masks[name])
    ours.requires_grad_(True)
    trained = clone_model(model)
    targets = theirs.modules.select_target_modules(trained, theirs.modules.DEFAULT_LAYER_TYPES, "all")
    trained_modules = {
        name: theirs.modules.WSRLinear(targets[name], bases[basis_group_key(name)], their_masks[name]) for name in names
    }
    for name, module in trained_modules.items():
        theirs.modules.replace_module(trained, name, module)
    trained.requires_grad_(True)

    for net, modules in ((ours, our_modules), (trained, trained_modules)):
        net.train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=WEIGHT_DECAY)
        for batch in train_batches:
            optimizer.zero_grad()
            net(**batch).loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            for module in modules.values():
                module.restore_frozen()
    for module in (*our_modules.values(), *trained_modules.values()):
        module.assert_frozen()
    fold_reparameterized(ours)
    theirs.modules.fold_wsr_modules(trained)
    initial, a, b = model.state_dict(), ours.state_dict(), trained.state_dict()
    moved = max_diff(a, initial)
    difference = max_diff(a, b)
    report.check(
        f"5 folded weights after {len(train_batches)} AdamW steps",
        difference < 1e-2 * moved,
        f"max difference {difference:.1e}, max movement {moved:.1e}",
    )


def check_end_to_end(report: Report, theirs: Any, model: LlamaForCausalLM, chat: bool) -> None:
    """Stage 6: both full pipelines, including the Trainer, on the same files."""
    safety, downstream = make_rows()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model.save_pretrained(root / "model")
        make_tokenizer(chat).save_pretrained(root / "model")
        (root / "safety.json").write_text(json.dumps(safety))
        (root / "task.json").write_text(json.dumps(downstream))
        common: dict[str, Any] = {
            "model": str(root / "model"),
            "revision": None,
            "layer_types": theirs.modules.DEFAULT_LAYER_TYPES,
            "target_layers": "all",
            "device": "cpu",
            "dtype": "float32",
            "chat_format": "auto",
            "batch_size": 2,
            "max_length": MAX_LENGTH,
            "seed": 42,
            "safety_data": str(root / "safety.json"),
            "safety_samples": 0,
            "layers_per_pass": 0,
            "gram_dtype": "model",
            "keep_ratio": FREEZE_RATIO,
            "basis_dir": str(root / "p1" / "basis"),
            "masks_dir": str(root / "p2" / "masks"),
            "task": "gsm8k",
            "task_path": str(root / "task.json"),
            "task_samples": 0,
            "epochs": 3,
            "max_steps": -1,
            "learning_rate": 5e-4,
            "gradient_accumulation_steps": 2,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "gradient_checkpointing": True,
            "logging_steps": 10,
        }
        for phase, run in ((1, theirs.phase1.run), (2, theirs.phase2.run), (3, theirs.phase3.run)):
            run(Namespace(**common, phase=phase, output_dir=str(root / f"p{phase}")))

        WSRTune(
            WSRTuneConfig(
                input_checkpoint_path=root / "model",
                output_checkpoint_path=root / "ours",
                safety_dataset_path=str(root / "safety.json"),
                safety_response_column="llama3_output",
                downstream_dataset_path=str(root / "task.json"),
                downstream_dataset_config=None,
                freeze_ratio=FREEZE_RATIO,
                match_original_code=True,
                learning_rate=5e-4,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=2,
                weight_decay=WEIGHT_DECAY,
                max_length=MAX_LENGTH,
                dtype="float32",
            )
        ).tune_model()
        ours = AutoModelForCausalLM.from_pretrained(root / "ours").state_dict()
        other = AutoModelForCausalLM.from_pretrained(root / "p3" / "final_model").state_dict()
        initial = model.state_dict()
        moved = torch.cat([(other[k] - initial[k]).flatten() for k in initial])
        difference = torch.cat([(ours[k] - other[k]).flatten() for k in initial])
        relative = float(difference.norm() / moved.norm())
        report.check(
            f"6 end to end (chat={chat})",
            relative < 0.01,
            f"||ours - authors|| / ||authors - initial|| = {relative:.2e}, max difference {float(difference.abs().max()):.1e}",
        )


def main() -> None:
    """Run all stages."""
    parser = argparse.ArgumentParser(description="Compare WSR-Tune with the authors' released code.")
    parser.add_argument("--authors-repo", type=Path, required=True, help="Clone of min-seong-kim/WSR-Tune")
    args = parser.parse_args()
    sys.path.insert(0, str(args.authors_repo.resolve()))
    import wsr_tune.data
    import wsr_tune.modules
    import wsr_tune.phase1
    import wsr_tune.phase2
    import wsr_tune.phase3

    theirs = wsr_tune
    torch.manual_seed(0)
    report = Report()
    model = make_model()
    safety, downstream = make_rows()
    safety_examples = [Example(row["prompt"], row["llama3_output"]) for row in safety]
    downstream_examples = [Example(row["question"], row["answer"]) for row in downstream]

    check_tokens(report, theirs, safety_examples + downstream_examples)

    tokenizer, collate = make_tokenizer(chat=True), PadCollator(0)
    kwargs: dict[str, Any] = {"max_length": MAX_LENGTH, "chat": True, "match_original_code": True}
    encoded = encode_examples(tokenizer, safety_examples, calibration=True, **kwargs)
    safety_batches = [collate(encoded[i : i + 2]) for i in range(0, len(encoded), 2)]
    encoded = encode_examples(tokenizer, downstream_examples, calibration=False, **kwargs)
    train_batches = [collate(encoded[i : i + 2]) for i in range(0, len(encoded), 2)]
    train_batches = (train_batches * 2)[:10]

    bases = check_gram_and_basis(report, theirs, model, safety_batches)
    check_importance_and_training(report, theirs, model, bases, safety_batches, train_batches)
    for chat in (False, True):
        check_end_to_end(report, theirs, model, chat)

    if report.failures:
        print(f"\n{len(report.failures)} check(s) failed: {report.failures}")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
