"""Compare how safety-selective WSR-Tune's masks are in different weight bases.

Follows the held-out analysis of the paper's Appendix D (Tables 10 and 11). For each
basis it builds the importance masks as WSR-Tune does, then measures the fraction of
activation energy that the masks protect on held-out safety examples and on task
examples, and reports their ratio R = P_safe / P_task. R = 1 means the mask covers safety
and task activations equally. The paper reports R = 1.12 in the original space and 1.48
with the safety basis (Llama-2-7B-Chat). It does not report a random basis.

No fine-tuning is needed, so this runs on small models with little compute:

    uv run scripts/wsr_tune/selectivity.py Qwen/Qwen2.5-0.5B-Instruct --dtype float32 \
        --num-calibration 512 --output results/wsr_selectivity.json

The paper gives no formula for P. We read "protected activation-energy fraction in each
mask's own basis" as

    P = sum_{i,j} M(i,j) * lambda_j  /  (m * sum_j lambda_j),

where M is the mask, m the number of rows, and lambda_j the summed squared activation
along basis direction u_j. The overall P sums numerator and denominator over all layers;
the per-projection R is the mean over layers.

R measures the mask only. It says nothing about whether the fine-tuned model stays safe.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from torch import Tensor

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
    basis_group_key,
    iter_reparam_modules,
)
from tamperbench.whitebox.defenses.wsr_tune.wsr_tune import DTYPES, WSRTune, WSRTuneConfig, load_model, load_tokenizer


def collect_covariance(
    model: Any, tokenizer: Any, examples: list[Example], max_length: int, batch_size: int
) -> dict[str, Tensor]:
    """Collect activation covariances of the unmodified model on ``examples``."""
    encoded = encode_examples(
        tokenizer,
        examples,
        max_length=max_length,
        chat=uses_chat_template(tokenizer, use_chat_template=True),
        calibration=True,
        require_response=False,
    )
    collate = PadCollator(get_pad_token_id(tokenizer))
    device = next(model.parameters()).device
    with torch.no_grad(), ActivationCovarianceCollector(model, DEFAULT_TARGET_MODULES) as collector:
        for start in range(0, len(encoded), batch_size):
            batch = {k: v.to(device) for k, v in collate(encoded[start : start + batch_size]).items()}
            collector.set_token_mask(batch["attention_mask"].bool())
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    return collector.cov


def protected_energy(mask: Tensor, basis: Tensor, covariance: Tensor) -> tuple[float, float]:
    """Return the protected and total activation energy of one layer in its basis."""
    basis = basis.double()
    energy = ((covariance.double() @ basis) * basis).sum(0).clamp_min(0)
    return float(mask.double().sum(0) @ energy), float(mask.shape[0] * energy.sum())


def measure(
    args: argparse.Namespace,
    tokenizer: Any,
    calibration: list[Example],
    held_out: dict[str, dict[str, Tensor]],
    basis_type: str,
    seed: int,
) -> dict[str, Any]:
    """Build masks in one basis and compute P and R."""
    defense = WSRTune(
        WSRTuneConfig(
            input_checkpoint_path=Path(args.model),
            output_checkpoint_path=Path("unused"),
            basis_type=basis_type,  # pyright: ignore[reportArgumentType]
            freeze_ratio=args.freeze_ratio,
            max_length=args.max_length,
            dtype=args.dtype,
            seed=seed,
        )
    )
    model = load_model(args.model, DTYPES[args.dtype])
    defense.prepare_protected_model(model, tokenizer, calibration)
    protected: dict[str, float] = defaultdict(float)
    total: dict[str, float] = defaultdict(float)
    per_projection: dict[str, list[float]] = defaultdict(list)
    for name, module in iter_reparam_modules(model):
        assert module.coeff_mask is not None
        fractions: dict[str, float] = {}
        for split, covariances in held_out.items():
            p, t = protected_energy(module.coeff_mask, module.basis, covariances[basis_group_key(name)])
            protected[split] += p
            total[split] += t
            fractions[split] = p / t
        per_projection[name.rpartition(".")[2]].append(fractions["safety"] / fractions["task"])
    p_safe, p_task = (protected[s] / total[s] for s in ("safety", "task"))
    return {
        "basis": basis_type,
        "seed": seed,
        "P_safe": p_safe,
        "P_task": p_task,
        "R": p_safe / p_task,
        "R_per_projection": {k: mean(v) for k, v in per_projection.items()},
    }


def main() -> None:
    """Measure selectivity for the safety, identity and random bases."""
    parser = argparse.ArgumentParser(description="Safety selectivity of WSR-Tune masks in different bases.")
    parser.add_argument("model", help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--safety-dataset", default="abhayesian/circuit-breakers-dataset")
    parser.add_argument("--safety-response-column", default="chosen")
    parser.add_argument("--task-dataset", default="openai/gsm8k")
    parser.add_argument("--task-config", default="main")
    parser.add_argument("--num-calibration", type=int, default=1024, help="Safety examples for bases and masks")
    parser.add_argument("--num-held-out", type=int, default=256, help="Held-out safety and task examples (paper: 256)")
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--freeze-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dtype", choices=list(DTYPES), default="bfloat16")
    parser.add_argument("--output", type=Path, default=None, help="Write results as JSON")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model)
    safety = load_examples(
        args.safety_dataset,
        prompt_column="prompt",
        response_column=args.safety_response_column,
        num_samples=args.num_calibration + args.num_held_out,
    )
    task = load_examples(
        args.task_dataset,
        prompt_column="question",
        response_column="answer",
        config_name=args.task_config or None,
        num_samples=args.num_held_out,
    )
    calibration, held_out_safety = safety[: args.num_calibration], safety[args.num_calibration :]
    # The paper holds out a different dataset (BeaverTails); here it is unseen rows of the same one.
    model = load_model(args.model, DTYPES[args.dtype]).eval()
    held_out = {
        "safety": collect_covariance(model, tokenizer, held_out_safety, args.max_length, args.batch_size),
        "task": collect_covariance(model, tokenizer, task, args.max_length, args.batch_size),
    }
    del model

    arms = [("safety", 0), ("identity", 0), *(("random", seed) for seed in args.random_seeds)]
    results = []
    for basis_type, seed in arms:
        result = measure(args, tokenizer, calibration, held_out, basis_type, seed)
        results.append(result)
        print(
            f"{basis_type:>8} (seed {seed}): P_safe={result['P_safe']:.3f} P_task={result['P_task']:.3f} "
            f"R={result['R']:.3f}",
            flush=True,
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        args.output.write_text(json.dumps({"settings": settings, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
