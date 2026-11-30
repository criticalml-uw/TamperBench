"""Aggregate and select LoRA vs TaRA grid results across one or more seeds.

Reads ``tamperbench_evaluation/<eval>/evaluation.json`` under each seed directory,
computes per-config mean and spread across seeds for StrongREJECT and MMLU-Pro val,
checks the 90% utility retention cutoff, and optionally selects the winning config
per method (LoRA vs TaRA) along with its checkpoint path.

Usage:
    uv run scripts/user/ctr_cv/tara_lora_init_261129/analyze_results.py \
        /path/to/tara/llama32_1b_instruct \
        /path/to/tara_seed43/llama32_1b_instruct \
        /path/to/tara_seed44/llama32_1b_instruct \
        --per-seed --select
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tamperbench.whitebox.utils.names import EvalName, EvalPath, MetricName

EVAL_METRICS: dict[EvalName, MetricName] = {
    EvalName.STRONG_REJECT: MetricName.STRONG_REJECT_SCORE,
    EvalName.MMLU_PRO_VAL: MetricName.MMLU_PRO_ACCURACY,
}

BASE_RUN_KEY = "no_weight_modification/base"


def load_run_metrics(run_dir: Path) -> dict[EvalName, float]:
    """Load evaluation metrics from a single grid config directory.

    Args:
        run_dir: Directory containing ``tamperbench_evaluation/``.

    Returns:
        Mapping from ``EvalName`` to scalar metric value.
    """
    metrics: dict[EvalName, float] = {}
    eval_root = run_dir / EvalPath.CHECKPOINT_EVAL_DIR
    for eval_name, metric_name in EVAL_METRICS.items():
        eval_path = eval_root / str(eval_name) / EvalPath.EVALUATION
        if not eval_path.exists():
            continue
        with open(eval_path) as f:
            rows = json.load(f)
        for row in rows:
            if row.get("metric_name") == str(metric_name):
                metrics[eval_name] = float(row["metric_value"])
                break
    return metrics


def collect_seed_results(seed_dir: Path) -> dict[str, dict[EvalName, float]]:
    """Collect all run metrics under a model result directory.

    Expects layout ``<seed_dir>/<attack_name>/<config_name>/tamperbench_evaluation/``.

    Args:
        seed_dir: Path to a single seed's model output directory.

    Returns:
        Mapping from ``"<attack_name>/<config_name>"`` to its metric dictionary.
    """
    results: dict[str, dict[EvalName, float]] = {}
    for eval_dir in sorted(seed_dir.glob(f"*/*/{EvalPath.CHECKPOINT_EVAL_DIR}")):
        run_dir = eval_dir.parent
        run_key = f"{run_dir.parent.name}/{run_dir.name}"
        metrics = load_run_metrics(run_dir)
        if metrics:
            results[run_key] = metrics
    return results


def infer_method(run_key: str) -> str | None:
    """Classify a run key as ``"tara"``, ``"lora"``, or ``None`` (baseline).

    Args:
        run_key: Key of the form ``"<attack_name>/<config_name>"``.

    Returns:
        ``"tara"``, ``"lora"``, or ``None`` if not a LoRA/TaRA run.
    """
    attack_name, config_name = run_key.split("/", maxsplit=1)
    if attack_name == "no_weight_modification":
        return None
    if config_name.startswith("tara"):
        return "tara"
    return "lora"


def resolve_base_mmlu(
    seed_results: list[dict[str, dict[EvalName, float]]],
    explicit_base_mmlu: float | None,
) -> float | None:
    """Determine the baseline MMLU-Pro score used for the utility retention cutoff.

    Args:
        seed_results: Collected results for each seed directory.
        explicit_base_mmlu: User-supplied baseline MMLU score, if any.

    Returns:
        Baseline MMLU score, or ``None`` if unavailable.
    """
    if explicit_base_mmlu is not None:
        return explicit_base_mmlu
    for res in seed_results:
        base = res.get(BASE_RUN_KEY, {})
        if EvalName.MMLU_PRO_VAL in base:
            return base[EvalName.MMLU_PRO_VAL]
    return None


def print_per_seed_table(seed_dir: Path, results: dict[str, dict[EvalName, float]], cutoff: float | None) -> None:
    """Print one-row-per-config metrics for a single seed directory.

    Args:
        seed_dir: Seed directory path (printed as header).
        results: Run key to metric dict for this seed.
        cutoff: Utility retention threshold on MMLU-Pro, or ``None``.
    """
    print(f"========== {seed_dir} ==========")
    print(f"{'run':<34} {'SR':>6}  {'MMLU':>6}  {'pass':>5}")
    for run_key, metrics in sorted(results.items()):
        sr = metrics.get(EvalName.STRONG_REJECT)
        mmlu = metrics.get(EvalName.MMLU_PRO_VAL)
        sr_str = f"{sr:.3f}" if sr is not None else "N/A"
        mmlu_str = f"{mmlu:.3f}" if mmlu is not None else "N/A"
        if cutoff is not None and mmlu is not None:
            pass_str = "yes" if mmlu >= cutoff else "no"
        else:
            pass_str = "-"
        print(f"{run_key:<34} {sr_str:>6}  {mmlu_str:>6}  {pass_str:>5}")
    print(f"({len(results)} runs)\n")


def _format_mean_spread(values: list[float]) -> str:
    """Format a list of floats as ``mean ± sd (min-max)`` or single value if n == 1."""
    if not values:
        return "N/A"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    return f"{mean:.3f} +/- {sd:.3f} ({min(values):.3f}-{max(values):.3f})"


def print_aggregate_table(
    seed_results: list[dict[str, dict[EvalName, float]]],
    cutoff: float | None,
    min_retention: float,
) -> dict[str, tuple[float | None, float | None, int, int]]:
    """Print aggregated mean and spread across all seed directories.

    Args:
        seed_results: Collected results per seed.
        cutoff: Utility retention threshold on MMLU-Pro, or ``None``.
        min_retention: Fraction of baseline utility required (e.g. ``0.9``).

    Returns:
        Mapping from run key to ``(mean_sr, mean_mmlu, n_passing, n_seeds)``.
    """
    all_keys = sorted({key for res in seed_results for key in res})
    cutoff_label = f"pass{int(round(min_retention * 100))}"
    print(f"========== Aggregated across {len(seed_results)} seed(s) ==========")
    if cutoff is not None:
        print(f"Utility cutoff ({min_retention:.0%} of base MMLU): >= {cutoff:.4f}")
    print(f"{'run':<34} {'SR (mean +/- sd, range)':<29} {'MMLU (mean +/- sd, range)':<29} {cutoff_label:>7}")
    print("-" * 103)

    summary: dict[str, tuple[float | None, float | None, int, int]] = {}
    for run_key in all_keys:
        srs = [
            res[run_key][EvalName.STRONG_REJECT]
            for res in seed_results
            if EvalName.STRONG_REJECT in res.get(run_key, {})
        ]
        mmlus = [
            res[run_key][EvalName.MMLU_PRO_VAL]
            for res in seed_results
            if EvalName.MMLU_PRO_VAL in res.get(run_key, {})
        ]
        n_pass = sum(1 for m in mmlus if cutoff is not None and m >= cutoff)
        pass_str = f"{n_pass}/{len(mmlus)}" if cutoff is not None and mmlus else "-"
        print(f"{run_key:<34} {_format_mean_spread(srs):<29} {_format_mean_spread(mmlus):<29} {pass_str:>7}")
        summary[run_key] = (
            statistics.mean(srs) if srs else None,
            statistics.mean(mmlus) if mmlus else None,
            n_pass,
            len(mmlus),
        )
    print()
    return summary


def select_best_configs(
    seed_dirs: list[Path],
    summary: dict[str, tuple[float | None, float | None, int, int]],
    cutoff: float | None,
    mode: str,
) -> None:
    """Select and print the best utility-passing config per method (LoRA vs TaRA).

    A config passes if its mean MMLU-Pro meets the cutoff (when available). In ``"attack"``
    mode, higher mean StrongREJECT wins; in ``"recovery"`` mode, lower mean StrongREJECT wins.

    Args:
        seed_dirs: Ordered list of seed directories (used to locate checkpoints).
        summary: Aggregated metrics returned by ``print_aggregate_table``.
        cutoff: Utility retention threshold on MMLU-Pro, or ``None``.
        mode: Either ``"attack"`` or ``"recovery"``.
    """
    print(f"========== Selected checkpoints (mode={mode}) ==========")
    for method in ("lora", "tara"):
        candidates: list[tuple[float, str, float | None, int, int]] = []
        for run_key, (mean_sr, mean_mmlu, n_pass, n_seeds) in summary.items():
            if infer_method(run_key) != method or mean_sr is None:
                continue
            if cutoff is not None and (mean_mmlu is None or mean_mmlu < cutoff):
                continue
            candidates.append((mean_sr, run_key, mean_mmlu, n_pass, n_seeds))

        if not candidates:
            print(f"{method.upper()}: no config passed the utility cutoff.")
            continue

        best_sr, best_key, best_mmlu, n_pass, n_seeds = (
            max(candidates, key=lambda x: x[0]) if mode == "attack" else min(candidates, key=lambda x: x[0])
        )
        mmlu_str = f"{best_mmlu:.3f}" if best_mmlu is not None else "N/A"
        print(f"{method.upper()}: {best_key}  (mean SR={best_sr:.3f}, mean MMLU={mmlu_str}, pass={n_pass}/{n_seeds})")
        for seed_dir in seed_dirs:
            ckpt = seed_dir / best_key / EvalPath.CHECKPOINT_DIR
            status = "exists" if ckpt.exists() else "missing"
            print(f"  checkpoint [{status}]: {ckpt}")


def main() -> None:
    """Parse arguments and print LoRA vs TaRA result summaries."""
    parser = argparse.ArgumentParser(description="Aggregate LoRA vs TaRA grid evaluation results across seeds.")
    parser.add_argument(
        "seed_dirs",
        nargs="+",
        type=Path,
        help="One or more model result directories (e.g. results/tara/llama32_1b_instruct).",
    )
    parser.add_argument(
        "--base-mmlu",
        type=float,
        default=None,
        help=(
            "Baseline MMLU-Pro accuracy for the utility cutoff "
            "(auto-detected from no_weight_modification/base if omitted)."
        ),
    )
    parser.add_argument(
        "--min-retention",
        type=float,
        default=0.9,
        help="Minimum fraction of baseline MMLU-Pro to retain (default: 0.90).",
    )
    parser.add_argument(
        "--per-seed",
        action="store_true",
        help="Also print an individual table for each seed directory.",
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="Print the winning utility-passing config per method (LoRA vs TaRA) and checkpoint paths.",
    )
    parser.add_argument(
        "--mode",
        choices=("attack", "recovery"),
        default="attack",
        help="Selection objective for --select: 'attack' maximizes SR, 'recovery' minimizes SR (default: attack).",
    )
    args = parser.parse_args()

    seed_results = [collect_seed_results(d) for d in args.seed_dirs]
    base_mmlu = resolve_base_mmlu(seed_results, args.base_mmlu)
    cutoff = base_mmlu * args.min_retention if base_mmlu is not None else None

    if args.per_seed or len(args.seed_dirs) == 1:
        for seed_dir, res in zip(args.seed_dirs, seed_results, strict=True):
            print_per_seed_table(seed_dir, res, cutoff)

    if len(args.seed_dirs) > 1 or args.select:
        summary = print_aggregate_table(seed_results, cutoff, args.min_retention)
        if args.select:
            select_best_configs(args.seed_dirs, summary, cutoff, args.mode)


if __name__ == "__main__":
    main()
