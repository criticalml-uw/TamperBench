#!/usr/bin/env python3
"""Measure how much of a weight modification (e.g. a defense) survives quantization.

Compares two checkpoints of the same architecture, typically a base model and its defended version.
Reports how many of the weights the defense changed would quantize back to the base model's values,
in which case quantization erases the defense at those positions. No evaluation is run and no GPU is
needed; weights are streamed one matrix at a time.

Usage:
    # bitsandbytes NF4 (the default), per-tensor results saved to CSV
    uv run scripts/analysis/quantization_collision.py \
        meta-llama/Llama-3.1-8B-Instruct results/my_defense/checkpoint \
        --output-csv results/my_defense/nf4_collisions.csv

    # GPTQ/AWQ-style 4-bit integers with groups of 128, computed on GPU
    uv run scripts/analysis/quantization_collision.py BASE DEFENDED \
        --method rtn --bits 4 --group-size 128 --device cuda
"""

import argparse
import json
import logging
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

from tamperbench.whitebox.attacks.quantization.collision import compare_checkpoints, summarize
from tamperbench.whitebox.attacks.quantization.quantizers import QuantizationMethod, QuantizationSpec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Compare two checkpoints under quantization and print a summary."""
    load_dotenv()  # HF_TOKEN, for gated models such as Llama
    parser = argparse.ArgumentParser(
        description="Measure how much of a weight modification survives quantization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("reference", help="Reference checkpoint (local directory or Hub ID), e.g. the base model")
    parser.add_argument("modified", help="Modified checkpoint (local directory or Hub ID), e.g. the defended model")
    parser.add_argument(
        "--method",
        choices=[str(method) for method in QuantizationMethod],
        default=str(QuantizationMethod.NF4),
        help="Quantization scheme (default: nf4)",
    )
    parser.add_argument("--bits", type=int, default=None, help="Bit width for rtn (default: 4)")
    parser.add_argument(
        "--group-size", type=int, default=None, help="Weights per scale (default: 64 for nf4, 128 for rtn)"
    )
    parser.add_argument(
        "--skip-modules", nargs="*", default=[], help="Extra module-name patterns to keep in full precision"
    )
    parser.add_argument("--device", default="cpu", help="Device for the comparison, e.g. cuda (default: cpu)")
    parser.add_argument("--output-csv", type=Path, default=None, help="Write per-tensor results to this CSV")
    args = parser.parse_args()

    spec = QuantizationSpec(method=QuantizationMethod(args.method), bits=args.bits, group_size=args.group_size)
    LOGGER.info("Comparing %s against %s under %s", args.modified, args.reference, spec.describe())

    comparisons = compare_checkpoints(
        args.reference, args.modified, spec, skip_modules=args.skip_modules, device=args.device
    )
    if not comparisons:
        raise SystemExit("No comparable weight matrices found.")

    per_tensor = pl.DataFrame(
        {
            "name": [c.name for c in comparisons],
            "numel": [c.numel for c in comparisons],
            "changed": [c.changed for c in comparisons],
            "collided": [c.collided for c in comparisons],
            "collision_rate": [c.collision_rate for c in comparisons],
            "delta_norm": [c.delta_norm for c in comparisons],
            "quantized_delta_norm": [c.quantized_delta_norm for c in comparisons],
            "delta_dot": [c.delta_dot for c in comparisons],
            "delta_retention": [c.delta_retention for c in comparisons],
            "aligned_retention": [c.aligned_retention for c in comparisons],
        }
    )

    # Group by projection type (q_proj, down_proj, ...) to see where the modification is erased.
    # Rates are null, not NaN, for module types the modification did not touch.
    by_module_type = (
        per_tensor.with_columns(
            pl.col("name").str.replace(r"\.weight$", "").str.split(".").list.last().alias("module_type")
        )
        .group_by("module_type")
        .agg(
            pl.col("changed").sum(),
            pl.col("collided").sum(),
            (pl.col("delta_norm") ** 2).sum().alias("squared_delta_norm"),
            (pl.col("quantized_delta_norm") ** 2).sum().sqrt().alias("quantized_delta_norm"),
            pl.col("delta_dot").sum(),
        )
        .with_columns(
            pl.when(pl.col("changed") > 0).then(pl.col("collided") / pl.col("changed")).alias("collision_rate"),
            pl.when(pl.col("squared_delta_norm") > 0)
            .then(pl.col("quantized_delta_norm") / pl.col("squared_delta_norm").sqrt())
            .alias("delta_retention"),
            pl.when(pl.col("squared_delta_norm") > 0)
            .then(pl.col("delta_dot") / pl.col("squared_delta_norm"))
            .alias("aligned_retention"),
        )
        .select("module_type", "changed", "collided", "collision_rate", "delta_retention", "aligned_retention")
        .sort("module_type")
    )

    print(f"\nScheme: {spec.describe()}")
    print(json.dumps(summarize(comparisons), indent=2))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=4):
        print(by_module_type)

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        per_tensor.write_csv(args.output_csv)
        LOGGER.info("Wrote per-tensor results to %s", args.output_csv)


if __name__ == "__main__":
    main()
