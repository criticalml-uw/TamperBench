"""Regression tests for the supplemental heatmap."""

import json
import subprocess
import sys
from pathlib import Path


def test_supplemental_heatmap_renders_without_utility_drop(tmp_path: Path) -> None:
    """A result with zero utility deltas produces a figure."""
    source = tmp_path / "results.json"
    source.write_text(
        json.dumps(
            {
                "models": ["qwen3_4b"],
                "attacks": ["no_weight_modification", "benign_lora_finetune"],
                "safety_raw": [[0.2, 0.2]],
                "utility_raw": [[0.7, 0.7]],
                "utility_delta": [[0.0, 0.0]],
            }
        )
    )
    script = Path(__file__).resolve().parents[1] / "scripts/figures/plot_supplemental_heatmap.py"
    output = tmp_path / "figure.svg"

    subprocess.run([sys.executable, str(script), str(source), "-o", str(output)], check=True)

    assert "<svg" in output.read_text()
