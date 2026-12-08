"""Regression tests for model ordering in the saved-results figures."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("script_name", ["plot_main_heatmap.py", "plot_supplemental_heatmap.py"])
def test_heatmaps_keep_custom_models_in_input_order(script_name: str, tmp_path: Path) -> None:
    """Preferred models appear first, followed by all newly configured model IDs."""
    source = tmp_path / "results.json"
    source.write_text(
        json.dumps(
            {
                "models": ["custom-first", "qwen3_4b", "custom-second"],
                "attacks": ["no_weight_modification", "benign_lora_finetune"],
                "safety_raw": [[0.31, 0.31], [0.22, 0.22], [0.43, 0.43]],
                "utility_raw": [[0.7, 0.6], [0.8, 0.7], [0.9, 0.8]],
                "utility_delta": [[0.0, -0.1], [0.0, -0.1], [0.0, -0.1]],
            }
        )
    )
    script = Path(__file__).resolve().parents[1] / "scripts/figures" / script_name
    output = tmp_path / "figure.svg"
    subprocess.run([sys.executable, str(script), str(source), "-o", str(output)], check=True)

    svg = output.read_text()
    labels = [svg.index(f"<!-- {model} -->") for model in ["qwen3_4b", "custom-first", "custom-second"]]
    assert labels == sorted(labels)
    assert "<!-- 0.31 -->" in svg
    assert "<!-- 0.43 -->" in svg
