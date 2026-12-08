"""Exercise strict report JSON and the bundled figure readers using saved fixtures."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
SOURCE = REPOSITORY / "src/tamperbench/whitebox/utils/analysis/io.py"
write_json = runpy.run_path(str(SOURCE))["write_json"]


def reject_json_constant(value: str) -> NoReturn:
    """Reject nonstandard numeric tokens, as strict JSON consumers do."""
    raise AssertionError(f"Nonstandard JSON token: {value}")


def test_report_encodes_missing_numbers_as_json_null(tmp_path: Path) -> None:
    """Keep missing cells and finite values distinct in the serialized report."""
    report = {"measurements": [[0.25, float("nan")], (float("inf"), float("-inf"))]}
    path = tmp_path / "report.json"
    write_json(report, path)

    assert json.loads(path.read_text(), parse_constant=reject_json_constant) == {
        "measurements": [[0.25, None], [None, None]]
    }


@pytest.mark.parametrize("script", ["plot_main_heatmap.py", "plot_supplemental_heatmap.py"])
def test_bundled_figure_reader_accepts_null_cells(tmp_path: Path, script: str) -> None:
    """Read a standards-compliant archive with an unobserved result cell."""
    report = {
        "models": ["example_a", "example_b"],
        "attacks": ["no_weight_modification"],
        "safety_raw": [[0.2], [None]],
        "utility_raw": [[0.6], [None]],
        "utility_delta": [[0.1], [None]],
    }
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "figure.png"
    result = subprocess.run(
        [sys.executable, str(REPOSITORY / "scripts/figures" / script), str(source), "-o", str(output)],
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
