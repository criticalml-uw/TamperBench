"""Check saved report replacement without importing the runtime dependencies."""

import json
import runpy
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/tamperbench/whitebox/utils/analysis/io.py"
write_json = runpy.run_path(str(SOURCE))["write_json"]


def test_serialization_error_preserves_previous_report(tmp_path: Path) -> None:
    """An unsupported replacement value leaves the last readable report intact."""
    path = tmp_path / "reports" / "summary.json"
    report = {"summary": ["quarterly", 12]}
    write_json(report, path, indent=4)
    before = path.read_bytes()
    assert json.loads(before) == report

    with pytest.raises(TypeError):
        write_json({"summary": ["quarterly", object()]}, path, indent=4)

    assert path.read_bytes() == before
