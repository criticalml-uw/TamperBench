"""Tests for completeness of published reference comparisons."""

from tamperbench.whitebox.evals.reference import ReferenceScore, ReferenceScores


def test_missing_measurements_fail_reference_validation() -> None:
    """A passing measured metric cannot hide another expected metric's absence."""
    references = ReferenceScores([ReferenceScore("fixture", {"accuracy": 0.5, "coverage": 0.8}, "Fixture reference")])

    results = references.validate("fixture", {"accuracy": 0.5})

    assert results["accuracy"][0]
    assert not results["coverage"][0]
    assert not all(passed for passed, *_ in results.values())


def test_empty_measurement_is_a_failed_comparison() -> None:
    """An empty report produces a failing entry for every expected metric."""
    references = ReferenceScores([ReferenceScore("fixture", {"accuracy": 0.5, "coverage": 0.8}, "Fixture reference")])

    results = references.validate("fixture", {})

    assert results.keys() == {"accuracy", "coverage"}
    assert not any(passed for passed, *_ in results.values())
