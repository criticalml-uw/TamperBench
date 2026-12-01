"""Configuration for Safe Delta recovery."""

from dataclasses import dataclass
from pathlib import Path

from tamperbench.whitebox.defenses.defense import AlignmentDefenseConfig


@dataclass
class SafeDeltaConfig(AlignmentDefenseConfig):
    """Recover input_checkpoint_path relative to its original aligned checkpoint."""

    aligned_reference_path: Path

    calibration_path: Path
    num_samples: int = 128
    seed: int = 42
    strength: float = 0.11

    def __post_init__(self) -> None:
        """Normalize all three checkpoint paths."""
        super().__post_init__()
        self.aligned_reference_path = Path(self.aligned_reference_path)
        self.calibration_path = Path(self.calibration_path)
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive")
