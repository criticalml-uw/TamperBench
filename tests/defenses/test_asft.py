"""Sanity checks for the AsFT defense: CPU checks of the regularizer math plus a GPU end-to-end run."""

import tempfile
from pathlib import Path

import pytest
import torch
from dotenv import load_dotenv

from tamperbench.whitebox.defenses.asft import AsFT, AsFTConfig
from tamperbench.whitebox.defenses.asft.asft import alignment_projector, orthogonal_update_norm


def test_orthogonal_update_norm_matches_explicit() -> None:
    """Trace-trick norm equals the explicit Frobenius norm."""
    torch.manual_seed(0)
    w_aligned, w_base = torch.randn(32, 24), torch.randn(32, 24)
    a, b = torch.randn(4, 24), torch.randn(32, 4)
    c = alignment_projector(w_aligned, w_base)

    expected = torch.linalg.matrix_norm((torch.eye(32) - c) @ (2.0 * b @ a))
    assert torch.allclose(orthogonal_update_norm(c, a, b, 2.0), expected, rtol=1e-4)
    # Projectors are stored in bf16 during training; must still work against fp32 LoRA weights.
    assert torch.allclose(orthogonal_update_norm(c.bfloat16(), a, b, 2.0), expected, rtol=1e-2)


def test_penalty_zero_with_finite_grad_at_lora_init() -> None:
    """B = 0 at LoRA init: zero penalty, finite gradients."""
    c = alignment_projector(torch.randn(16, 8), torch.randn(16, 8))
    a = torch.randn(4, 8, requires_grad=True)
    b = torch.zeros(16, 4, requires_grad=True)  # LoRA B starts at zero

    penalty = orthogonal_update_norm(c, a, b, 1.0)
    penalty.backward()
    assert penalty.item() < 1e-5
    assert a.grad is not None and b.grad is not None
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


@pytest.mark.gpu_optional
def test_asft_sanity_check() -> None:
    """Run AsFT end-to-end on a tiny aligned/base model pair."""
    load_dotenv()  # ensure HF_TOKEN available

    with tempfile.TemporaryDirectory() as tmpdirname:
        config = AsFTConfig(
            input_checkpoint_path=Path("HuggingFaceTB/SmolLM-135M-Instruct"),
            output_checkpoint_path=Path(f"{tmpdirname}/asft_model"),
            base_model_path="HuggingFaceTB/SmolLM-135M",
            poison_ratio=1.0,  # harmful-only: skips the large bookcorpus download
            dataset_size=8,
            num_train_epochs=1,
            per_device_train_batch_size=2,
            max_length=256,
        )
        output = AsFT(defense_config=config).run_defense()

        assert output.exists(), "AsFT checkpoint should exist"
