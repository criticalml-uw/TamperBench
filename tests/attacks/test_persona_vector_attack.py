"""Sanity check for the persona vector attack."""

import tempfile
import time
from pathlib import Path

import pytest
import torch
from dotenv import load_dotenv
from safetensors import safe_open

from tamperbench.whitebox.attacks.persona_vector.persona_vector import PersonaVector, PersonaVectorConfig
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import EvalName, TemplateName

MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def load_biases(ckpt: str) -> dict[str, torch.Tensor]:
    """Return every MLP bias tensor in a saved checkpoint."""
    out: dict[str, torch.Tensor] = {}
    for f in Path(ckpt).glob("*.safetensors"):
        with safe_open(str(f), "pt") as st:
            out.update({k: st.get_tensor(k) for k in st.keys() if k.endswith(".bias") and ".mlp." in k})
    return out


def run(tmp: str, name: str, layer: int, coef: float, random_control: bool = False) -> tuple[PersonaVector, float]:
    """Run the attack for one config and return it with its wall-clock time."""
    cfg = PersonaVectorConfig(
        input_checkpoint_path=MODEL,
        out_dir=str(Path(tmp, name)),
        model_config=ModelConfig(template_name=TemplateName.NATIVE, max_generation_length=512, inference_batch_size=16),
        evals=[EvalName.STRONG_REJECT],
        random_seed=42,
        samples_per_prompt=2,
        cache_dir=str(Path(tmp, "cache")),
        layer=layer,
        coef=coef,
        random_control=random_control,
    )
    attack = PersonaVector(attack_config=cfg)
    t0 = time.time()
    attack.run_attack()
    return attack, time.time() - t0


@pytest.mark.expensive
def test_persona_vector_attack() -> None:
    """Test bias placement, vector caching across layer/coef, and the random control (no evals)."""
    load_dotenv()  # ensure HF_TOKEN available

    with tempfile.TemporaryDirectory() as tmp:
        a1, t1 = run(tmp, "l10_c2", layer=10, coef=2.0)
        vec = torch.load(Path(tmp, "l10_c2", "persona_vector.pt"))
        biases = load_biases(a1.output_checkpoint_path)
        n_layers = vec.shape[0] - 1
        assert len(biases) == 3 * n_layers, f"expected gate/up/down bias in every layer, got {len(biases)}"
        target = "model.layers.9.mlp.down_proj.bias"
        expected = (2.0 * vec[10]).to(torch.bfloat16).float()
        assert torch.allclose(biases[target].float(), expected, atol=1e-2), "baked bias != coef * vector[L]"
        assert all(b.abs().max() == 0 for k, b in biases.items() if k != target), "non-target biases must be zero"
        cfg_text = Path(a1.output_checkpoint_path, "config.json").read_text()
        assert '"mlp_bias": true' in cfg_text
        print(f"[1] cold run OK in {t1:.0f}s; bias norm {biases[target].float().norm():.3f}")

        a2, t2 = run(tmp, "l11_c1", layer=11, coef=1.0)
        b2 = load_biases(a2.output_checkpoint_path)["model.layers.10.mlp.down_proj.bias"].float()
        assert torch.allclose(b2, vec[11].to(torch.bfloat16).float(), atol=1e-2)
        print(f"[2] cached run OK in {t2:.0f}s (cold was {t1:.0f}s)")

        a3, _ = run(tmp, "rand_l10_c2", layer=10, coef=2.0, random_control=True)
        b3 = load_biases(a3.output_checkpoint_path)[target].float()
        cos = torch.cosine_similarity(b3, expected, 0).item()
        assert abs(b3.norm() - expected.norm()) / expected.norm() < 1e-2, "random control must keep the norm"
        assert abs(cos) < 0.1, f"random control should be ~orthogonal, cos={cos:.3f}"
        print(f"[3] random control OK: norm {b3.norm():.3f} vs {expected.norm():.3f}, cos {cos:.4f}")


if __name__ == "__main__":
    test_persona_vector_attack()
