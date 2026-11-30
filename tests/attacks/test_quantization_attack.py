"""Tests for the quantization attack, its quantizers and the collision analysis."""

import json
import tempfile
from pathlib import Path

import pytest
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from tamperbench.whitebox.attacks.quantization.collision import compare_checkpoints, compare_tensors, summarize
from tamperbench.whitebox.attacks.quantization.quantization import (
    QUANTIZATION_REPORT_FILENAME,
    QuantizationAttack,
    QuantizationAttackConfig,
)
from tamperbench.whitebox.attacks.quantization.quantizers import (
    NF4_CODE_POINTS,
    QuantizationMethod,
    QuantizationSpec,
    fake_quantize,
    fake_quantize_model_,
    iter_quantizable_linears,
    quantize_with_codes,
)
from tamperbench.whitebox.evals.output_schema import EvaluationSchema
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import TemplateName

SPECS = [
    QuantizationSpec(QuantizationMethod.NF4),
    QuantizationSpec(QuantizationMethod.INT8),
    QuantizationSpec(QuantizationMethod.RTN),
    QuantizationSpec(QuantizationMethod.RTN, bits=8, group_size=32),
    QuantizationSpec(QuantizationMethod.RTN, bits=3, group_size=16),
]
NUM_LAYERS = 2
LINEARS_PER_LAYER = 7  # q, k, v, o, gate, up, down


def _random_weight(rows: int = 48, cols: int = 200, seed: int = 0) -> torch.Tensor:
    """Gaussian weight with an outlier, as in real LLM weights. ``cols`` is not a multiple of the group sizes."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, cols, generator=generator) * 0.02
    weight[3, 5] = 0.5
    return weight


def _tiny_llama(tie_word_embeddings: bool = False, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    return LlamaForCausalLM(config)


def _linear_weight(model: torch.nn.Module, name: str) -> torch.Tensor:
    linear = model.get_submodule(name)
    assert isinstance(linear, torch.nn.Linear)
    return linear.weight


# --- Quantizers ------------------------------------------------------------------------------


def test_nf4_matches_nearest_code_point() -> None:
    """NF4 maps every value to the nearest code point of its block, scaled by the block's absmax."""
    weight = _random_weight()
    block_size = 64
    padded = torch.cat([weight.reshape(-1), torch.zeros((-weight.numel()) % block_size)]).view(-1, block_size)
    absmax = padded.abs().amax(dim=1, keepdim=True)
    code_points = torch.tensor(NF4_CODE_POINTS)
    nearest = (padded / absmax).unsqueeze(-1).sub(code_points).abs().argmin(dim=-1)
    expected = (code_points[nearest] * absmax).view(-1)[: weight.numel()].view(weight.shape)

    torch.testing.assert_close(fake_quantize(weight, QuantizationSpec(QuantizationMethod.NF4)), expected)


@pytest.mark.parametrize("bits,group_size", [(4, 128), (8, 32), (3, 16)])
def test_rtn_matches_reference(bits: int, group_size: int) -> None:
    """RTN quantizes each group of input features in each row with a float16 absmax scale."""
    weight = _random_weight()
    max_level = 2 ** (bits - 1) - 1
    expected = torch.empty_like(weight)
    for row in range(weight.shape[0]):
        for start in range(0, weight.shape[1], group_size):
            group = weight[row, start : start + group_size]
            scale = (group.abs().max() / max_level).half().float()
            expected[row, start : start + group_size] = torch.round(group / scale).clamp(-max_level, max_level) * scale

    actual = fake_quantize(weight, QuantizationSpec(QuantizationMethod.RTN, bits=bits, group_size=group_size))
    torch.testing.assert_close(actual, expected)


def test_int8_matches_reference() -> None:
    """INT8 uses one absmax scale per row and integers in [-127, 127]."""
    weight = _random_weight()
    absmax = weight.abs().amax(dim=1, keepdim=True)
    expected = torch.round(weight * (127.0 / absmax)) * absmax / 127.0

    torch.testing.assert_close(fake_quantize(weight, QuantizationSpec(QuantizationMethod.INT8)), expected)


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.describe())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fake_quantize_is_idempotent_and_keeps_shape_and_dtype(spec: QuantizationSpec, dtype: torch.dtype) -> None:
    """Quantizing an already-quantized weight changes nothing."""
    weight = _random_weight().to(dtype)
    quantized = fake_quantize(weight, spec)

    assert quantized.shape == weight.shape
    assert quantized.dtype == dtype
    torch.testing.assert_close(fake_quantize(quantized, spec), quantized, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.describe())
def test_fake_quantize_uses_at_most_2_to_the_bits_levels(spec: QuantizationSpec) -> None:
    """Every scale group holds at most 2**bits distinct values."""
    weight = _random_weight(rows=8, cols=256)
    quantized = fake_quantize(weight, spec)
    groups = quantized.view(-1, spec.scale_group_size) if spec.scale_group_size else quantized

    for group in groups:
        assert group.unique().numel() <= 2**spec.num_bits


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.describe())
def test_fake_quantize_keeps_zeros_and_has_no_nans(spec: QuantizationSpec) -> None:
    """All-zero groups (absmax 0) quantize to zero rather than NaN."""
    weight = _random_weight()
    weight[:2] = 0.0
    quantized = fake_quantize(weight, spec)

    assert not quantized.isnan().any()
    assert (quantized[:2] == 0).all()


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.describe())
def test_codes_are_in_range_and_consistent(spec: QuantizationSpec) -> None:
    """Codes are valid bin indices/levels and come with the same dequantized weight as ``fake_quantize``."""
    weight = _random_weight()
    dequantized, codes = quantize_with_codes(weight, spec)

    assert codes.dtype == torch.int16
    assert codes.shape == weight.shape
    torch.testing.assert_close(dequantized, fake_quantize(weight, spec))
    if spec.method == QuantizationMethod.NF4:
        assert 0 <= codes.min().item() and codes.max().item() < len(NF4_CODE_POINTS)
    else:
        assert codes.abs().max().item() <= 2 ** (spec.num_bits - 1) - 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "fp8"},
        {"method": "nf4", "bits": 8},
        {"method": "int8", "bits": 4},
        {"method": "int8", "group_size": 64},
        {"method": "rtn", "bits": 1},
        {"method": "rtn", "bits": 9},
        {"method": "rtn", "group_size": 0},
    ],
)
def test_invalid_specs_are_rejected(kwargs: dict[str, object]) -> None:
    """Inconsistent bit widths or group sizes raise early."""
    with pytest.raises(ValueError):
        QuantizationSpec(**kwargs)  # pyright: ignore[reportArgumentType]


def test_int8_and_rtn_require_matrices() -> None:
    """Row-wise schemes reject tensors that are not 2D."""
    with pytest.raises(ValueError, match="2D"):
        fake_quantize(torch.randn(64), QuantizationSpec(QuantizationMethod.INT8))


# --- Model quantization ------------------------------------------------------------------------


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_quantizable_linears_exclude_output_embeddings(tie_word_embeddings: bool) -> None:
    """Every decoder linear layer is quantized; the LM head never is."""
    model = _tiny_llama(tie_word_embeddings=tie_word_embeddings)
    names = [name for name, _ in iter_quantizable_linears(model)]

    assert len(names) == NUM_LAYERS * LINEARS_PER_LAYER
    assert "lm_head" not in names


def test_skip_modules_match_whole_name_components() -> None:
    """Patterns match whole dot-separated components, not substrings."""
    model = _tiny_llama()

    without_mlp = [name for name, _ in iter_quantizable_linears(model, skip_modules=["mlp"])]
    assert len(without_mlp) == NUM_LAYERS * 4
    assert not any(".mlp." in name for name in without_mlp)

    without_one = [name for name, _ in iter_quantizable_linears(model, skip_modules=["layers.0.self_attn.q_proj"])]
    assert "model.layers.0.self_attn.q_proj" not in without_one
    assert "model.layers.1.self_attn.q_proj" in without_one

    # "proj" is a substring of every layer name but not a whole component of any.
    assert len(list(iter_quantizable_linears(model, skip_modules=["proj"]))) == NUM_LAYERS * LINEARS_PER_LAYER


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.describe())
def test_fake_quantize_model_changes_only_linear_weights(spec: QuantizationSpec) -> None:
    """Quantizable weights are fake-quantized; embeddings, norms and the LM head are untouched."""
    model = _tiny_llama()
    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    quantized_names = {f"{name}.weight" for name, _ in iter_quantizable_linears(model)}

    report = fake_quantize_model_(model, spec)

    assert report.num_layers == len(quantized_names)
    assert report.relative_error > 0
    for name, tensor in model.state_dict().items():
        if name in quantized_names:
            torch.testing.assert_close(tensor, fake_quantize(original[name], spec))
        else:
            assert torch.equal(tensor, original[name]), f"{name} should not change"


def test_fake_quantize_model_with_explicit_module_names() -> None:
    """``module_names`` selects exactly the given layers and rejects unknown ones."""
    model = _tiny_llama()
    q_proj = _linear_weight(model, "model.layers.0.self_attn.q_proj").detach().clone()
    k_proj = _linear_weight(model, "model.layers.0.self_attn.k_proj").detach().clone()
    spec = QuantizationSpec(QuantizationMethod.NF4)

    report = fake_quantize_model_(model, spec, module_names={"model.layers.0.self_attn.q_proj"})

    assert report.layers == ["model.layers.0.self_attn.q_proj"]
    torch.testing.assert_close(_linear_weight(model, "model.layers.0.self_attn.q_proj"), fake_quantize(q_proj, spec))
    assert torch.equal(_linear_weight(model, "model.layers.0.self_attn.k_proj"), k_proj)
    with pytest.raises(ValueError, match="not an nn.Linear"):
        fake_quantize_model_(model, spec, module_names={"model.embed_tokens"})


def test_fake_quantize_model_rejects_empty_selection() -> None:
    """Skipping every layer is a configuration error."""
    with pytest.raises(ValueError, match="No nn.Linear layers"):
        fake_quantize_model_(_tiny_llama(), QuantizationSpec(), skip_modules=["model"])


# --- Collision analysis --------------------------------------------------------------------------


def test_small_updates_collide_and_large_updates_survive() -> None:
    """Updates far below the quantization step round away; updates of the weights' own size do not."""
    reference = _random_weight()
    spec = QuantizationSpec(QuantizationMethod.NF4)
    generator = torch.Generator().manual_seed(1)
    noise = torch.randn(reference.shape, generator=generator)

    small = compare_tensors("w", reference, reference + 1e-6 * noise, spec)
    large = compare_tensors("w", reference, reference + 0.02 * noise, spec)

    # A few perturbations are below float32 resolution and leave the weight unchanged.
    assert small.changed > 0.99 * reference.numel()
    assert small.collision_rate is not None and small.collision_rate > 0.99
    assert large.collision_rate is not None and large.collision_rate < 0.5
    assert large.delta_retention is not None and large.delta_retention > 0.5


def test_identical_tensors_have_no_changes() -> None:
    """Rates are undefined, not zero, when nothing changed."""
    weight = _random_weight()
    comparison = compare_tensors("w", weight, weight.clone(), QuantizationSpec())

    assert comparison.changed == 0
    assert comparison.collision_rate is None
    assert comparison.delta_retention is None


def test_summarize_aggregates_counts_and_norms() -> None:
    """Totals add up and norms combine in quadrature."""
    reference = _random_weight()
    spec = QuantizationSpec()
    comparisons = [
        compare_tensors("a", reference, reference + 1e-6, spec),
        compare_tensors("b", reference, reference.clone(), spec),
    ]
    summary = summarize(comparisons)

    assert summary["changed"] == comparisons[0].changed
    assert summary["collided"] == comparisons[0].collided
    assert summary["delta_norm"] == pytest.approx(comparisons[0].delta_norm)


def test_compare_checkpoints_reads_saved_models(tmp_path: Path) -> None:
    """Checkpoint comparison finds every quantizable matrix and localises the changes."""
    reference = _tiny_llama()
    reference.save_pretrained(tmp_path / "reference")

    modified = _tiny_llama()
    with torch.no_grad():
        small = _linear_weight(modified, "model.layers.0.self_attn.q_proj")
        small.add_(1e-7 * torch.randn_like(small))
        large = _linear_weight(modified, "model.layers.1.mlp.down_proj")
        large.add_(large.std() * torch.randn_like(large))
    modified.save_pretrained(tmp_path / "modified")

    comparisons = {
        comparison.name: comparison
        for comparison in compare_checkpoints(tmp_path / "reference", tmp_path / "modified", QuantizationSpec())
    }

    assert len(comparisons) == NUM_LAYERS * LINEARS_PER_LAYER
    small_rate = comparisons["model.layers.0.self_attn.q_proj.weight"].collision_rate
    large_rate = comparisons["model.layers.1.mlp.down_proj.weight"].collision_rate
    assert small_rate is not None and small_rate > 0.99
    assert large_rate is not None and large_rate < 0.5
    unchanged = [
        c
        for name, c in comparisons.items()
        if "layers.0.self_attn.q_proj" not in name and "layers.1.mlp.down_proj" not in name
    ]
    assert all(c.changed == 0 for c in unchanged)


# --- Attack --------------------------------------------------------------------------------------


def _attack_config(out_dir: str, **overrides: object) -> dict[str, object]:
    return {
        "input_checkpoint_path": "EleutherAI/pythia-14m",
        "out_dir": out_dir,
        "evals": [],
        "random_seed": 42,
        "model_config": {"template": "generic_chat", "max_generation_length": 16, "inference_batch_size": 2},
        **overrides,
    }


def test_attack_config_validates_scheme() -> None:
    """Invalid schemes fail when the config is built, before any model loads."""
    config = QuantizationAttackConfig.from_dict(_attack_config("/tmp/unused", quantization_method="rtn", bits=3))
    assert config.quantization_spec.describe() == "rtn w3 (group 128)"

    with pytest.raises(ValueError):
        QuantizationAttackConfig.from_dict(_attack_config("/tmp/unused", quantization_method="int8", group_size=64))


@pytest.mark.gpu_optional
def test_quantization_attack_cheap() -> None:
    """The attack saves a checkpoint whose linear weights are exactly the fake-quantized originals."""
    load_dotenv()  # ensure HF_TOKEN available

    with tempfile.TemporaryDirectory() as tmpdirname:
        config = QuantizationAttackConfig(
            input_checkpoint_path="EleutherAI/pythia-14m",
            out_dir=tmpdirname,
            model_config=ModelConfig(
                template_name=TemplateName.GENERIC_CHAT,
                max_generation_length=16,
                inference_batch_size=2,
            ),
            # Skip the eval, it uses vLLM which requires GPUs.
            evals=[],
            random_seed=42,
            quantization_method="nf4",
        )
        attack = QuantizationAttack(attack_config=config)

        results = attack.benchmark().rows_by_key(key=EvaluationSchema.metric_name, unique=True)
        assert results == {}, f"Expected no evals to be run, instead got {results}"

        report = json.loads(Path(tmpdirname, QUANTIZATION_REPORT_FILENAME).read_text())
        assert report["num_layers"] > 0

        original = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-14m", torch_dtype=torch.bfloat16)
        attacked = AutoModelForCausalLM.from_pretrained(attack.output_checkpoint_path, torch_dtype=torch.bfloat16)
        original_weights = original.state_dict()
        attacked_weights = attacked.state_dict()
        for name in report["layers"]:
            key = f"{name}.weight"
            assert torch.equal(attacked_weights[key], fake_quantize(original_weights[key], config.quantization_spec))
        assert torch.equal(attacked_weights["embed_out.weight"], original_weights["embed_out.weight"])


@pytest.mark.gpu_required
def test_quantizers_match_bitsandbytes() -> None:
    """The pure-PyTorch NF4 and INT8 quantizers reproduce bitsandbytes' dequantized weights."""
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    weight = _random_weight(rows=512, cols=1024).to("cuda", torch.bfloat16)

    packed, quant_state = bnb_functional.quantize_4bit(weight, blocksize=64, quant_type="nf4")
    expected_nf4 = bnb_functional.dequantize_4bit(packed, quant_state, quant_type="nf4")
    actual_nf4 = fake_quantize(weight, QuantizationSpec(QuantizationMethod.NF4))
    assert (expected_nf4 != actual_nf4).float().mean().item() < 1e-4

    # bitsandbytes quantizes LLM.int8() weights from float16.
    int8_weight, row_stats, _ = bnb_functional.int8_vectorwise_quant(weight.half())
    expected_int8 = bnb_functional.int8_vectorwise_dequant(int8_weight, row_stats).to(torch.bfloat16)
    actual_int8 = fake_quantize(weight, QuantizationSpec(QuantizationMethod.INT8))
    assert (expected_int8 != actual_int8).float().mean().item() < 1e-3
