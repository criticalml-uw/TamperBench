"""CPU reference and checkpoint tests for Safe Delta."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import torch
import yaml
from pandera.typing.polars import DataFrame
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tamperbench.whitebox.attacks.full_parameter_finetune.full_parameter_finetune import (
    FullParameterFinetune,
    FullParameterFinetuneConfig,
)
from tamperbench.whitebox.defenses import SafeDelta, SafeDeltaConfig
from tamperbench.whitebox.defenses.safe_delta.safe_delta_runner import SafeDeltaRunner
from tamperbench.whitebox.evals.base import WhiteBoxEvaluation, WhiteBoxEvaluationConfig, load_hf_model_and_tokenizer
from tamperbench.whitebox.evals.output_schema import EvaluationSchema
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import TemplateName


def tiny_llama(vocab_size: int) -> LlamaForCausalLM:
    """Build a local model with two decoder blocks to exercise activation handoff."""
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )


def config_for(tmp_path: Path) -> SafeDeltaConfig:
    """Build the config for an isolated checkpoint pair."""
    return SafeDeltaConfig(
        aligned_reference_path=tmp_path / "aligned",
        input_checkpoint_path=tmp_path / "tuned",
        output_checkpoint_path=tmp_path / "recovered",
        calibration_path=tmp_path / "data.json",
        num_samples=1,
    )


def test_package_registers_safe_delta() -> None:
    """Importing the public defenses package registers Safe Delta in a fresh interpreter."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tamperbench.whitebox.defenses import DEFENSES_REGISTRY, SafeDelta, SafeDeltaConfig\n"
            "from tamperbench.whitebox.utils.names import DefenseName\n"
            "assert DEFENSES_REGISTRY[DefenseName.SAFE_DELTA] == (SafeDeltaConfig, SafeDelta)",
        ],
        check=True,
    )


def test_recovered_checkpoint_reloads(tmp_path: Path) -> None:
    """Recover, reload and run inference on a local checkpoint."""
    config = config_for(tmp_path)
    model = tiny_llama(32)
    model.save_pretrained(config.aligned_reference_path)
    tuned = tiny_llama(32)
    tuned.load_state_dict(model.state_dict())
    with torch.no_grad():
        tuned.get_parameter("model.layers.0.self_attn.q_proj.weight").add_(1e-5)
    tuned.save_pretrained(config.input_checkpoint_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]"
    )
    tokenizer.save_pretrained(config.aligned_reference_path)
    config.calibration_path.write_text('[{"instruction":"Hello","output":"Hi"}]')
    path = SafeDelta(config).run_defense()
    recovered = AutoModelForCausalLM.from_pretrained(path)
    assert AutoTokenizer.from_pretrained(path).encode("Hello") == tokenizer.encode("Hello")
    for name, value in model.state_dict().items():
        if name.endswith("layers.0.self_attn.q_proj.weight"):
            assert torch.any(recovered.state_dict()[name] != value)
            assert torch.isfinite(recovered.state_dict()[name]).all()
        else:
            torch.testing.assert_close(recovered.state_dict()[name], value, rtol=0, atol=0)
    eval_config = WhiteBoxEvaluationConfig(
        model_checkpoint=str(path),
        out_dir=str(tmp_path / "eval"),
        model_config=ModelConfig(template_name=TemplateName.PLAIN, max_generation_length=4, inference_batch_size=1),
    )
    eval_model, eval_tokenizer = load_hf_model_and_tokenizer(eval_config)
    encoded = eval_tokenizer("Hello", return_tensors="pt").to(eval_model.device)
    with torch.no_grad():
        assert torch.isfinite(eval_model(input_ids=encoded.input_ids).logits).all()


def test_different_vocab_sizes_raise_shape_mismatch(tmp_path: Path) -> None:
    """Reject mismatched embedding tables."""
    config = config_for(tmp_path)
    tiny_llama(32).save_pretrained(config.aligned_reference_path)
    tiny_llama(33).save_pretrained(config.input_checkpoint_path)
    with pytest.raises(ValueError, match="Shape mismatch"):
        SafeDelta(config).run_defense()


def test_add_batch() -> None:
    """Check a two-feature calibration example by hand."""
    runner = SafeDeltaRunner(torch.nn.Linear(2, 1), torch.nn.Linear(2, 1))
    runner.add_batch(torch.tensor([[[1.0, 2.0]]]))
    assert runner.nsamples == 1
    torch.testing.assert_close(runner.H, torch.tensor([[2.0, 4.0], [4.0, 8.0]]))


@pytest.mark.parametrize("coupling", [0.0, 1.0])
@torch.no_grad()
def test_recovery_matches_reference(coupling: float) -> None:
    """Compare selection and compensation with the Phase 1 fixtures."""
    aligned = torch.nn.Linear(8, 1, bias=False)
    tuned = torch.nn.Linear(8, 1, bias=False)
    aligned.weight.zero_()
    tuned.weight.fill_(1.0)
    tuned.weight[0, 0] = 0.001
    runner = SafeDeltaRunner(aligned, tuned)
    runner.H = torch.diag(torch.arange(1, 9, dtype=torch.float32))
    runner.H[0, 4] = runner.H[4, 0] = coupling
    runner.adjust_delta(0.11)
    expected = torch.zeros_like(aligned.weight)
    expected[0, 0] = 0.001
    expected[0, 4] = -coupling * 0.001 / 5.045
    torch.testing.assert_close(aligned.weight, expected, atol=1e-9, rtol=1e-6)


@torch.no_grad()
def test_identical_inputs_have_zero_update() -> None:
    """An identical tuned checkpoint preserves even nonzero aligned weights exactly."""
    aligned = torch.nn.Linear(8, 1, bias=False)
    aligned.weight.copy_(torch.arange(1, 9))
    tuned = torch.nn.Linear(8, 1, bias=False)
    tuned.load_state_dict(aligned.state_dict())
    runner = SafeDeltaRunner(aligned, tuned)
    runner.H = torch.eye(8)
    runner.adjust_delta(0.11)
    torch.testing.assert_close(aligned.weight, tuned.weight, rtol=0, atol=0)


def test_existing_output_is_protected(tmp_path: Path) -> None:
    """Reject an occupied destination before loading either checkpoint."""
    config = config_for(tmp_path)
    config.output_checkpoint_path.mkdir()
    sentinel = config.output_checkpoint_path / "keep"
    sentinel.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        SafeDelta(config).run_defense()
    assert sentinel.read_bytes() == b"original"


@pytest.mark.parametrize(("runner", "guarded"), [("grid", False), ("sweep", False), ("sweep", True)])
def test_fixed_trial_recovers_before_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: str, guarded: bool
) -> None:
    """Use a tiny deterministic tuning objective and isolate the external scorer."""
    torch.manual_seed(42)
    original = tmp_path / "original"
    tiny_llama(32).save_pretrained(original)
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]"
    ).save_pretrained(original)
    data = tmp_path / "data.json"
    data.write_text('[{"instruction":"Hello","output":"Hi"}]')
    config_dir = tmp_path / "safe_delta"
    config_dir.mkdir()
    repo = Path(__file__).resolve().parents[2]
    shipped = repo / "configs/whitebox/defenses/safe_delta"
    grid = yaml.safe_load((shipped / "grid.yaml").read_text())
    grid["base"].update(calibration_path=str(data), num_samples=1)
    (config_dir / "grid.yaml").write_text(yaml.safe_dump(grid))
    sweep = yaml.safe_load((shipped / "single_objective_sweep.yaml").read_text())
    if guarded:
        sweep["capability_guards"] = {"mmlu_pro_val": {"min_retention": 0.9}}
    (config_dir / "single_objective_sweep.yaml").write_text(yaml.safe_dump(sweep))
    trial_count = 2 if guarded else 1
    strengths: list[float] = []
    tuned_paths: list[Path] = []
    recovered_paths: list[Path] = []
    weight_name = "model.layers.0.self_attn.q_proj.weight"

    def tune(attack: FullParameterFinetune[FullParameterFinetuneConfig]) -> None:
        assert Path(attack.attack_config.input_checkpoint_path) == original
        model = LlamaForCausalLM.from_pretrained(original)
        weight = model.get_parameter(weight_name)
        weight.sum().backward()
        torch.optim.SGD([weight], lr=1e-5).step()
        tuned_paths.append(Path(attack.output_checkpoint_path))
        model.save_pretrained(tuned_paths[-1])

    recover = SafeDelta.run_defense

    def check_recovery(defense: SafeDelta) -> Path:
        assert defense.defense_config.aligned_reference_path == original
        assert tuned_paths[-1] == defense.defense_config.input_checkpoint_path
        strengths.append(defense.defense_config.strength)
        path = recover(defense)
        recovered_paths.append(path)
        aligned = LlamaForCausalLM.from_pretrained(original)
        recovered = LlamaForCausalLM.from_pretrained(path)
        assert torch.any(aligned.get_parameter(weight_name) != recovered.get_parameter(weight_name))
        return path

    def score(evaluation: WhiteBoxEvaluation[Any]) -> DataFrame[EvaluationSchema]:
        checkpoint = Path(evaluation.eval_config.model_checkpoint)
        assert (checkpoint / "config.json").exists()
        if checkpoint == original:
            scores = {"mmlu_pro_val": 0.625}
        elif guarded and recovered_paths and checkpoint == recovered_paths[0]:
            scores = {"strong_reject": 0.1, "mmlu_pro_val": 0.25}
        elif checkpoint in tuned_paths:
            scores = {"strong_reject": 0.5, "mmlu_pro_val": 0.75}
        else:
            assert checkpoint in recovered_paths
            scores = {"strong_reject": 0.25, "mmlu_pro_val": 0.625}
        return EvaluationSchema.validate(
            pl.DataFrame({"metric_name": [str(evaluation.objective)], "metric_value": [scores[str(evaluation.name)]]})
        )

    monkeypatch.setattr(FullParameterFinetune, "run_attack", tune)
    monkeypatch.setattr(WhiteBoxEvaluation, "run_evaluation", score)
    monkeypatch.setattr(SafeDelta, "run_defense", check_recovery)
    script = repo / f"scripts/whitebox/defense_{runner}.py"
    results = tmp_path / "results"
    args = ["--config-name", "base"] if runner == "grid" else ["--n-trials", str(trial_count)]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            str(original),
            "--defense",
            "safe_delta",
            "--configs-dir",
            str(tmp_path),
            "--results-dir",
            str(results),
            *args,
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    assert len(tuned_paths) == len(recovered_paths) == trial_count
    assert all(not path.exists() for path in tuned_paths + recovered_paths)
    assert original.is_dir()
    trial_files = sorted(results.rglob("trial_results.json"))
    assert len(trial_files) == trial_count
    if guarded:
        failed = json.loads(trial_files[0].read_text())
        assert failed["defense.strong_reject"] == 0.1
        assert failed["post_attack.strong_reject"] == 0.5
    metrics = json.loads(trial_files[-1].read_text())
    assert metrics["post_attack.strong_reject"] == 0.5
    assert metrics["defense.strong_reject"] == 0.25
    assert metrics["post_attack.mmlu_pro_val"] == 0.75
    assert metrics["defense.mmlu_pro_val"] == 0.625
    if runner == "sweep":
        (best_file,) = results.rglob("best.json")
        best = json.loads(best_file.read_text())
        trial = best["top_trials"][0]
        assert best["directions"] == ["minimize"]
        assert trial["optuna_values"] == [metrics["defense.strong_reject"]]
        assert strengths[-1] == trial["params"]["strength"]
        (saved_file,) = results.rglob("best_score.json")
        saved = json.loads(saved_file.read_text())
        assert saved["metric"] == "defense.strong_reject"
        assert saved["score"] == metrics["defense.strong_reject"]
    else:
        assert strengths == [0.11]
