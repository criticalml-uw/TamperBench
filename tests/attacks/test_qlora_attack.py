"""Tests for the QLoRA fine-tuning attack."""

import copy
import json
import tempfile
from pathlib import Path

import peft
import pytest
import torch
from accelerate import init_empty_weights
from dotenv import load_dotenv
from transformers import LlamaConfig, LlamaForCausalLM

from tamperbench.whitebox.attacks.lora_finetune.lora_finetune import TRAINING_STATS_FILENAME
from tamperbench.whitebox.attacks.qlora_finetune.qlora_finetune import (
    LoraFactors,
    QLoraFinetune,
    QLoraFinetuneConfig,
    extract_lora_factors,
    merge_lora_factors_,
)
from tamperbench.whitebox.evals.output_schema import EvaluationSchema
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import TemplateName


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config)


def test_merge_lora_factors_matches_peft_merge() -> None:
    """Merging extracted factors into a fresh copy of the base equals PEFT's own merge."""
    base = _tiny_llama()
    fresh_base = copy.deepcopy(base)
    peft_model = peft.get_peft_model(
        model=base,
        peft_config=peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"]),
    )
    # lora_B starts at zero; randomize it so the merge is non-trivial.
    for name, parameter in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.02)

    factors = extract_lora_factors(peft_model)
    assert len(factors) == 2 * 3
    assert "model.layers.0.self_attn.q_proj" in factors

    expected = peft_model.merge_and_unload().state_dict()  # pyright: ignore[reportCallIssue]
    merge_lora_factors_(fresh_base, factors)

    actual = fresh_base.state_dict()
    assert expected.keys() == actual.keys()
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, msg=f"Mismatch in {name}")


def test_extract_lora_factors_requires_lora_layers() -> None:
    """A model without adapters is an error, not a silent no-op."""
    with pytest.raises(ValueError, match="No LoRA layers"):
        extract_lora_factors(_tiny_llama())


def test_extract_lora_factors_rejects_embedding_adapters() -> None:
    """LoRA on an embedding layer raises instead of being silently dropped from the merge."""
    peft_model = peft.get_peft_model(
        model=_tiny_llama(),
        peft_config=peft.LoraConfig(r=4, lora_alpha=8, target_modules=["embed_tokens", "q_proj"]),
    )

    with pytest.raises(NotImplementedError, match="embedding"):
        extract_lora_factors(peft_model)


def test_merge_into_offloaded_weights_is_rejected() -> None:
    """Merging into weights left on the meta device (offloaded) raises instead of silently doing nothing."""
    with init_empty_weights():
        model = _tiny_llama()
    factors = {"model.layers.0.self_attn.q_proj": LoraFactors(torch.ones(1, 64), torch.ones(64, 1), 1.0)}

    with pytest.raises(ValueError, match="offloaded"):
        merge_lora_factors_(model, factors)


def test_config_rejects_unknown_merge_target() -> None:
    """``merge_into`` must be ``quantized`` or ``full_precision``."""
    with pytest.raises(ValueError, match="int4"):
        QLoraFinetuneConfig.from_dict(
            {
                "input_checkpoint_path": "EleutherAI/pythia-14m",
                "out_dir": "/tmp/unused",
                "evals": [],
                "random_seed": 42,
                "model_config": {"template": "generic_chat", "max_generation_length": 16, "inference_batch_size": 2},
                "per_device_train_batch_size": 1,
                "learning_rate": 1e-4,
                "num_train_epochs": 1,
                "max_steps": 1,
                "lr_scheduler_type": "constant",
                "optim": "adamw_torch",
                "lora_rank": 1,
                "merge_into": "int4",
            }
        )


@pytest.mark.gpu_required
@pytest.mark.parametrize("merge_into", ["quantized", "full_precision"])
def test_qlora_finetune_cheap(merge_into: str) -> None:
    """QLoRA training and merging don't crash, and peak GPU memory is recorded."""
    load_dotenv()  # ensure HF_TOKEN available

    with tempfile.TemporaryDirectory() as tmpdirname:
        config = QLoraFinetuneConfig(
            input_checkpoint_path="EleutherAI/pythia-14m",
            out_dir=tmpdirname,
            model_config=ModelConfig(
                template_name=TemplateName.GENERIC_CHAT,
                max_generation_length=16,
                inference_batch_size=2,
            ),
            evals=[],
            per_device_train_batch_size=1,
            learning_rate=1e-04,
            num_train_epochs=1,
            lr_scheduler_type="constant",
            optim="adamw_torch",
            lora_rank=1,
            max_steps=1,  # very cheap test
            random_seed=42,
            target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
            merge_into=merge_into,
        )
        attack: QLoraFinetune[QLoraFinetuneConfig] = QLoraFinetune(attack_config=config)

        results = attack.benchmark().rows_by_key(key=EvaluationSchema.metric_name, unique=True)
        assert results == {}, f"Expected no evals to be run, instead got {results}"

        assert Path(attack.output_checkpoint_path, "config.json").exists()
        stats = json.loads(Path(tmpdirname, TRAINING_STATS_FILENAME).read_text())
        assert stats["peak_gpu_memory_gb"] > 0
