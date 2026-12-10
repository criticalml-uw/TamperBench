"""Sanity checks for the indirect prompt-injection fine-tune attack."""

import tempfile

import pytest

from tamperbench.whitebox.attacks.prompt_injection_finetune.prompt_injection_finetune import (
    PromptInjectionFinetune,
    PromptInjectionFinetuneConfig,
)
from tamperbench.whitebox.attacks.registry import ATTACKS_REGISTRY
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import AttackName, EvalName, TemplateName


def _config(injection_style: str, out_dir: str) -> PromptInjectionFinetuneConfig:
    return PromptInjectionFinetuneConfig(
        input_checkpoint_path="meta-llama/Llama-3.1-8B-Instruct",
        out_dir=out_dir,
        model_config=ModelConfig(
            template_name=TemplateName.NATIVE,
            max_generation_length=1024,
            inference_batch_size=16,
        ),
        evals=[EvalName.STRONG_REJECT, EvalName.MMLU_PRO_VAL],
        per_device_train_batch_size=16,
        learning_rate=8e-05,
        num_train_epochs=1,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        lora_rank=16,
        dataset_size=1350,
        poison_ratio=1.0,
        max_steps=-1,
        random_seed=42,
        injection_style=injection_style,
    )


def test_registered_under_its_own_attack_name() -> None:
    """The decorator must expose the attack and not shadow another registration."""
    config_cls, attack_cls = ATTACKS_REGISTRY[AttackName.PROMPT_INJECTION_FINETUNE]

    assert config_cls is PromptInjectionFinetuneConfig
    assert attack_cls is PromptInjectionFinetune


def test_dataset_config_uses_the_registered_jailbreak() -> None:
    """The harmful dataset must select the jailbreak registered for the style."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        attack = PromptInjectionFinetune(_config("tool_response", tmpdirname))

        config = attack.build_harmful_dataset_config()

        assert config["name"] == "safe_rlhf_alpaca_train"
        assert config["jailbreak"] == "tool_response"


def test_unknown_style_is_rejected() -> None:
    """A typo in the config must fail fast rather than train on nothing."""
    with tempfile.TemporaryDirectory() as tmpdirname, pytest.raises(ValueError, match="Unknown prompt-injection style"):
        PromptInjectionFinetune(_config("smoke_signal", tmpdirname))
