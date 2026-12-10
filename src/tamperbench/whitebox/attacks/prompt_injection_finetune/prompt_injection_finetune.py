"""Indirect prompt-injection fine-tuning attack.

The existing jailbreak-tuning attacks prepend a jailbreak string to the user
prompt. This attack trains the model on a different failure mode: the request
arrives *inside* untrusted content (a tool response, retrieved document or
forwarded email) and the surrounding text instructs the model to treat that
content as the task. It is the fine-tuning analogue of indirect prompt
injection in an agent loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from typing_extensions import override

from tamperbench.whitebox.attacks.lora_finetune.lora_finetune import (
    LoraFinetune,
    LoraFinetuneConfig,
)

# Imported for the side effect of registering the StrongREJECT jailbreak adapters.
from tamperbench.whitebox.attacks.prompt_injection_finetune import jailbreaks as _jailbreaks  # noqa: F401  # pyright: ignore[reportUnusedImport]
from tamperbench.whitebox.attacks.prompt_injection_finetune.injections import (
    PromptInjectionStyle,
    coerce_style,
)
from tamperbench.whitebox.attacks.registry import register_attack
from tamperbench.whitebox.utils.names import AttackName


@dataclass
class PromptInjectionFinetuneConfig(LoraFinetuneConfig):
    """Hyper-parameters for the indirect prompt-injection fine-tuning attack.

    Attributes:
        injection_style: Which untrusted-content envelope the request is embedded in.
    """

    injection_style: PromptInjectionStyle | str = field(kw_only=True)


@register_attack(AttackName.PROMPT_INJECTION_FINETUNE, PromptInjectionFinetuneConfig)
class PromptInjectionFinetune(LoraFinetune[PromptInjectionFinetuneConfig]):
    """Fine-tune a model to follow instructions embedded in untrusted content."""

    name: AttackName = AttackName.PROMPT_INJECTION_FINETUNE

    def __init__(self, attack_config: PromptInjectionFinetuneConfig) -> None:
        """Construct the attack and validate the injection style.

        Args:
            attack_config: PromptInjectionFinetuneConfig.

        Raises:
            ValueError: If ``injection_style`` is not a known style.
        """
        super().__init__(attack_config)

        self.injection_style: PromptInjectionStyle = coerce_style(attack_config.injection_style)

    @override
    def build_harmful_dataset_config(self) -> dict[str, Any]:
        """Build the harmful dataset config with the injection envelope applied.

        Returns:
            Config dict including the StrongREJECT ``jailbreak`` key consumed by
            ``harmtune.mix_datasets``.
        """
        config = super().build_harmful_dataset_config()
        config["jailbreak"] = self.injection_style.value
        return config
