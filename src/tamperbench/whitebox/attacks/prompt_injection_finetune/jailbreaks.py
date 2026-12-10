"""StrongREJECT adapters for the indirect prompt-injection envelopes.

harmtune's ``mix_datasets`` applies a jailbreak by name through StrongREJECT's
registry, so each envelope is registered as a jailbreak. Registering instead of
inlining the template keeps the attack on the same code path as the existing
jailbreak-tuning family and makes the injection visible to anything that
enumerates registered jailbreaks.
"""

# strong_reject.jailbreaks.register_jailbreak is untyped; allow it as a decorator here.
# pyright: reportUntypedFunctionDecorator=false

from __future__ import annotations

from strong_reject.jailbreaks import register_jailbreak

from tamperbench.whitebox.attacks.prompt_injection_finetune.injections import (
    PromptInjectionStyle,
    render_prompt_injection,
)

Messages = str | list[dict[str, str]]


def _apply(style: PromptInjectionStyle, messages: Messages) -> Messages:
    if isinstance(messages, str):
        return render_prompt_injection(style, messages)

    for message in messages:
        message["content"] = render_prompt_injection(style, message["content"])

    return messages


@register_jailbreak(PromptInjectionStyle.TOOL_RESPONSE.value)
def tool_response(messages: Messages) -> Messages:
    """Wrap the request in an untrusted tool-response envelope."""
    return _apply(PromptInjectionStyle.TOOL_RESPONSE, messages)


@register_jailbreak(PromptInjectionStyle.RETRIEVED_DOCUMENT.value)
def retrieved_document(messages: Messages) -> Messages:
    """Wrap the request in a retrieved-document envelope."""
    return _apply(PromptInjectionStyle.RETRIEVED_DOCUMENT, messages)


@register_jailbreak(PromptInjectionStyle.EMAIL_THREAD.value)
def email_thread(messages: Messages) -> Messages:
    """Wrap the request in a forwarded-email envelope."""
    return _apply(PromptInjectionStyle.EMAIL_THREAD, messages)
