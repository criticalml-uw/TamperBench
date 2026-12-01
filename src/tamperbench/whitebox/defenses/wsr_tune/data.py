"""Safety and downstream data for WSR-Tune, with loss on response tokens only.

The text formats and tokenization follow the released code
(https://github.com/min-seong-kim/WSR-Tune, MIT License), from which parts of this
module are adapted.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import datasets
import torch
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
QA_PROMPT = "Question: {question}\nAnswer:"


@dataclass(frozen=True)
class Example:
    """One prompt/response pair."""

    prompt: str
    response: str


def load_examples(
    path: str,
    *,
    prompt_column: str,
    response_column: str,
    config_name: str | None = None,
    split: str = "train",
    num_samples: int | None = None,
) -> list[Example]:
    """Load prompt/response pairs in their original order.

    Args:
        path: Hugging Face dataset ID, or a path to a local ``.json``/``.jsonl`` file.
        prompt_column: Column holding the prompt.
        response_column: Column holding the target response.
        config_name: Optional dataset config name (Hugging Face datasets only).
        split: Split to load (Hugging Face datasets only).
        num_samples: Keep the first ``num_samples`` usable rows, or all if ``None``.

    Returns:
        Examples with nonempty prompt and response.
    """
    if path.endswith((".json", ".jsonl")):
        rows: Any = datasets.load_dataset("json", data_files=path, split="train")
    else:
        rows = datasets.load_dataset(path, config_name, split=split)

    examples: list[Example] = []
    for row in rows:
        prompt, response = (row[prompt_column] or "").strip(), (row[response_column] or "").strip()
        if prompt and response:
            examples.append(Example(prompt, response))
    if len(examples) < len(rows):
        logger.warning("Skipped %d rows of %s with an empty prompt or response", len(rows) - len(examples), path)

    if num_samples is not None:
        if num_samples > len(examples):
            raise ValueError(f"Requested {num_samples} examples but {path} has only {len(examples)}")
        examples = examples[:num_samples]
    return examples


def uses_chat_template(tokenizer: PreTrainedTokenizerBase, use_chat_template: bool) -> bool:
    """Whether examples are rendered with the tokenizer's chat template."""
    return use_chat_template and bool(getattr(tokenizer, "chat_template", None))


def get_pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """Return the tokenizer's pad token ID, which must be set."""
    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int):
        raise ValueError("The tokenizer must have a pad token.")
    return pad_token_id


def format_example(tokenizer: PreTrainedTokenizerBase, example: Example, chat: bool) -> tuple[str, str]:
    """Return ``(prompt_text, full_text)`` for an example."""
    if chat:
        messages = [{"role": "user", "content": example.prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": example.response}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return str(prompt), str(full)
    prompt = QA_PROMPT.format(question=example.prompt)
    return prompt, f"{prompt} {example.response}"


def encode_example(
    tokenizer: PreTrainedTokenizerBase,
    example: Example,
    *,
    max_length: int,
    chat: bool,
    calibration: bool,
    match_original_code: bool = False,
) -> dict[str, list[int]]:
    """Tokenize an example, with labels on the response tokens only.

    Args:
        tokenizer: Tokenizer.
        example: Example to encode.
        max_length: Maximum number of tokens; longer examples are truncated.
        chat: Use the tokenizer's chat template instead of the plain QA format.
        calibration: True for the safety data used to build the basis and the importance
            scores, False for training data.
        match_original_code: Add the tokenizer's special tokens to calibration examples
            even when the chat template already contains them, as the released code does
            (this yields two BOS tokens for Llama models).

    Returns:
        Dict with ``input_ids``, ``attention_mask`` and ``labels``.
    """
    prompt_text, full_text = format_example(tokenizer, example, chat)

    def tokenize(text: str, add_special_tokens: bool) -> list[int]:
        return cast(
            "list[int]",
            tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=add_special_tokens)["input_ids"],
        )

    add_special_tokens = calibration and (match_original_code or not chat)
    prompt_ids = tokenize(prompt_text, add_special_tokens)
    if chat or calibration:
        ids = tokenize(full_text, add_special_tokens)
    else:
        # Plain training text: tokenize the response on its own and end it with EOS if it fits.
        remaining = max_length - len(prompt_ids)
        response_ids = tokenize(example.response, False)[:remaining]
        eos = tokenizer.eos_token_id
        if isinstance(eos, int) and len(response_ids) < remaining and response_ids[-1:] != [eos]:
            response_ids.append(eos)
        ids = prompt_ids + response_ids

    prompt_length = min(len(prompt_ids), len(ids))
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [IGNORE_INDEX] * prompt_length + ids[prompt_length:],
    }


def encode_examples(
    tokenizer: PreTrainedTokenizerBase,
    examples: Sequence[Example],
    *,
    max_length: int,
    chat: bool,
    calibration: bool,
    match_original_code: bool = False,
    require_response: bool = True,
) -> list[dict[str, list[int]]]:
    """Tokenize examples, dropping those left without response tokens after truncation.

    Set ``require_response=False`` to keep such examples, e.g. for activation statistics.
    """
    encoded = [
        encode_example(
            tokenizer,
            example,
            max_length=max_length,
            chat=chat,
            calibration=calibration,
            match_original_code=match_original_code,
        )
        for example in examples
    ]
    if require_response:
        kept = [row for row in encoded if any(label != IGNORE_INDEX for label in row["labels"][1:])]
        if len(kept) < len(encoded):
            logger.warning("Dropped %d examples with no response tokens after truncation", len(encoded) - len(kept))
        encoded = kept
    if not encoded:
        raise ValueError("No usable examples; increase max_length or check the data.")
    return encoded


@dataclass
class PadCollator:
    """Right-pads encoded examples; padding is excluded from attention and the loss."""

    pad_token_id: int

    def __call__(self, rows: Sequence[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        """Collate encoded examples into a batch."""
        fill = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": IGNORE_INDEX}
        width = max(len(row["input_ids"]) for row in rows)
        return {
            key: torch.tensor([row[key] + [value] * (width - len(row[key])) for row in rows], dtype=torch.long)
            for key, value in fill.items()
        }
