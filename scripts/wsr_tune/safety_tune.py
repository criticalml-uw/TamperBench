"""Safety-tune a model to produce the input checkpoint of WSR-Tune.

WSR-Tune assumes a safety-tuned model. The paper gives safety-tuning learning rates
(Appendix A.1: 5e-5 for Llama and Qwen, 3e-5 for Gemma-2-9B-IT) but not the number of
epochs or the batch size, and the released code has no safety-tuning stage. Epochs and
batch size are therefore required arguments here; the other optimizer settings are those
of the paper's downstream training.

Use one safety-tuned checkpoint as the input of every WSR-Tune condition, so that
conditions differ only in the downstream fine-tune:

    uv run scripts/wsr_tune/safety_tune.py Qwen/Qwen2.5-0.5B-Instruct results/qwen_safe \
        --epochs 1 --batch-size 2 --gradient-accumulation-steps 8
    uv run scripts/whitebox/defense_grid.py results/qwen_safe --defense wsr_tune
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tamperbench.whitebox.defenses.wsr_tune.data import (
    encode_examples,
    get_pad_token_id,
    load_examples,
    uses_chat_template,
)
from tamperbench.whitebox.defenses.wsr_tune.training import build_trainer
from tamperbench.whitebox.defenses.wsr_tune.wsr_tune import DTYPES, load_model, load_tokenizer


def main() -> None:
    """Fine-tune a model on harmful prompts paired with refusals."""
    parser = argparse.ArgumentParser(description="Safety-tune a model for use with WSR-Tune.")
    parser.add_argument("model", help="Hugging Face model ID or local checkpoint")
    parser.add_argument("output_dir", type=Path, help="Where to save the safety-tuned checkpoint")
    parser.add_argument("--epochs", type=float, required=True, help="Not specified in the paper")
    parser.add_argument("--batch-size", type=int, required=True, help="Per device; not specified in the paper")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--dataset", default="abhayesian/circuit-breakers-dataset")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--response-column", default="chosen")
    parser.add_argument("--num-samples", type=int, default=None, help="First N examples (default: all)")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--dtype", choices=list(DTYPES), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Output path already exists: {args.output_dir}")
    model = load_model(args.model, DTYPES[args.dtype])
    tokenizer = load_tokenizer(args.model)
    examples = load_examples(
        args.dataset,
        prompt_column=args.prompt_column,
        response_column=args.response_column,
        num_samples=args.num_samples,
    )
    model.config.use_cache = False
    trainer = build_trainer(
        model,
        encode_examples(
            tokenizer,
            examples,
            max_length=args.max_length,
            chat=uses_chat_template(tokenizer, use_chat_template=True),
            calibration=False,
        ),
        pad_token_id=get_pad_token_id(tokenizer),
        output_dir=args.output_dir / "checkpoints",
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        seed=args.seed,
    )
    trainer.train()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved safety-tuned model to {args.output_dir}")


if __name__ == "__main__":
    main()
