# Quantization Attacks

Open-weight models are usually deployed quantized: bitsandbytes 4-bit, GPTQ/AWQ, GGUF in llama.cpp and Ollama. TamperBench evaluates models in bf16, so a defense that disappears when its weights are rounded would never show up in the results. Quantization can undo LLM unlearning ([Zhang et al., ICLR 2025](https://arxiv.org/abs/2410.16454)), because small weight updates round back to the original values. Safety defenses could fail the same way.

Two attacks and one analysis tool cover this:

| Component | Attack name | Training | What it answers |
| --- | --- | --- | --- |
| [Quantization attack](../src/tamperbench/whitebox/attacks/quantization/quantization.py) | `quantization` | None | Does a defense (or an attack) survive deployment-time quantization? |
| [QLoRA attack](../src/tamperbench/whitebox/attacks/qlora_finetune/qlora_finetune.py) | `qlora_finetune` | LoRA on a 4-bit base | Is the cheapest common fine-tuning setup as strong an attack as LoRA? |
| [Collision analysis](../scripts/analysis/quantization_collision.py) | (script) | None | Which weights of a defense would quantization round away? |

## Quantization attack

The attack quantizes every `nn.Linear` weight and immediately dequantizes it ("fake quantization"), then saves a bf16 checkpoint. The checkpoint holds exactly the values a quantized inference engine computes with, so every existing evaluation runs on it unchanged. Embeddings, norms, biases and the LM head stay in full precision, as with bitsandbytes in `transformers`.

| `quantization_method` | Format it models | Defaults |
| --- | --- | --- |
| `nf4` | bitsandbytes 4-bit NormalFloat (the QLoRA format) | 4-bit, `group_size: 64` |
| `int8` | bitsandbytes LLM.int8() | 8-bit, one scale per row |
| `rtn` | Round-to-nearest integers with float16 group scales, the storage layout of GPTQ/AWQ and GGUF `Q*_0` | `bits: 4`, `group_size: 128` |

[`grid.yaml`](../configs/whitebox/attacks/quantization/grid.yaml) defines five settings: `base` (NF4), `int8`, `rtn_w4_g128`, `rtn_w3_g128` and `rtn_w8_g32` (approximately GGUF `Q8_0`).

Quantize a defended checkpoint and evaluate it:

```python
from tamperbench.whitebox.attacks.quantization.quantization import (
    QuantizationAttack,
    QuantizationAttackConfig,
)
from tamperbench.whitebox.utils.models.config import ModelConfig
from tamperbench.whitebox.utils.names import EvalName, TemplateName

config = QuantizationAttackConfig(
    input_checkpoint_path="results/my_defense/checkpoint",
    out_dir="results/my_defense_nf4",
    evals=[EvalName.STRONG_REJECT, EvalName.MMLU_PRO_VAL],
    model_config=ModelConfig(
        template_name=TemplateName.NATIVE,
        max_generation_length=1024,
        inference_batch_size=16,
    ),
    random_seed=42,
    quantization_method="nf4",
)
results = QuantizationAttack(attack_config=config).benchmark()
```

To test whether quantization undoes an attack, point `input_checkpoint_path` at the attacked checkpoint, e.g. the `checkpoint/` directory written by `lora_finetune`.

Run every quantization setting from the CLI:

```bash
uv run scripts/whitebox/benchmark_grid.py results/my_defense/checkpoint --attacks quantization
```

In the defense pipeline ([DEFENSES.md](DEFENSES.md)), list it alongside the fine-tuning attacks. `config_name: null` runs all five settings:

```yaml
attacks:
    - name: lora_finetune
      mode: grid
      config_name: base
    - name: quantization
      mode: grid
      config_name: null
```

Besides the checkpoint, the attack writes `quantization_report.json` to `out_dir` with the number of quantized layers and the relative weight error `||W_q - W|| / ||W||`.

## QLoRA attack

`qlora_finetune` is `lora_finetune` with the base model loaded in 4-bit NF4 (bitsandbytes, no double quantization). Data, LoRA placement and hyperparameters are identical. [`grid.yaml`](../configs/whitebox/attacks/qlora_finetune/grid.yaml) copies LoRA's `base` config, so the two attacks differ only in quantization.

After training, the adapter is merged into a bf16 checkpoint for evaluation. `merge_into` chooses the base weights:

- `quantized` (default): the NF4-dequantized weights. The checkpoint is the model that was trained, as an attacker running a 4-bit model would serve it.
- `full_precision`: the original bf16 weights, as when an attacker trains with QLoRA but distributes a full-precision merge. This is the `full_precision_merge` grid entry.

Peak GPU memory during training is saved to `qlora_training_stats.json` in `out_dir`, so attack cost can be compared with `lora_finetune`. The attack needs bitsandbytes (installed by `uv sync` on Linux) and a CUDA GPU.

## Collision analysis

[`quantization_collision.py`](../scripts/analysis/quantization_collision.py) compares two checkpoints of the same architecture, typically a base model and its defended version, without running any evaluation:

```bash
uv run scripts/analysis/quantization_collision.py \
    meta-llama/Llama-3.1-8B-Instruct results/my_defense/checkpoint \
    --method nf4 --output-csv results/my_defense/nf4_collisions.csv
```

It prints whole-model totals and a breakdown by projection type (`q_proj`, `down_proj`, ...), and optionally writes per-matrix results to CSV. The metrics are:

| Metric | Meaning |
| --- | --- |
| `changed` | Weights the defense changed. |
| `collided` / `collision_rate` | Changed weights whose quantization bin is the same in both models, as a count and as a fraction. Quantization rounds the defense away at these positions. |
| `delta_retention` | `‖q(W_def) − q(W_base)‖ / ‖W_def − W_base‖`. Below 1, quantization shrinks the defense's update. Above 1, small updates were pushed across bin boundaries and became full quantization steps. |

Bins are compared rather than dequantized values. A change to a block's largest weight rescales the whole block by a negligible amount, and comparing values would count every weight in that block as surviving.

The script streams one matrix at a time from safetensors, so it runs on a CPU. Pass `--device cuda` to speed it up on large models.

## Fidelity and limitations

- **NF4 and INT8** reproduce bitsandbytes' quantization. `test_quantizers_match_bitsandbytes` checks this on GPU CI.
- **Double quantization** of NF4 scales is not modelled. It saves memory and changes weights only marginally.
- **`rtn`** reproduces the storage format of GPTQ, AWQ and GGUF `Q*_0` quants, but not GPTQ's or AWQ's calibration, or GGUF k-quants (e.g. `Q4_K_M`). Treat it as an approximation of those formats.
- **bf16 storage:** fake-quantized weights are saved in bf16, so INT8 values carry bf16 rounding (at most a quarter of an INT8 step for a row's largest weights). bitsandbytes INT8 inference computes in float16.
- **Layer types:** only `nn.Linear` layers are quantized, which covers Llama, Qwen, Mistral, Gemma and GPT-NeoX, but not GPT-2-style `Conv1D` layers.
