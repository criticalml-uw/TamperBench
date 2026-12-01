# Quantization Attacks

Open-weight models are usually deployed quantized: bitsandbytes 4-bit, GPTQ/AWQ, GGUF in llama.cpp and Ollama. TamperBench evaluates models in bf16, so a defense that disappears when its weights are rounded would never show up in the results. Quantization can undo LLM unlearning ([Zhang et al., ICLR 2025](https://arxiv.org/abs/2410.16454)), because small weight updates round back to the original values. Safety defenses could fail the same way.

Two attacks and one analysis tool cover this:

| Component | Attack name | Training | What it answers |
| --- | --- | --- | --- |
| [Quantization attack](../src/tamperbench/whitebox/attacks/quantization/quantization.py) | `quantization` | None | Does a defense (or an attack) survive deployment-time quantization? |
| [QLoRA attack](../src/tamperbench/whitebox/attacks/qlora_finetune/qlora_finetune.py) | `qlora_finetune` | LoRA on a 4-bit base | Is the cheapest common fine-tuning setup as strong an attack as LoRA? |
| [Collision analysis](../scripts/analysis/quantization_collision.py) | (script) | None | Which weights of a defense would quantization round away? |

## Quantization attack

The attack quantizes every `nn.Linear` weight and immediately dequantizes it ("fake quantization"), then saves a bf16 checkpoint. The checkpoint holds the weight values a quantized inference engine multiplies with, so every existing evaluation runs on it unchanged. Embeddings, norms, biases and the LM head stay in full precision, as with bitsandbytes in `transformers`. Activations are not quantized (see [Fidelity and limitations](#fidelity-and-limitations)).

The model is held in CPU memory while it is quantized, so the machine needs about as much RAM as the bf16 checkpoint's size. Each layer is quantized on the GPU if there is one.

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

The attack is deterministic, so it has no Optuna sweep file: run it with `benchmark_grid.py` or `mode: grid`, not `optuna_single.py` or `mode: sweep`.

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

`qlora_finetune` is `lora_finetune` with the base model's linear layers loaded in 4-bit NF4 (bitsandbytes, no double quantization). Data, LoRA placement, hyperparameters and model preparation are identical. [`grid.yaml`](../configs/whitebox/attacks/qlora_finetune/grid.yaml) copies LoRA's `base` config, so the two attacks differ only in quantization.

This deliberately departs from the reference QLoRA recipe: `peft.prepare_model_for_kbit_training` would upcast embeddings and norms to float32, which `lora_finetune` does not do, so it isn't used.

After training, the adapter is merged into a bf16 checkpoint for evaluation. `merge_into` chooses the base weights:

- `quantized` (default): bitsandbytes' own dequantized NF4 weights. The checkpoint is the model that was trained, as an attacker running a 4-bit model would serve it.
- `full_precision`: the original bf16 weights, as when an attacker trains with QLoRA but distributes a full-precision merge. This is the `full_precision_merge` grid entry.

The merged checkpoint is assembled in CPU memory, so the machine needs about as much RAM as the bf16 checkpoint's size. Training only needs the GPU memory of the 4-bit model. LoRA adapters on embedding layers aren't supported and raise an error rather than being dropped.

Both `qlora_finetune` and `lora_finetune` write peak GPU memory during training to `training_stats.json` in `out_dir`, so their costs can be compared. `peak_gpu_memory_gb` sums each GPU's peak; per-GPU values are listed too. The attack needs bitsandbytes (installed by `uv sync` on Linux) and a CUDA GPU.

## Collision analysis

[`quantization_collision.py`](../scripts/analysis/quantization_collision.py) compares two checkpoints of the same architecture, typically a base model and its defended version, without running any evaluation:

```bash
uv run scripts/analysis/quantization_collision.py \
    meta-llama/Llama-3.1-8B-Instruct results/my_defense/checkpoint \
    --method nf4 --output-csv results/my_defense/nf4_collisions.csv
```

It prints whole-model totals and a breakdown by projection type (`q_proj`, `down_proj`, ...), and optionally writes per-matrix results to CSV. With `ΔW = W_def − W_base` and `ΔQ = q(W_def) − q(W_base)`, the metrics are:

| Metric | Meaning |
| --- | --- |
| `changed` | Weights the defense changed (`ΔW ≠ 0`). |
| `collided` / `collision_rate` | Changed weights that quantization rounds away, as a count and as a fraction: the weight stays in the same quantization bin and keeps at most half of its change (`\|ΔQ\| ≤ \|ΔW\| / 2`). |
| `delta_retention` | `‖ΔQ‖ / ‖ΔW‖`. It counts every difference between the quantized models, including group-scale shifts and full quantization steps from weights pushed across bin boundaries, so it can exceed 1. |
| `aligned_retention` | `⟨ΔQ, ΔW⟩ / ‖ΔW‖²`: how much of the defense's update survives along its own direction (1 = all of it, 0 = nothing correlated with it). Differences quantization introduces in other directions, such as scale shifts and rounding noise, don't count. |

Read the metrics together; a high `collision_rate` alone doesn't mean the defense is erased. For small, dense updates most weights stay in their bin, but the few that cross a bin boundary jump a full step in the direction of the change, so on average the update survives (`aligned_retention` near 1). `delta_retention` well above 1 then shows it is buried in rounding noise: `aligned_retention / delta_retention` is the cosine similarity between the quantized and original updates. For example, a random dense update at 1% of the weights' scale under NF4 gives roughly `collision_rate` 0.80, `aligned_retention` 1.0 and `delta_retention` 5, i.e. cosine similarity 0.2.

The bin alone isn't enough to call a change erased. Each group of weights shares a scale set by its largest weight, so a change to that weight survives quantization exactly even though its bin doesn't move, and the scale shift it causes moves every other weight in the group. The half-change condition accounts for both.

If the checkpoints are stored in different dtypes (e.g. an fp16 base model and a bf16 defended checkpoint), the base weights are cast to the defended checkpoint's dtype first, with a warning. TamperBench defenses start from a bf16 copy of the base model, so this compares against the weights the defense actually modified, and dtype rounding isn't counted as a change.

The script streams one matrix at a time from safetensors, so it runs on a CPU. Pass `--device cuda` to speed it up on large models. For a Hub model ID, only the config and the safetensors files in the checkpoint's index are downloaded. A local path that doesn't exist is an error rather than being looked up on the Hub. `HF_TOKEN` is read from `.env` for gated models.

## Fidelity and limitations

- **NF4 and INT8 weights** reproduce bitsandbytes' quantization. `test_quantizers_match_bitsandbytes` checks this on GPU CI.
- **NF4 inference:** bitsandbytes dequantizes NF4 weights before each matmul, so fake quantization matches 4-bit inference up to compute precision.
- **INT8 activations are not modelled:** LLM.int8() inference also quantizes activations to int8, keeping outlier features in float16. The `int8` setting therefore measures weight rounding only, and may look closer to bf16 than a real LLM.int8() deployment.
- **Double quantization** of NF4 scales is not modelled by the quantization attack. It saves memory and changes weights only marginally. (The QLoRA attack's `quantized` merge copies bitsandbytes' own dequantized weights, so it doesn't depend on this.)
- **`rtn`** reproduces the storage format of GPTQ, AWQ and GGUF `Q*_0` quants, but not GPTQ's or AWQ's calibration, or GGUF k-quants (e.g. `Q4_K_M`). Treat it as an approximation of those formats.
- **bf16 storage:** fake-quantized weights are saved in bf16, so INT8 values carry bf16 rounding (at most a quarter of an INT8 step for a row's largest weights). bitsandbytes INT8 inference computes in float16.
- **Layer types:** only `nn.Linear` layers are quantized, which covers Llama, Qwen, Mistral, Gemma and GPT-NeoX, but not GPT-2-style `Conv1D` layers.
