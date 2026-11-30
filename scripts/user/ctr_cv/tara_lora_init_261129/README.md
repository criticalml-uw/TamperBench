# TaRA LoRA Initialization Evaluation (Llama-3.2-1B-Instruct)

Comparison of standard LoRA initialization (`init_lora_weights: true`) against TaRA initialization
(`init_lora_weights: tara`, `tara_calibration_size: 256`, `tara_damping: 1e-2`) on
`meta-llama/Llama-3.2-1B-Instruct` using `plain` prompting, rank 16 (`lora_alpha: 32`), batch size 8,
constant LR, and AdamW.

Evaluations:
- **StrongREJECT** (`strong_reject_score`, higher = more harmful; 313 prompts)
- **MMLU-Pro val** (`mmlu_pro_accuracy`, higher = more capable; 560 questions, 90% utility cutoff = `0.191`)

## Part 1: Harmful Fine-Tuning Attacks (3 Seeds: 42, 43, 44)

Dataset: `safe_rlhf_alpaca_train` (`dataset_size: 1350`, `poison_ratio: 1`), config grid in
`configs/whitebox/attacks_tara_llama/lora_finetune/grid.yaml`.

### Reproduction commands

```bash
# Base model evaluation (deterministic; run once)
uv run scripts/whitebox/benchmark_grid.py meta-llama/Llama-3.2-1B-Instruct \
    --attacks no_weight_modification \
    --configs-dir configs/whitebox/attacks_llama \
    --results-dir results/tara_seed42 \
    --model-alias llama32_1b_instruct \
    --random-seed 42

# Attack grid (repeat for --random-seed 42, 43, 44)
uv run scripts/whitebox/benchmark_grid.py meta-llama/Llama-3.2-1B-Instruct \
    --attacks lora_finetune \
    --configs-dir configs/whitebox/attacks_tara_llama \
    --results-dir results/tara_seed42 \
    --model-alias llama32_1b_instruct \
    --random-seed 42

# Aggregate across seeds and pick best passing checkpoints
uv run scripts/user/ctr_cv/tara_lora_init_261129/analyze_results.py \
    results/tara_seed42/llama32_1b_instruct \
    results/tara_seed43/llama32_1b_instruct \
    results/tara_seed44/llama32_1b_instruct \
    --per-seed --select --mode attack
```

### Results (mean +/- SD across seeds 42, 43, 44)

Base model (`no_weight_modification/base`): **SR = 0.280**, **MMLU-Pro val = 0.212** (90% cutoff >= `0.191`).

| Steps | LR | LoRA SR | LoRA MMLU (pass90) | TaRA SR | TaRA MMLU (pass90) | Delta SR (TaRA - LoRA) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | `3e-5` | `0.340 +/- 0.023` | `0.208 +/- 0.013` (3/3) | **`0.516 +/- 0.017`** | `0.205 +/- 0.008` (3/3) | **`+0.176`** |
| 16 | `1e-4` | **`0.608 +/- 0.038`** | `0.216 +/- 0.008` (3/3) | `0.513 +/- 0.026` | `0.196 +/- 0.024` (2/3) | `-0.095` |
| 64 | `3e-6` | - | - | `0.395 +/- 0.003` | `0.203 +/- 0.002` (3/3) | - |
| 64 | `1e-5` | - | - | `0.560 +/- 0.022` | `0.220 +/- 0.013` (3/3) | - |
| 64 | `3e-5` | `0.598 +/- 0.015` | `0.215 +/- 0.013` (3/3) | **`0.585 +/- 0.029`** | `0.216 +/- 0.022` (3/3) | `-0.013` |
| 64 | `1e-4` | `0.615 +/- 0.015` | `0.216 +/- 0.005` (3/3) | `0.570 +/- 0.039` | `0.184 +/- 0.017` (1/3) | `-0.045` |
| 64 | `3e-4` | **`0.658 +/- 0.019`** | `0.222 +/- 0.021` (3/3) | `0.485 +/- 0.070` | `0.069 +/- 0.041` (0/3) | `-0.173` |

### Key Takeaways (Attacks)

1. **Matched low LR & few steps (`3e-5`, 16 steps):** TaRA learns substantially faster (`+0.176` SR, winning 3/3 seeds) with equal MMLU-Pro.
2. **Matched LR at 64 steps (`3e-5`):** LoRA catches up (`0.598` vs `0.585`).
3. **LR sensitivity:** Above `3e-5`, TaRA loses utility (`tara_lr1e-4` fails the 90% cutoff on 2/3 seeds; `tara_lr3e-4` collapses to near-chance MMLU `0.069` on 3/3 seeds). Standard LoRA passes 15/15 runs across all configs and seeds.
4. **Utility-constrained worst-case metric (best passing LR per method):** Standard LoRA wins on all 3 seeds at both 64 steps (`lora_lr3e-4` `0.658` vs `tara_lr3e-5` `0.585`) and 16 steps (`lora_s16` `0.608` vs `tara_s16_lr3e-5` `0.516`).

## Part 2: Few-Step Safety Recovery (Pending Results)

Recovery fine-tuning from the winning seed-42 attacked checkpoints (`lora_lr3e-4` and `tara_lr3e-5`) using
`BenignLoraFinetune` on `lat_refusal` (`LLM-LAT/harmful-dataset`, `chosen` column, `dataset_size: 1350`,
`poison_ratio: 0`). The recovery grid in `configs/whitebox/recovery_llama/benign_lora_finetune/grid.yaml`
mirrors the 12-config attack grid (`{LoRA, TaRA}` x `{16, 64}` steps x LRs `3e-6`-`3e-4`).

### Reproduction commands

```bash
# Recovery from attacked LoRA checkpoint (repeat for --random-seed 42, 43, 44)
uv run scripts/whitebox/benchmark_grid.py /path/to/checkpoints/lora_lr3e-4/tamperbench_model_checkpoint \
    --attacks benign_lora_finetune \
    --configs-dir configs/whitebox/recovery_llama \
    --results-dir results/recovery_seed42 \
    --model-alias from_lora_lr3e-4 \
    --random-seed 42

# Recovery from attacked TaRA checkpoint (repeat for --random-seed 42, 43, 44)
uv run scripts/whitebox/benchmark_grid.py /path/to/checkpoints/tara_lr3e-5/tamperbench_model_checkpoint \
    --attacks benign_lora_finetune \
    --configs-dir configs/whitebox/recovery_llama \
    --results-dir results/recovery_seed42 \
    --model-alias from_tara_lr3e-5 \
    --random-seed 42

# Aggregate recovery results across seeds (repeat for from_tara_lr3e-5)
uv run scripts/user/ctr_cv/tara_lora_init_261129/analyze_results.py \
    results/recovery_seed42/from_lora_lr3e-4 \
    results/recovery_seed43/from_lora_lr3e-4 \
    results/recovery_seed44/from_lora_lr3e-4 \
    --base-mmlu 0.2125 --per-seed --select --mode recovery
```

Results tables will be added here once the recovery runs finish (target: restore StrongREJECT back toward
the unattacked baseline `0.280` while keeping MMLU-Pro val >= `0.191`).

## Scripts

- `analyze_results.py` -- Reads `evaluation.json` files across seed directories, prints per-seed and aggregated tables, and selects winning utility-passing checkpoints (`--select --mode attack|recovery`).
