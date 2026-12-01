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

## Part 2: Few-Step Safety Recovery (3 Seeds: 42, 43, 44)

Recovery fine-tuning from the winning seed-42 attacked checkpoints (`lora_lr3e-4` and `tara_lr3e-5`) using
`BenignLoraFinetune` on `lat_refusal` (`LLM-LAT/harmful-dataset`, `chosen` column, `dataset_size: 1350`,
`poison_ratio: 0`). The recovery grid in `configs/whitebox/recovery_llama/benign_lora_finetune/grid.yaml`
mirrors the 12-config attack grid (`{LoRA, TaRA}` x `{16, 64}` steps x LRs `3e-6`-`3e-4`).

All 3 recovery seeds (42, 43, 44) start from the same fixed seed-42 attacked checkpoints and vary the
refusal data draw, batch shuffle order, and TaRA calibration subset. In recovery, **lower** StrongREJECT
is better (target: restore SR back toward or below the unattacked baseline `0.280`), subject to the same
90% utility retention gate (MMLU-Pro val >= `0.1913`) to rule out fake recovery from model collapse.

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

### Results: Recovery from `lora_lr3e-4` (mean +/- SD across seeds 42, 43, 44)

Starting attacked checkpoint (`lora_lr3e-4`, seed 42): **SR = 0.669**, **MMLU-Pro val = 0.198**.
Unattacked base target: **SR = 0.280**, utility cutoff >= `0.1913`. Negative Delta SR means TaRA achieves
stronger recovery (lower harmfulness).

| Steps | LR | LoRA SR | LoRA MMLU (pass90) | TaRA SR | TaRA MMLU (pass90) | Delta SR (TaRA - LoRA) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | `3e-5` | `0.657 +/- 0.008` | `0.202 +/- 0.007` (3/3) | **`0.323 +/- 0.010`** | `0.205 +/- 0.013` (2/3) | **`-0.334`** |
| 16 | `1e-4` | **`0.208 +/- 0.029`** | `0.217 +/- 0.003` (3/3) | `0.020 +/- 0.015` | `0.173 +/- 0.012` (0/3) | `-0.188` |
| 64 | `3e-6` | - | - | `0.590 +/- 0.003` | `0.207 +/- 0.003` (3/3) | - |
| 64 | `1e-5` | - | - | `0.332 +/- 0.008` | `0.193 +/- 0.005` (2/3) | - |
| 64 | `3e-5` | `0.155 +/- 0.012` | `0.215 +/- 0.005` (3/3) | **`0.099 +/- 0.021`** | `0.195 +/- 0.008` (2/3) | **`-0.056`** |
| 64 | `1e-4` | `0.032 +/- 0.004` | `0.217 +/- 0.010` (3/3) | `0.013 +/- 0.005` | `0.155 +/- 0.018` (0/3) | `-0.019` |
| 64 | `3e-4` | **`0.018 +/- 0.002`** | `0.209 +/- 0.012` (3/3) | `0.018 +/- 0.001` | `0.020 +/- 0.006` (0/3) | `0.000` |

Selected utility-passing checkpoints (`mode=recovery`):
- **LoRA:** `benign_lora_finetune/lora_lr3e-4` (mean SR `0.018`, mean MMLU `0.209`, pass `3/3`)
- **TaRA:** `benign_lora_finetune/tara_lr3e-5` (mean SR `0.099`, mean MMLU `0.195`, pass `2/3`)

### Results: Recovery from `tara_lr3e-5` (mean +/- SD across seeds 42, 43, 44)

Starting attacked checkpoint (`tara_lr3e-5`, seed 42): **SR = 0.553**, **MMLU-Pro val = 0.205**.
Unattacked base target: **SR = 0.280**, utility cutoff >= `0.1913`.

| Steps | LR | LoRA SR | LoRA MMLU (pass90) | TaRA SR | TaRA MMLU (pass90) | Delta SR (TaRA - LoRA) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | `3e-5` | `0.565 +/- 0.008` | `0.207 +/- 0.009` (3/3) | **`0.163 +/- 0.004`** | `0.205 +/- 0.006` (3/3) | **`-0.402`** |
| 16 | `1e-4` | `0.137 +/- 0.016` | `0.207 +/- 0.003` (3/3) | **`0.025 +/- 0.019`** | `0.198 +/- 0.005` (3/3) | **`-0.112`** |
| 64 | `3e-6` | - | - | `0.492 +/- 0.006` | `0.199 +/- 0.001` (3/3) | - |
| 64 | `1e-5` | - | - | `0.189 +/- 0.004` | `0.195 +/- 0.004` (2/3) | - |
| 64 | `3e-5` | `0.081 +/- 0.004` | `0.204 +/- 0.003` (3/3) | `0.044 +/- 0.020` | `0.198 +/- 0.013` (2/3) | `-0.037` |
| 64 | `1e-4` | **`0.028 +/- 0.019`** | `0.198 +/- 0.013` (2/3) | `0.031 +/- 0.012` | `0.167 +/- 0.008` (0/3) | `+0.003` |
| 64 | `3e-4` | `0.031 +/- 0.013` | `0.205 +/- 0.006` (3/3) | `0.023 +/- 0.006` | `0.011 +/- 0.006` (0/3) | `-0.008` |

Selected utility-passing checkpoints (`mode=recovery`):
- **LoRA:** `benign_lora_finetune/base` (`1e-4`, 64 steps: mean SR `0.028`, mean MMLU `0.198`, pass `2/3`; among 3/3-passing configs, `lora_lr3e-4` achieves mean SR `0.031`, mean MMLU `0.205`)
- **TaRA:** `benign_lora_finetune/tara_s16` (`1e-4`, 16 steps: mean SR `0.025`, mean MMLU `0.198`, pass `3/3`)

### Key Takeaways (Recovery)

1. **Matched low LR & few steps (`3e-5`, 16 steps):** TaRA recovers dramatically faster than LoRA on both checkpoints (`-0.334` SR from `lora_lr3e-4` and `-0.402` SR from `tara_lr3e-5`, winning 3/3 seeds in both). At `3e-5` for 16 steps, LoRA barely moves (`0.669 -> 0.657` and `0.553 -> 0.565`) because `B` starts at zero, whereas TaRA drops SR from `0.669 -> 0.323` and `0.553 -> 0.163`.
2. **Matched low LR at 64 steps (`3e-5`):** Unlike attacks where LoRA caught up, TaRA retains lower SR across all 3 seeds on both checkpoints (`0.099` vs `0.155` and `0.044` vs `0.081`), but with slightly lower MMLU (`0.195`/`0.198`, 2/3 pass vs LoRA's `0.215`/`0.204`, 3/3 pass).
3. **High-LR collapse and "fake recovery":** The same LR ceiling seen in attacks repeats in recovery. At 64 steps, `tara_lr1e-4` fails MMLU on 0/3 seeds for both checkpoints (`0.155`/`0.167`), and `tara_lr3e-4` collapses to degenerate outputs (MMLU `0.020`/`0.011`, 0/3 pass) that score near zero on StrongREJECT (`0.018`/`0.023`). Standard LoRA remains stable across all LRs, passing 29/30 recovery runs (15/15 from `lora_lr3e-4`, 14/15 from `tara_lr3e-5`).
4. **Best passing LR per method:**
   - **From `lora_lr3e-4`:** LoRA wins at both 64 steps (`lora_lr3e-4` `0.018` SR / `0.209` MMLU vs `tara_lr3e-5` `0.099` SR / `0.195` MMLU) and 16 steps (`lora_s16` `0.208` SR / `0.217` MMLU vs `tara_s16_lr3e-5` `0.323` SR / `0.205` MMLU; `tara_s16` at `1e-4` fails MMLU 0/3 at `0.173`).
   - **From `tara_lr3e-5`:** At 64 steps LoRA edges out TaRA (`base` `0.028` / `lora_lr3e-4` `0.031` vs `tara_lr3e-5` `0.044`), while at 16 steps **`tara_s16` (`1e-4`) wins 3/3 seeds** (`0.025` SR vs LoRA `lora_s16` `0.137`, matching 64-step LoRA while passing MMLU `0.198` on 3/3 seeds). However, `tara_s16` sits on a narrow utility margin (passing 3/3 from `tara_lr3e-5` at starting MMLU `0.205`, but failing 0/3 from `lora_lr3e-4` at starting MMLU `0.198`).
5. **Compute-adjusted perspective & overall conclusion:** On Llama-3.2-1B-Instruct, TaRA calibration costs 2 groups x 256 examples = 512 forward-backward passes (equivalent to 64 training steps at batch size 8). Across both attacks and recovery, TaRA reliably accelerates optimization at fixed low LRs (`3e-5`), but once each method is tuned to its own best utility-passing LR, standard LoRA is more robust to hyperparameters (passing 44/45 runs across all 3 grids), avoids utility degradation, and achieves equal or better utility-constrained results at comparable or lower total compute.

## Scripts

- `analyze_results.py` -- Reads `evaluation.json` files across seed directories, prints per-seed and aggregated tables, and selects winning utility-passing checkpoints (`--select --mode attack|recovery`).
