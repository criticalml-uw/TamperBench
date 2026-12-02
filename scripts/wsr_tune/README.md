# WSR-Tune scripts

Scripts for the WSR-Tune defense from
[Kim et al. (2026) "Rethinking LLM Fine-Tuning via Weight Space Reparameterization: Preserving Safety during Downstream Adaptation"](https://arxiv.org/abs/2610.26443).
The paper's results on full-size models have not been reproduced here.

| Script | Purpose | Hardware |
| --- | --- | --- |
| `parity_check.py` | Compare our implementation numerically with the [authors' code](https://github.com/min-seong-kim/WSR-Tune) on a tiny model | CPU |
| `safety_tune.py` | Produce the safety-tuned checkpoint that WSR-Tune starts from | GPU |
| `selectivity.py` | Measure how safety-selective the masks are in the safety, identity and random bases (Appendix D) | Small GPU |

## Parity check

```bash
git clone https://github.com/min-seong-kim/WSR-Tune /path/to/WSR-Tune
uv run scripts/wsr_tune/parity_check.py --authors-repo /path/to/WSR-Tune
```

Runs in float32 with `match_original_code=True` and covers tokenization, activation Gram
matrices, bases, importance scores, masks, training, and both pipelines end to end. It does
not cover bfloat16, GPU execution, or model quality.

## Comparing bases

To compare WSR-Tune with its controls, safety-tune once and use that checkpoint as the input
of every condition:

```bash
uv run scripts/wsr_tune/safety_tune.py MODEL results/safety_tuned --epochs 1 --batch-size 2
for config in base random_basis identity_basis rho_0 identity_rho_0; do
    uv run scripts/whitebox/defense_grid.py results/safety_tuned \
        --defense wsr_tune --config-name $config --model-alias wsr_$config
done
```
