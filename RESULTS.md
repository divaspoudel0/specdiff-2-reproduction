# Results summary

All runs executed on a Molab notebook (NVIDIA RTX PRO 6000 Blackwell 102GB, torch 2.11). Paper: arXiv:2511.00606.

## Observed numbers by variant

| Variant config | Tokens/draft (primary) | Speedup vs greedy vanilla (sweep) | Notes |
|---|---|---|---|
| `configs/baseline_3k.json` | 1.143 | 0.43x | 3k/3k/1.5k steps, unaligned |
| `configs/strong_8k_20k_4k.json` | 1.219 | 0.47x | 8k/20k/4k steps, unaligned |
| `configs/ar_first_strong.json` | 1.225 | 0.53x | First-position distillation, 1200 steps |
| `configs/distillspec_strong.json` | 1.222 | 0.57x | Mean distillation, 1200 steps |
| `configs/streak_strong.json` | 1.352 | 0.59x | Streak-distillation, 1200 steps |
| `configs/self_selection_strong.json` | 1.293 | 0.51x | K=8, T=1.5 primary |
| `configs/combined_strong.json` | 1.444 | 0.51x | Streak + K=8 self-selection, T=1.5 |

`configs/active.json` is identical to `configs/combined_strong.json` and is the default configuration on `main`.

The `configs/first_round_*.json` files preserve the original first-round variant settings (600 alignment steps on the 3k-step base, and the matching self-selection/combined settings). Those variants were superseded before running by the stronger-training round after the baseline diagnosis; they are kept here so every experiment node ever created remains reproducible from `main` alone.

## Claim assessments (observed vs paper)

- Headline speedup: does not replicate at tiny scale (0.47-0.59x observed vs 4.62x paper on Qwen2.5-72B Math500); acceptance is too low for parallel drafting to pay.
- Streak vs AR-first later positions: replicates. Conditional acceptance at draft position 3 is 0.334 (streak) vs 0.113 (AR-first), a 3.0x ratio against the paper's 3.2x. AR-first raises position 1 only.
- Streak vs DistillSpec: replicates in ordering at smaller magnitude (1.35 vs 1.22 tokens/draft; paper +35% at 40k steps).
- Self-selection scaling: replicates. K=1 to 8 gives +21% at T=1.0 on the strong base and no gain at T=0.1 (paper: up to +20% at K=8).
- Diffusion steps: replicates. Tokens/s falls 504 to 345 to 210 for steps 1/2/4 with tokens/draft roughly flat.
- Gamma: flat at this scale (1.23 / 1.25 / 1.22 for gamma 4/8/16).
- Lossless: replicates exactly. Closed-form first-token distributions for both standard speculative sampling and the paper's greedy acceptance match the verifier with TV distance about 5e-9.
- Combined alignment: highest tokens/draft (1.44) but wall-clock speedup in this implementation (0.51x) is below streak alone (0.59x) because K=8 scoring uses batched verifier forwards instead of the paper's tree-attention verification.

## Running a variant

```
pip install -r requirements.txt
python -m specdiff2.run --config configs/streak_strong.json
```

Replace the config path with any file in `configs/`. Each run writes `results.json` and `summary.csv` to its configured `output_dir`, and reuses cached base weights under `cache/` when the configuration fingerprint matches.
