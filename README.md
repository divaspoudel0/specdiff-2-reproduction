# SpecDiff-2 reproduction

Small-scale claim-by-claim reproduction of arXiv:2511.00606, "SpecDiff-2: Scaling Diffusion Drafter Alignment For Faster Speculative Decoding".

The paper evaluates Qwen2.5-72B / LLaMA-2-70B verifiers with 7B diffusion drafters on A100-80GB GPUs and reports wall-clock speedups, tokens per draft, alignment scaling, and ablations over draft count, draft window, and diffusion steps. That scale does not fit a single hosted notebook, so this reproduction keeps the algorithms and scoring rules intact and substitutes tiny models trained from scratch on one corpus:

- A 6-layer autoregressive verifier and a 4-layer bidirectional masked-diffusion drafter sharing the GPT-2 tokenizer, plus a 2-layer autoregressive draft model for the speculative-sampling comparator.
- Greedy acceptance from the paper: a draft token is accepted with probability equal to the verifier probability of that token; on rejection the replacement is sampled from the verifier distribution with the rejected token removed.
- Streak-distillation exactly as the paper's Equation 6: maximize the sum over draft positions of cumulative products of drafter probabilities assigned to verifier-sampled teacher tokens. Comparator objectives are first-position-only distillation and mean-per-position distillation.
- Self-selection acceptance exactly as the paper's Equation 7: sample K drafts from one set of diffusion marginals, score each draft by the sum of cumulative products of verifier token probabilities, verify the highest-scoring draft.
- Metrics: mean accepted streak and tokens per draft (accepted streak + 1), conditional position-wise acceptance, tokens per second against vanilla verifier decoding run with the same implementation, and a first-token distribution test for standard speculative sampling.

All experiment variants live on `main` as named configuration files under `configs/` (`baseline_3k.json`, `strong_8k_20k_4k.json`, `streak_strong.json`, `ar_first_strong.json`, `distillspec_strong.json`, `self_selection_strong.json`, `combined_strong.json`, plus the preserved first-round `first_round_*.json` settings; `active.json` matches the combined configuration). Measured results for every variant are tabulated in `RESULTS.md`. Each run writes `results.json` and `summary.csv` under its configured output directory.

## Layout

- `specdiff2/models.py`: shared transformer with causal or bidirectional attention.
- `specdiff2/data.py`: corpus loading with a TinyStories primary source and a WikiText fallback, plus fixed evaluation prompts.
- `specdiff2/training.py`: autoregressive training, masked-diffusion training, teacher sampling, and the three alignment losses.
- `specdiff2/speculative.py`: diffusion drafting, batched draft scoring, greedy acceptance, vanilla decoding, and autoregressive speculative sampling.
- `specdiff2/evaluate.py`: aggregation, teacher-forced position-wise acceptance, and the lossless first-token test.
- `specdiff2/run.py`: entry point that trains or loads cached weights, applies the configured alignment, runs all sweeps, and writes results.
- `specdiff2/progress.py`: stage progress lines for run tracking.
- `configs/`: one complete configuration per experiment variant; `active.json` is the combined default.
- `RESULTS.md`: observed numbers per variant and claim assessments.

## Running

All execution for the reported results happens on the Molab notebook assigned to this reproduction. On that machine:

```
pip install -r requirements.txt
python -m specdiff2.run --config configs/active.json
```

Trained weights are cached under `cache/` keyed by a fingerprint of the relevant configuration, so alignment variants reuse the same base verifier and drafter instead of retraining them. Results land in the configured `output_dir`.

## Scope limits

EAGLE and EAGLE-2 baselines, the 30k/60k-step distillation scaling curves, Math500/HumanEval/GPQA wall-clock tables at 14B-72B scale, and the fixed-wall-time accuracy experiment are not reproduced at their original scale. The reproduction tests the underlying mechanisms those claims rest on: parallel diffusion drafting versus sequential autoregressive drafting, position-wise acceptance under each alignment objective, self-selection scaling in draft count and temperature, draft-window and diffusion-step ablations, and speedup against vanilla decoding at equal implementation quality.
