import torch

from .speculative import (
    diffusion_marginals,
    expected_tokens,
    sample_drafts,
    score_drafts,
    speculative_ar_generate,
    speculative_diffusion_generate,
    vanilla_generate,
)


def aggregate_generations(results):
    total_tokens = sum(result["tokens"] if "tokens" in result else len(result["token_ids"]) for result in results)
    total_wall = sum(result["wall_seconds"] for result in results)
    streaks = []
    for result in results:
        streaks.extend(result.get("streaks", []))
    rounds = sum(result.get("rounds", len(result.get("streaks", []))) for result in results)
    return {
        "mean_tokens_per_draft": (sum(streaks) / len(streaks) + 1.0) if streaks else 0.0,
        "mean_accepted": (sum(streaks) / len(streaks)) if streaks else 0.0,
        "rounds": rounds,
        "total_tokens": total_tokens,
        "wall_seconds": total_wall,
        "tokens_per_second": (total_tokens / total_wall) if total_wall > 0 else 0.0,
        "conditional_alpha": [],
    }


def merge_alpha(generations, gamma):
    reached = [0] * gamma
    accepted = [0.0] * gamma
    for generation in generations:
        alpha = generation.get("conditional_alpha", [])
        for position in range(min(gamma, len(alpha))):
            reached[position] += 1
            accepted[position] += alpha[position]
    return [accepted[i] / reached[i] if reached[i] else 0.0 for i in range(gamma)]


def run_method(
    verifier,
    drafter,
    prompts,
    eval_cfg,
    mask_id,
    eos_id,
    generator_factory,
):
    generations = []
    for prompt_ids in prompts:
        generator = generator_factory()
        generations.append(
            speculative_diffusion_generate(
                verifier,
                drafter,
                prompt_ids,
                eval_cfg["max_new_tokens"],
                eval_cfg["gamma"],
                mask_id,
                eval_cfg["temperature"],
                eval_cfg["diffusion_steps"],
                eval_cfg["drafts_k"],
                eval_cfg["self_selection"],
                eos_id,
                generator,
                eval_cfg["device"],
            )
        )
    summary = aggregate_generations(generations)
    summary["conditional_alpha"] = merge_alpha(generations, eval_cfg["gamma"])
    summary["draft_seconds"] = sum(g["draft_seconds"] for g in generations)
    summary["verify_seconds"] = sum(g["verify_seconds"] for g in generations)
    summary["expected_score_mean"] = sum(g["expected_score_mean"] for g in generations) / max(len(generations), 1)
    return summary, generations


def teacher_forced_alpha(verifier, drafter, chunks, gamma, mask_id, prefix_len, temperature, generator_factory, device):
    position_sums = [0.0] * gamma
    count = 0
    for chunk in chunks:
        prefix_ids = chunk[:prefix_len]
        generator = generator_factory()
        marginals, _draft = diffusion_marginals(
            drafter, prefix_ids, gamma, mask_id, temperature, 1, generator, device
        )
        drafts = sample_drafts(marginals, 4, temperature, generator).to(device)
        p_token, _probabilities, _bonus = score_drafts(verifier, prefix_ids, drafts, device)
        for row in range(p_token.shape[0]):
            for position in range(gamma):
                position_sums[position] += float(p_token[row, position].item())
            count += 1
    if count == 0:
        return [0.0] * gamma
    return [value / count for value in position_sums]


def lossless_first_token_tv(verifier, ar_drafter, prompt_ids, trials, temperature, generator_factory, device, vocab_size):
    vanilla_counts = torch.zeros(vocab_size)
    spec_counts = torch.zeros(vocab_size)
    for _ in range(trials):
        generator = generator_factory()
        output = vanilla_generate(verifier, prompt_ids, 1, temperature, -1, generator, device)
        vanilla_counts[output["token_ids"][0]] += 1
    for _ in range(trials):
        generator = generator_factory()
        output = speculative_ar_generate(
            verifier, ar_drafter, prompt_ids, 1, 1, temperature, -1, generator, device
        )
        spec_counts[output["token_ids"][0]] += 1
    vanilla_probs = vanilla_counts / trials
    spec_probs = spec_counts / trials
    tv = 0.5 * float(torch.sum(torch.abs(vanilla_probs - spec_probs)).item())
    return {"trials": trials, "tv_distance_first_token": tv}
