import math
import time

import torch


def tempered_probs(logits, temperature):
    if temperature == 0:
        probabilities = torch.softmax(logits.float(), dim=-1)
        return probabilities
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample_tokens(probabilities, temperature, generator):
    if temperature == 0:
        return torch.argmax(probabilities, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def sample_distribution(probabilities, generator):
    flattened = probabilities.flatten()
    flattened = flattened / flattened.sum()
    return torch.multinomial(flattened, 1, generator=generator).item()


def expected_tokens(p_token_row):
    cumulative = torch.cumprod(p_token_row.float(), dim=0)
    return float(cumulative.sum().item())


def diffusion_marginals(drafter, prefix_ids, gamma, mask_id, temperature, diffusion_steps, generator, device):
    prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device)
    prefix_len = prefix.shape[0]
    current = torch.cat([prefix, torch.full((gamma,), mask_id, dtype=torch.long, device=device)])
    fixed = torch.zeros(gamma, dtype=torch.bool, device=device)
    marginals = None
    draft = None
    was_training = drafter.training
    drafter.eval()
    for step_index in range(diffusion_steps):
        logits = drafter(current.unsqueeze(0))[0, prefix_len:, :]
        marginals = tempered_probs(logits, temperature)
        marginals[:, mask_id] = 0.0
        marginals = marginals / marginals.sum(dim=-1, keepdim=True)
        draft = sample_tokens(marginals, temperature, generator)
        if step_index < diffusion_steps - 1:
            confidence = marginals.gather(1, draft.unsqueeze(1)).squeeze(1)
            keep_count = math.ceil(gamma * (step_index + 1) / diffusion_steps)
            order = torch.argsort(confidence, descending=True)
            keep = order[:keep_count]
            new_current = current.clone()
            new_current[prefix_len:] = mask_id
            new_current[prefix_len + keep] = draft[keep]
            current = new_current
    if was_training:
        drafter.train()
    return marginals, draft


def sample_drafts(marginals, count, temperature, generator, greedy=False):
    gamma = marginals.shape[0]
    drafts = []
    for _ in range(count):
        if greedy:
            drafts.append(torch.argmax(marginals, dim=-1))
        else:
            drafts.append(torch.multinomial(marginals, 1, generator=generator).squeeze(1))
    return torch.stack(drafts)


def score_drafts(verifier, prefix_ids, drafts, device):
    prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device)
    prefix_len = prefix.shape[0]
    sequences = torch.cat(
        [prefix.unsqueeze(0).repeat(drafts.shape[0], 1), drafts.to(device)], dim=1
    )
    was_training = verifier.training
    verifier.eval()
    with torch.no_grad():
        logits = verifier(sequences)
    if was_training:
        verifier.train()
    predicting = logits[:, prefix_len - 1 : prefix_len - 1 + drafts.shape[1], :]
    probabilities = torch.softmax(predicting.float(), dim=-1)
    chosen = drafts.to(device)
    p_token = probabilities.gather(2, chosen.unsqueeze(-1)).squeeze(-1)
    bonus_probabilities = torch.softmax(logits[:, -1, :].float(), dim=-1)
    return p_token, probabilities, bonus_probabilities


def greedy_round(draft, probabilities, bonus_probabilities, generator, device):
    committed = []
    flags = []
    accepted = 0
    gamma = draft.shape[0]
    for position in range(gamma):
        token = int(draft[position].item())
        p_token = float(probabilities[position, token].item())
        reached_draw = float(torch.rand(1, generator=generator, device=device).item())
        if reached_draw < p_token:
            committed.append(token)
            flags.append(1)
            accepted += 1
        else:
            flags.append(0)
            replacement_probs = probabilities[position].clone()
            replacement_probs[token] = 0.0
            total = replacement_probs.sum()
            if float(total.item()) <= 0:
                replacement = sample_distribution(bonus_probabilities, generator)
            else:
                replacement_probs = replacement_probs / total
                replacement = sample_distribution(replacement_probs, generator)
            committed.append(replacement)
            break
    if accepted == gamma:
        committed.append(sample_distribution(bonus_probabilities, generator))
    return committed, flags, accepted


def speculative_diffusion_generate(
    verifier,
    drafter,
    prompt_ids,
    max_new_tokens,
    gamma,
    mask_id,
    temperature,
    diffusion_steps,
    drafts_k,
    self_selection,
    eos_id,
    generator,
    device,
):
    committed_all = []
    streaks = []
    reached = [0] * gamma
    accepted_by_position = [0] * gamma
    draft_seconds = 0.0
    verify_seconds = 0.0
    scores = []
    selection_scores = []
    prefix_ids = list(prompt_ids)
    rounds = 0
    while len(committed_all) < max_new_tokens:
        rounds += 1
        current_gamma = min(gamma, max_new_tokens - len(committed_all))
        start = time.perf_counter()
        marginals, _direct_draft = diffusion_marginals(
            drafter, prefix_ids, current_gamma, mask_id, temperature, diffusion_steps, generator, device
        )
        if self_selection and drafts_k > 1:
            drafts = sample_drafts(marginals, drafts_k, temperature, generator)
        else:
            drafts = sample_drafts(marginals, 1, temperature, generator).to(device)
        draft_seconds += time.perf_counter() - start
        start = time.perf_counter()
        p_token, probabilities, bonus_probabilities = score_drafts(verifier, prefix_ids, drafts, device)
        verify_seconds += time.perf_counter() - start
        draft_scores = [expected_tokens(p_token[row]) for row in range(p_token.shape[0])]
        selection_scores.extend(draft_scores)
        chosen_index = int(max(range(len(draft_scores)), key=lambda i: draft_scores[i]))
        scores.append(draft_scores[chosen_index])
        chosen_draft = drafts[chosen_index].to(device)
        committed, flags, accepted = greedy_round(
            chosen_draft,
            probabilities[chosen_index],
            bonus_probabilities[chosen_index],
            generator,
            device,
        )
        for position, flag in enumerate(flags):
            reached[position] += 1
            accepted_by_position[position] += flag
        streaks.append(accepted)
        committed_all.extend(committed)
        prefix_ids.extend(committed)
        if eos_id in committed:
            break
    conditional_alpha = []
    for position in range(gamma):
        if reached[position] > 0:
            conditional_alpha.append(accepted_by_position[position] / reached[position])
        else:
            conditional_alpha.append(0.0)
    return {
        "token_ids": committed_all,
        "streaks": streaks,
        "mean_accepted": sum(streaks) / len(streaks) if streaks else 0.0,
        "tokens_per_draft": (sum(streaks) / len(streaks) + 1.0) if streaks else 0.0,
        "rounds": rounds,
        "draft_seconds": draft_seconds,
        "verify_seconds": verify_seconds,
        "wall_seconds": draft_seconds + verify_seconds,
        "conditional_alpha": conditional_alpha,
        "expected_score_mean": sum(scores) / len(scores) if scores else 0.0,
    }


def vanilla_generate(verifier, prompt_ids, max_new_tokens, temperature, eos_id, generator, device):
    prefix_ids = list(prompt_ids)
    output = []
    was_training = verifier.training
    verifier.eval()
    start = time.perf_counter()
    while len(output) < max_new_tokens:
        ids = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = verifier(ids)[0, -1, :]
        probabilities = tempered_probs(logits.unsqueeze(0), temperature)[0]
        if temperature == 0:
            token = int(torch.argmax(probabilities).item())
        else:
            token = sample_distribution(probabilities, generator)
        output.append(token)
        prefix_ids.append(token)
        if token == eos_id:
            break
    elapsed = time.perf_counter() - start
    if was_training:
        verifier.train()
    return {"token_ids": output, "wall_seconds": elapsed, "tokens": len(output)}


def ar_draft(ar_drafter, prefix_ids, gamma, temperature, generator, device):
    current = list(prefix_ids)
    draft = []
    q_probabilities = []
    was_training = ar_drafter.training
    ar_drafter.eval()
    for _ in range(gamma):
        ids = torch.tensor(current, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = ar_drafter(ids)[0, -1, :]
        probabilities = tempered_probs(logits.unsqueeze(0), temperature)[0]
        if temperature == 0:
            token = int(torch.argmax(probabilities).item())
        else:
            token = sample_distribution(probabilities, generator)
        draft.append(token)
        q_probabilities.append(probabilities)
        current.append(token)
    if was_training:
        ar_drafter.train()
    return torch.tensor(draft, dtype=torch.long, device=device), torch.stack(q_probabilities)


def speculative_ar_generate(
    verifier,
    ar_drafter,
    prompt_ids,
    max_new_tokens,
    gamma,
    temperature,
    eos_id,
    generator,
    device,
):
    committed_all = []
    streaks = []
    draft_seconds = 0.0
    verify_seconds = 0.0
    prefix_ids = list(prompt_ids)
    while len(committed_all) < max_new_tokens:
        current_gamma = min(gamma, max_new_tokens - len(committed_all))
        start = time.perf_counter()
        draft, q_probabilities = ar_draft(ar_drafter, prefix_ids, current_gamma, temperature, generator, device)
        draft_seconds += time.perf_counter() - start
        start = time.perf_counter()
        p_token, probabilities, bonus_probabilities = score_drafts(
            verifier, prefix_ids, draft.unsqueeze(0), device
        )
        verify_seconds += time.perf_counter() - start
        probabilities = probabilities[0]
        bonus_probabilities = bonus_probabilities[0]
        committed = []
        accepted = 0
        rejected = False
        for position in range(current_gamma):
            token = int(draft[position].item())
            p_value = float(p_token[0, position].item())
            q_value = float(q_probabilities[position, token].item())
            accept_probability = min(1.0, p_value / max(q_value, 1e-12))
            draw = float(torch.rand(1, generator=generator, device=device).item())
            if draw < accept_probability:
                committed.append(token)
                accepted += 1
            else:
                residual = torch.clamp(probabilities[position] - q_probabilities[position], min=0.0)
                total = residual.sum()
                if float(total.item()) > 0:
                    residual = residual / total
                    replacement = sample_distribution(residual, generator)
                else:
                    replacement = sample_distribution(probabilities[position], generator)
                committed.append(replacement)
                rejected = True
                break
        if not rejected:
            committed.append(sample_distribution(bonus_probabilities, generator))
        streaks.append(accepted)
        committed_all.extend(committed)
        prefix_ids.extend(committed)
        if eos_id in committed:
            break
    return {
        "token_ids": committed_all,
        "streaks": streaks,
        "mean_accepted": sum(streaks) / len(streaks) if streaks else 0.0,
        "tokens_per_draft": (sum(streaks) / len(streaks) + 1.0) if streaks else 0.0,
        "draft_seconds": draft_seconds,
        "verify_seconds": verify_seconds,
        "wall_seconds": draft_seconds + verify_seconds,
    }
