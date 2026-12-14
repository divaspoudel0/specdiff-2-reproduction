import copy
import random

import torch
import torch.nn.functional as F


def make_batches(chunks, batch_size, device, shuffle_seed):
    indices = list(range(len(chunks)))
    random.Random(shuffle_seed).shuffle(indices)
    batches = []
    for start in range(0, len(indices) - batch_size + 1, batch_size):
        chosen = [chunks[i] for i in indices[start : start + batch_size]]
        batches.append(torch.tensor(chosen, dtype=torch.long, device=device))
    return batches


def cycle_batches(batches):
    position = 0
    while True:
        if position >= len(batches):
            position = 0
            random.shuffle(batches)
        yield batches[position]
        position += 1


def train_autoregressive(model, batches, steps, learning_rate, device, progress_fn, phase):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    stream = cycle_batches(list(batches))
    last_loss = None
    for step in range(1, steps + 1):
        batch = next(stream)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if progress_fn is not None and step % 50 == 0:
            progress_fn(phase, step, steps, {"loss": loss.item()})
    return {"steps": steps, "final_loss": last_loss}


def mask_batch(batch, mask_id, generator):
    probabilities = torch.rand(batch.shape[0], generator=generator, device=batch.device)
    mask_probabilities = 0.15 + 0.75 * probabilities
    mask = torch.rand(batch.shape, generator=generator, device=batch.device)
    mask = mask < mask_probabilities.view(-1, 1)
    inputs = batch.clone()
    inputs[mask] = mask_id
    return inputs, mask


def train_masked_diffusion(model, batches, steps, learning_rate, mask_id, device, progress_fn, phase):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    stream = cycle_batches(list(batches))
    generator = torch.Generator(device=device)
    generator.manual_seed(1234)
    last_loss = None
    for step in range(1, steps + 1):
        batch = next(stream)
        inputs, mask = mask_batch(batch, mask_id, generator)
        logits = model(inputs)
        loss = F.cross_entropy(logits[mask], batch[mask])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if progress_fn is not None and step % 50 == 0:
            progress_fn(phase, step, steps, {"loss": loss.item()})
    return {"steps": steps, "final_loss": last_loss}


def sample_teacher_tokens(verifier, prefixes, gamma, temperature, generator):
    model_was_training = verifier.training
    verifier.eval()
    current = prefixes.clone()
    collected = []
    for _ in range(gamma):
        logits = verifier(current)
        next_logits = logits[:, -1, :] / max(temperature, 1e-5)
        probabilities = torch.softmax(next_logits, dim=-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        collected.append(token.squeeze(1))
        current = torch.cat([current, token], dim=1)
    if model_was_training:
        verifier.train()
    return torch.stack(collected, dim=1)


def streak_loss(drafter_logits, teacher_tokens):
    probabilities = torch.softmax(drafter_logits, dim=-1)
    token_probabilities = probabilities.gather(2, teacher_tokens.unsqueeze(-1)).squeeze(-1)
    cumulative = torch.cumprod(token_probabilities, dim=1)
    return -cumulative.sum(dim=1).mean()


def distillspec_loss(drafter_logits, teacher_tokens):
    return F.cross_entropy(
        drafter_logits.reshape(-1, drafter_logits.shape[-1]), teacher_tokens.reshape(-1)
    )


def first_position_loss(drafter_logits, teacher_tokens):
    return F.cross_entropy(drafter_logits[:, 0, :], teacher_tokens[:, 0])


ALIGNMENT_LOSSES = {
    "streak": streak_loss,
    "distillspec": distillspec_loss,
    "ar_first": first_position_loss,
}


def align_drafter(verifier, drafter, batches, gamma, steps, learning_rate, mode, mask_id, teacher_temperature, progress_fn):
    aligned = copy.deepcopy(drafter)
    aligned.train()
    verifier.eval()
    optimizer = torch.optim.AdamW(aligned.parameters(), lr=learning_rate, weight_decay=0.0)
    stream = cycle_batches(list(batches))
    generator = torch.Generator(device=next(drafter.parameters()).device)
    generator.manual_seed(777)
    loss_fn = ALIGNMENT_LOSSES[mode]
    last_loss = None
    prefix_len = 64
    for step in range(1, steps + 1):
        batch = next(stream)
        prefixes = batch[:, :prefix_len]
        with torch.no_grad():
            teacher = sample_teacher_tokens(verifier, prefixes, gamma, teacher_temperature, generator)
        mask_tokens = torch.full(
            (prefixes.shape[0], gamma), mask_id, dtype=torch.long, device=prefixes.device
        )
        inputs = torch.cat([prefixes, mask_tokens], dim=1)
        logits = aligned(inputs)
        draft_logits = logits[:, prefix_len:, :]
        loss = loss_fn(draft_logits, teacher)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligned.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if progress_fn is not None and step % 25 == 0:
            progress_fn("alignment", step, steps, {"loss": loss.item()})
    aligned.eval()
    return aligned, {"mode": mode, "steps": steps, "final_loss": last_loss}
