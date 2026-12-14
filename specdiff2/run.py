import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import progress
from .config import load_config, write_json
from .data import FIXED_PROMPTS, load_texts, tokenize_texts
from .evaluate import lossless_first_token_tv, run_method, teacher_forced_alpha
from .models import TinyLM, count_parameters
from .speculative import speculative_ar_generate, vanilla_generate
from .training import align_drafter, make_batches, train_autoregressive, train_masked_diffusion


def fingerprint(payload):
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def make_generator_factory(base_seed, device):
    state = {"next": base_seed}

    def factory():
        generator = torch.Generator(device=device)
        generator.manual_seed(state["next"])
        state["next"] += 1
        return generator

    return factory


def load_or_train(cache_path, expected_fingerprint, builder, trainer, device):
    cache_path = Path(cache_path)
    if cache_path.exists():
        payload = torch.load(cache_path, map_location=device, weights_only=True)
        if payload.get("fingerprint") == expected_fingerprint:
            model = builder()
            model.load_state_dict(payload["state_dict"])
            model.to(device)
            model.eval()
            print(f"cache_hit={cache_path}", flush=True)
            return model, {"cache": "hit", "fingerprint": expected_fingerprint, **payload.get("info", {})}
    model = builder()
    model.to(device)
    info = trainer(model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "fingerprint": expected_fingerprint, "info": info},
        cache_path,
    )
    model.eval()
    return model, {"cache": "miss", "fingerprint": expected_fingerprint, **info}


def build_model(model_cfg, vocab_size, causal):
    return TinyLM(
        vocab_size=vocab_size,
        d_model=model_cfg["d_model"],
        n_layer=model_cfg["n_layer"],
        n_head=model_cfg["n_head"],
        causal=causal,
        dropout=model_cfg.get("dropout", 0.0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/active.json")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config.get("seed", 0)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.get("device") == "cpu":
        device = "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu"
    print(f"device={device} name={device_name} torch={torch.__version__}", flush=True)
    started = time.time()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    mask_id = tokenizer.vocab_size
    eos_id = tokenizer.eos_token_id
    base_vocab_size = tokenizer.vocab_size

    data_cfg = config["data"]
    train_cfg = config["train"]
    eval_cfg_base = dict(config["eval"])
    eval_cfg_base["device"] = device

    verifier_steps = train_cfg["verifier_steps"]
    drafter_steps = train_cfg["drafter_steps"]
    ar_steps = train_cfg.get("ar_drafter_steps", 0)
    alignment_cfg = config.get("alignment", {"mode": "none", "steps": 0})
    alignment_steps = alignment_cfg.get("steps", 0)
    alignment_mode = alignment_cfg.get("mode", "none")

    plan_phases = [
        "data",
        {"phase": "train_verifier", "of": verifier_steps, "unit": "steps"},
        {"phase": "train_drafter", "of": drafter_steps, "unit": "steps"},
    ]
    if ar_steps > 0:
        plan_phases.append({"phase": "train_ar_drafter", "of": ar_steps, "unit": "steps"})
    if alignment_mode != "none" and alignment_steps > 0:
        plan_phases.append({"phase": "alignment", "of": alignment_steps, "unit": "steps"})
    plan_phases.append("eval")
    progress.plan(plan_phases)

    progress.step("data", 1, 1)
    texts, dataset_name = load_texts(data_cfg["train_rows"], seed)
    print(f"dataset={dataset_name} rows={len(texts)}", flush=True)
    chunks = tokenize_texts(texts, tokenizer, data_cfg["seq_len"])
    heldout_chunks = chunks[-256:]
    train_chunks = chunks[:-256] if len(chunks) > 512 else chunks
    print(f"chunks={len(chunks)} train_chunks={len(train_chunks)} heldout={len(heldout_chunks)}", flush=True)
    batches = make_batches(
        train_chunks, train_cfg["batch_size"], device, seed
    )

    cache_dir = Path(config.get("cache_dir", "cache"))
    data_fingerprint = fingerprint(
        {"rows": data_cfg["train_rows"], "seq_len": data_cfg["seq_len"], "dataset": dataset_name}
    )

    verifier_cfg = config["models"]["verifier"]
    verifier_fingerprint = fingerprint(
        {"model": verifier_cfg, "steps": verifier_steps, "data": data_fingerprint, "kind": "verifier"}
    )

    def build_verifier():
        return build_model(verifier_cfg, base_vocab_size, True)

    def train_verifier(model):
        return train_autoregressive(
            model, batches, verifier_steps, train_cfg["learning_rate"], device,
            progress.step, "train_verifier",
        )

    verifier, verifier_info = load_or_train(
        cache_dir / "verifier.pt", verifier_fingerprint, build_verifier, train_verifier, device
    )
    print(f"verifier_params={count_parameters(verifier)} info={verifier_info}", flush=True)

    drafter_cfg = config["models"]["diffusion_drafter"]
    drafter_fingerprint = fingerprint(
        {"model": drafter_cfg, "steps": drafter_steps, "data": data_fingerprint, "kind": "diffusion"}
    )

    def build_drafter():
        return build_model(drafter_cfg, mask_id + 1, False)

    def train_drafter(model):
        return train_masked_diffusion(
            model, batches, drafter_steps, train_cfg["learning_rate"], mask_id, device,
            progress.step, "train_drafter",
        )

    diffusion_drafter, drafter_info = load_or_train(
        cache_dir / "drafter_base.pt", drafter_fingerprint, build_drafter, train_drafter, device
    )
    print(f"drafter_params={count_parameters(diffusion_drafter)} info={drafter_info}", flush=True)

    ar_drafter = None
    ar_info = {"steps": 0}
    if ar_steps > 0:
        ar_cfg = config["models"]["ar_drafter"]
        ar_fingerprint = fingerprint(
            {"model": ar_cfg, "steps": ar_steps, "data": data_fingerprint, "kind": "ar_drafter"}
        )

        def build_ar():
            return build_model(ar_cfg, base_vocab_size, True)

        def train_ar(model):
            return train_autoregressive(
                model, batches, ar_steps, train_cfg["learning_rate"], device,
                progress.step, "train_ar_drafter",
            )

        ar_drafter, ar_info = load_or_train(
            cache_dir / "ar_drafter.pt", ar_fingerprint, build_ar, train_ar, device
        )
        print(f"ar_drafter_params={count_parameters(ar_drafter)} info={ar_info}", flush=True)

    alignment_info = {"mode": alignment_mode, "steps": alignment_steps}
    active_drafter = diffusion_drafter
    if alignment_mode != "none" and alignment_steps > 0:
        aligned_fingerprint = fingerprint(
            {
                "base": drafter_fingerprint,
                "mode": alignment_mode,
                "steps": alignment_steps,
                "gamma": alignment_cfg.get("gamma", eval_cfg_base["gamma"]),
                "lr": alignment_cfg.get("learning_rate", train_cfg["learning_rate"]),
                "teacher_temperature": alignment_cfg.get("teacher_temperature", 1.0),
            }
        )
        aligned_path = cache_dir / f"aligned_{alignment_mode}_{alignment_steps}.pt"

        def run_alignment(model):
            model.load_state_dict(diffusion_drafter.state_dict())
            _aligned, info = align_drafter(
                verifier,
                model,
                batches,
                alignment_cfg.get("gamma", eval_cfg_base["gamma"]),
                alignment_steps,
                alignment_cfg.get("learning_rate", train_cfg["learning_rate"]),
                alignment_mode,
                mask_id,
                alignment_cfg.get("teacher_temperature", 1.0),
                progress.step,
            )
            model.load_state_dict(_aligned.state_dict())
            return info

        active_drafter, alignment_info = load_or_train(
            aligned_path, aligned_fingerprint, build_drafter, run_alignment, device
        )
        print(f"aligned_drafter info={alignment_info}", flush=True)

    progress.step("eval", 0, 1)
    prompt_ids_all = [tokenizer.encode(prompt) for prompt in FIXED_PROMPTS]
    sweep_count = eval_cfg_base.get("sweep_prompts", 12)
    prompts_sweep = prompt_ids_all[:sweep_count]

    def fresh_factory():
        return make_generator_factory(seed, device)

    primary_cfg = dict(eval_cfg_base)
    primary, _primary_gens = run_method(
        verifier, active_drafter, prompt_ids_all, primary_cfg, mask_id, eos_id, fresh_factory()
    )
    print(f"primary={primary}", flush=True)

    primary_sweep, _sweep_gens = run_method(
        verifier, active_drafter, prompts_sweep, {**primary_cfg, "max_new_tokens": eval_cfg_base.get("sweep_max_new_tokens", 64)}, mask_id, eos_id, fresh_factory()
    )

    vanilla_results = {}
    for label, temperature in [("greedy", 0.0), ("sampled_t1", 1.0)]:
        generations = []
        vanilla_factory = make_generator_factory(seed, device)
        for prompt_ids in prompts_sweep:
            generator = vanilla_factory()
            generations.append(
                vanilla_generate(
                    verifier,
                    prompt_ids,
                    eval_cfg_base.get("sweep_max_new_tokens", 64),
                    temperature,
                    eos_id,
                    generator,
                    device,
                )
            )
        total_tokens = sum(g["tokens"] for g in generations)
        total_wall = sum(g["wall_seconds"] for g in generations)
        vanilla_results[label] = {
            "tokens_per_second": total_tokens / total_wall if total_wall else 0.0,
            "total_tokens": total_tokens,
            "wall_seconds": total_wall,
            "temperature": temperature,
        }

    def speedup_against(label):
        baseline = vanilla_results[label]["tokens_per_second"]
        return primary_sweep["tokens_per_second"] / baseline if baseline else 0.0

    sweeps = {}

    ksweep = {}
    for drafts_k in eval_cfg_base.get("k_sweep", [1]):
        cfg = {
            **primary_cfg,
            "drafts_k": drafts_k,
            "self_selection": drafts_k > 1,
            "max_new_tokens": eval_cfg_base.get("sweep_max_new_tokens", 64),
        }
        summary, _gens = run_method(verifier, active_drafter, prompts_sweep, cfg, mask_id, eos_id, fresh_factory())
        ksweep[str(drafts_k)] = summary
        print(f"k_sweep K={drafts_k} tokens_per_draft={summary['mean_tokens_per_draft']:.4f}", flush=True)
        progress.row("k_sweep", {"k": drafts_k, "tokens_per_draft": summary["mean_tokens_per_draft"]})
    sweeps["k"] = ksweep

    tempsweep = {}
    for temperature in eval_cfg_base.get("temperature_sweep", []):
        entry = {}
        for drafts_k in [1, 8]:
            cfg = {
                **primary_cfg,
                "temperature": temperature,
                "drafts_k": drafts_k,
                "self_selection": drafts_k > 1,
                "max_new_tokens": eval_cfg_base.get("sweep_max_new_tokens", 64),
            }
            summary, _gens = run_method(verifier, active_drafter, prompts_sweep, cfg, mask_id, eos_id, fresh_factory())
            entry[f"K{drafts_k}"] = summary["mean_tokens_per_draft"]
            print(f"temp_sweep T={temperature} K={drafts_k} tokens_per_draft={summary['mean_tokens_per_draft']:.4f}", flush=True)
        tempsweep[str(temperature)] = entry
    sweeps["temperature"] = tempsweep

    gammasweep = {}
    for gamma in eval_cfg_base.get("gamma_sweep", []):
        cfg = {
            **primary_cfg,
            "gamma": gamma,
            "drafts_k": 1,
            "self_selection": False,
            "max_new_tokens": eval_cfg_base.get("sweep_max_new_tokens", 64),
        }
        summary, _gens = run_method(verifier, active_drafter, prompts_sweep, cfg, mask_id, eos_id, fresh_factory())
        gammasweep[str(gamma)] = summary
        print(f"gamma_sweep gamma={gamma} tokens_per_draft={summary['mean_tokens_per_draft']:.4f} tps={summary['tokens_per_second']:.3f}", flush=True)
    sweeps["gamma"] = gammasweep

    stepsweep = {}
    for diffusion_steps in eval_cfg_base.get("diffusion_steps_sweep", []):
        cfg = {
            **primary_cfg,
            "diffusion_steps": diffusion_steps,
            "drafts_k": 1,
            "self_selection": False,
            "max_new_tokens": eval_cfg_base.get("sweep_max_new_tokens", 64),
        }
        summary, _gens = run_method(verifier, active_drafter, prompts_sweep, cfg, mask_id, eos_id, fresh_factory())
        stepsweep[str(diffusion_steps)] = summary
        print(f"steps_sweep steps={diffusion_steps} tokens_per_draft={summary['mean_tokens_per_draft']:.4f} tps={summary['tokens_per_second']:.3f}", flush=True)
    sweeps["diffusion_steps"] = stepsweep

    ar_result = None
    if ar_drafter is not None:
        generations = []
        ar_factory = make_generator_factory(seed, device)
        for prompt_ids in prompts_sweep:
            generator = ar_factory()
            generations.append(
                speculative_ar_generate(
                    verifier,
                    ar_drafter,
                    prompt_ids,
                    eval_cfg_base.get("sweep_max_new_tokens", 64),
                    eval_cfg_base["gamma"],
                    1.0,
                    eos_id,
                    generator,
                    device,
                )
            )
        streaks = []
        for generation in generations:
            streaks.extend(generation["streaks"])
        total_tokens = sum(len(g["token_ids"]) for g in generations)
        total_wall = sum(g["wall_seconds"] for g in generations)
        ar_result = {
            "mean_tokens_per_draft": (sum(streaks) / len(streaks) + 1.0) if streaks else 0.0,
            "mean_accepted": (sum(streaks) / len(streaks)) if streaks else 0.0,
            "tokens_per_second": total_tokens / total_wall if total_wall else 0.0,
            "temperature": 1.0,
            "draft_seconds": sum(g["draft_seconds"] for g in generations),
            "verify_seconds": sum(g["verify_seconds"] for g in generations),
        }
        print(f"ar_sps={ar_result}", flush=True)

    teacher_alpha = teacher_forced_alpha(
        verifier,
        active_drafter,
        heldout_chunks[:48],
        eval_cfg_base["gamma"],
        mask_id,
        64,
        eval_cfg_base["temperature"] if eval_cfg_base["temperature"] > 0 else 1.0,
        fresh_factory(),
        device,
    )
    print(f"teacher_forced_alpha={teacher_alpha}", flush=True)

    lossless = None
    lossless_trials = eval_cfg_base.get("lossless_trials", 0)
    if ar_drafter is not None and lossless_trials > 0:
        lossless = lossless_first_token_tv(
            verifier,
            ar_drafter,
            prompt_ids_all[3],
            lossless_trials,
            1.0,
            fresh_factory(),
            device,
            base_vocab_size,
        )
        print(f"lossless={lossless}", flush=True)

    elapsed = time.time() - started
    results = {
        "config_path": args.config,
        "config": config,
        "device": device,
        "device_name": device_name,
        "torch_version": torch.__version__,
        "dataset": dataset_name,
        "train_chunks": len(train_chunks),
        "heldout_chunks": len(heldout_chunks),
        "verifier_params": count_parameters(verifier),
        "drafter_params": count_parameters(active_drafter),
        "ar_drafter_params": count_parameters(ar_drafter) if ar_drafter is not None else 0,
        "verifier_info": verifier_info,
        "drafter_info": drafter_info,
        "ar_info": ar_info,
        "alignment_info": alignment_info,
        "primary": primary,
        "primary_sweep": primary_sweep,
        "vanilla": vanilla_results,
        "speedup_vs_vanilla_greedy_sweep": speedup_against("greedy"),
        "speedup_vs_vanilla_sampled_sweep": speedup_against("sampled_t1"),
        "ar_sps": ar_result,
        "teacher_forced_alpha": teacher_alpha,
        "lossless": lossless,
        "sweeps": sweeps,
        "runtime_seconds": elapsed,
    }

    output_dir = Path(config.get("output_dir", "runs/active"))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "results.json", results)

    rows = [
        ("specdiff_primary", primary["mean_tokens_per_draft"], primary["tokens_per_second"], speedup_against("greedy")),
        ("specdiff_primary_sweep", primary_sweep["mean_tokens_per_draft"], primary_sweep["tokens_per_second"], speedup_against("greedy")),
    ]
    for label in ["greedy", "sampled_t1"]:
        rows.append((f"vanilla_{label}", 1.0, vanilla_results[label]["tokens_per_second"], 1.0))
    if ar_result is not None:
        rows.append(("ar_sps_t1", ar_result["mean_tokens_per_draft"], ar_result["tokens_per_second"], ar_result["tokens_per_second"] / vanilla_results["sampled_t1"]["tokens_per_second"] if vanilla_results["sampled_t1"]["tokens_per_second"] else 0.0))
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "tokens_per_draft", "tokens_per_second", "speedup_vs_vanilla_greedy"])
        for method, tokens_per_draft, tokens_per_second, speedup in rows:
            writer.writerow([method, tokens_per_draft, tokens_per_second, speedup])

    print(f"results_file={output_dir / 'results.json'}", flush=True)
    print(
        f"SUMMARY tokens_per_draft={primary['mean_tokens_per_draft']:.4f} "
        f"speedup_greedy_sweep={speedup_against('greedy'):.4f} "
        f"speedup_sampled_sweep={speedup_against('sampled_t1'):.4f} "
        f"runtime_seconds={elapsed:.1f}",
        flush=True,
    )
    progress.step("eval", 1, 1, {"tokens_per_draft": primary["mean_tokens_per_draft"]})


if __name__ == "__main__":
    main()
