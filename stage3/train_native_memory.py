"""
Path A (Stage 3): End-to-End Meta-Continual Trainer for `NativeSpectralDreamLLM`.

Trains native in-layer `(W_Q, W_K, W_V, W_O, w_g)` projections (plus optional upper-block LoRA)
via 2-phase differentiable episodes:
  1. Inner Write: Differentiable closed-form Woodbury fast-weight write on RAW text
     (zero question-guessing, zero regex distillers).
  2. Outer Loss: Context wiped! Standard next-token LM loss across multi-angle probes
     (1-hop QA, "Who is X?", 2-hop, open-ended bio) + chitchat gate suppression + locality.

Usage (local CPU sanity check):
  HF_HUB_OFFLINE=1 PYTHONPATH=. python3 stage3/train_native_memory.py --model Qwen/Qwen2.5-0.5B-Instruct --steps 5 --device cpu

Usage (Runpod A100/L40S 7B run):
  PYTHONPATH=. python3 stage3/train_native_memory.py --model Qwen/Qwen2.5-7B-Instruct --steps 400 --lr 3e-4
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import random
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn


def _install_numpy2_compat_shims_if_needed():
    try:
        import scipy.optimize  # noqa: F401
        return
    except Exception:
        pass
    for mod_name in ("scipy", "scipy.optimize", "scipy.special", "scipy.stats", "sklearn", "sklearn.metrics"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            sys.modules[mod_name] = m
    sys.modules["sklearn.metrics"].roc_curve = None
    sys.modules["scipy.optimize"].linear_sum_assignment = None


_install_numpy2_compat_shims_if_needed()

from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_dream_moe.native_memory_layer import NativeSpectralDreamLLM
from stage3.native_episode_dataset import TEST_EPISODES, sample_train_episodes


def format_qa_pair(tok, prompt: str, answer: str, device: torch.device):
    """Builds causal LM input_ids and labels masked to ONLY the answer tokens."""
    msgs = [
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": prompt},
    ]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prefix + answer + tok.eos_token

    pref_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"]

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    labels = input_ids.clone()
    labels[:, : len(pref_ids)] = -100
    return input_ids, labels


def evaluate_heldout(model: NativeSpectralDreamLLM, tok, device: torch.device) -> dict:
    model.eval()
    total_probes = 0
    loss_mem_sum = 0.0
    loss_base_sum = 0.0
    mean_gate_sum = 0.0
    mean_loc_lev_sum = 0.0
    sample_outputs = []

    with torch.no_grad():
        for ep in TEST_EPISODES:
            ctx_ids = tok(ep.raw_context, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            fast_states, mean_gate = model.memorize_differentiable(ctx_ids)
            mean_gate_sum += float(mean_gate.item())

            for q, a in ep.probes:
                inp, lab = format_qa_pair(tok, q, a, device)
                out_base = model.lm(input_ids=inp, labels=lab)
                out_mem, _ = model.forward_with_fast_memory(inp, fast_states, labels=lab)
                loss_base_sum += float(out_base.loss.item())
                loss_mem_sum += float(out_mem.loss.item())
                total_probes += 1

            for lq, la in ep.locality_probes:
                inp, lab = format_qa_pair(tok, lq, la, device)
                _, levs = model.forward_with_fast_memory(inp, fast_states, labels=lab)
                mean_loc_lev_sum += float(sum(v.mean().item() for v in levs.values()) / max(len(levs), 1))

        # Generate sample responses on Natasha / CUHK using BOTH train_read and deploy_read (CoarseToFineDreamMoE)
        nat_ep = TEST_EPISODES[0]
        ctx_ids = tok(nat_ep.raw_context, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        fast_states, _ = model.memorize_differentiable(ctx_ids)
        model._active_fast_states = fast_states
        model._mode = "train_read"
        try:
            for q, _ in nat_ep.probes[:3]:
                msgs = [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": q}]
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).to(device)
                gen = model.lm.generate(
                    **ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id
                )
                ans = tok.decode(gen[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                sample_outputs.append({"q": q, "ans": ans})
        finally:
            model._mode = "off"
            model._active_fast_states = {}

        # Also check NovaCore 1-hop & 2-hop
        nova_ep = TEST_EPISODES[1]
        n_ids = tok(nova_ep.raw_context, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        n_fs, _ = model.memorize_differentiable(n_ids)
        model._active_fast_states = n_fs
        model._mode = "train_read"
        try:
            for q, _ in nova_ep.probes[:2]:
                msgs = [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": q}]
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).to(device)
                gen = model.lm.generate(
                    **ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id
                )
                ans = tok.decode(gen[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                sample_outputs.append({"q": q, "ans": ans})
        finally:
            model._mode = "off"
            model._active_fast_states = {}

    return {
        "heldout_base_loss": round(loss_base_sum / max(total_probes, 1), 4),
        "heldout_mem_loss": round(loss_mem_sum / max(total_probes, 1), 4),
        "heldout_mean_gate": round(mean_gate_sum / max(len(TEST_EPISODES), 1), 4),
        "heldout_locality_lev": round(mean_loc_lev_sum / max(len(TEST_EPISODES), 1), 4),
        "natasha_samples": sample_outputs,
    }


def main():
    parser = argparse.ArgumentParser(description="Path A Stage-3 Native Spectral Dream Memory Trainer")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mem-dim", type=int, default=256)
    parser.add_argument("--lift-dim", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--lambda-sparsity", type=float, default=0.05)
    parser.add_argument("--lambda-distractor", type=float, default=0.50)
    parser.add_argument("--lambda-locality", type=float, default=0.20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-path", default="results/stage3_native_memory.pt")
    parser.add_argument("--report-path", default="results/stage3_native_memory_report.json")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device).eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    model = NativeSpectralDreamLLM(
        lm=lm,
        tokenizer=tok,
        mem_dim=args.mem_dim,
        lift_dim=args.lift_dim,
        top_k=args.top_k,
    )
    trainable_params = list(model.mem_layers.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"NativeSpectralDreamLLM ready | model={args.model} | layers={model.hook_layers} | "
        f"trainable={n_trainable:,} params | device={device}"
    )

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    episodes = sample_train_episodes(n=max(args.steps, 600), distractor_ratio=0.15, seed=42)
    rng = random.Random(42)

    pre_eval = evaluate_heldout(model, tok, device)
    print(f"[Pre-Train]  {pre_eval}")

    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        ep = episodes[(step - 1) % len(episodes)]
        opt.zero_grad()

        ctx_ids = tok(ep.raw_context, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        fast_states, mean_gate = model.memorize_differentiable(ctx_ids)

        if ep.is_distractor:
            # Suppress salience gate on chitchat / hypotheticals
            loss = args.lambda_distractor * mean_gate
        else:
            # Sample 2 diverse probes per episode (fast & multi-angle)
            chosen = rng.sample(ep.probes, k=min(2, len(ep.probes)))
            lm_losses = []
            for q, a in chosen:
                inp, lab = format_qa_pair(tok, q, a, device)
                out, _ = model.forward_with_fast_memory(inp, fast_states, labels=lab)
                lm_losses.append(out.loss)

            # Locality leverage regularization on unrelated queries
            lq, la = ep.locality_probes[0]
            loc_inp, loc_lab = format_qa_pair(tok, lq, la, device)
            _, loc_levs = model.forward_with_fast_memory(loc_inp, fast_states, labels=loc_lab)
            loc_lev = torch.stack([v.mean() for v in loc_levs.values()]).mean()

            loss = (
                torch.stack(lm_losses).mean()
                + args.lambda_sparsity * mean_gate
                + args.lambda_locality * loc_lev
            )

        loss.backward()
        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
            print(
                f"  step {step:4d}/{args.steps} | domain={ep.domain:11s} | "
                f"loss={loss.item():.4f} | mean_gate={mean_gate.item():.3f}"
            )

    elapsed = time.perf_counter() - t0
    post_eval = evaluate_heldout(model, tok, device)
    print(f"[Post-Train] ({elapsed:.1f}s) {post_eval}")

    save_p = Path(args.save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": args.model,
            "hook_layers": model.hook_layers,
            "mem_dim": args.mem_dim,
            "lift_dim": args.lift_dim,
            "top_k": args.top_k,
            "mem_layers_state": model.mem_layers.state_dict(),
        },
        save_p,
    )
    report = {
        "model": args.model,
        "steps": args.steps,
        "trainable_params": n_trainable,
        "elapsed_s": round(elapsed, 2),
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    Path(args.report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint -> {save_p} and report -> {args.report_path}")


if __name__ == "__main__":
    main()
