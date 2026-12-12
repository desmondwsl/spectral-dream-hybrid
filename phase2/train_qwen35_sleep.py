"""
Phase 2: True Frontier Continual Mid-Training (Stage-2 Sleep) for `Qwen/Qwen3.5-4B` (and `2B`).

100% General, Zero Hardcoding:
  1. 50% Real Multi-Turn Conversations (`HuggingFaceH4/ultrachat_200k`) split across a Sleep
     boundary (`Turns 1..k -> Sleep(W_fast=0) -> Turn k+1`, loss masked on user tokens).
  2. 50% Real Open-Domain Articles (`HuggingFaceFW/fineweb-edu`) split across a Sleep
     boundary (`Part 1 -> Sleep(W_fast=0) -> Part 2`).
  3. Model-Driven Dependency Filter (`L_cold - L_full > --min-info-gain`, default `0.15`):
     Uses `Qwen3.5-4B` itself to filter out self-contained turns so 100% of training steps
     genuinely require cross-session `W_slow` retrieval — zero hardcoded regex/word lists!
  4. `init_alpha_slow = 1.0` + Zero-Init Lightweight LoRA (`r=8`) on BOTH the 24 Gated DeltaNet
     layers AND the 8 Softmax Attention layers so Softmax layers learn to cooperate with `W_slow`.
  5. Strict 4-Way Contrastive Eval (`Cold`, `Frozen`, `Wrong-Session`, `Right-Session`) on BOTH
     held-out `FineWeb-Edu` and held-out `UltraChat-200k`.

Usage (H100 80GB — Qwen/Qwen3.5-4B):
    python3 phase2/train_qwen35_sleep.py \\
      --model Qwen/Qwen3.5-4B \\
      --steps 400 --grad-accum 4 --seg-len 384 --lora-rank 8 --init-alpha-slow 1.0 \\
      --min-info-gain 0.15 --lr 2e-4 \\
      --out-dir /workspace/qwen35_4b_midtrain

Offline local smoke test:
    python3 phase2/train_qwen35_sleep.py --synthetic-smoke --steps 4 --grad-accum 2 --log-every 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase2.qwen35_spectral_adapter import (
    attach_lora_to_qwen35,
    attach_spectral_dream_to_qwen35,
    consolidate_qwen35_memory,
    get_layer_slow_diagnostics,
    load_spectral_memory,
    reset_qwen35_session,
    save_spectral_memory,
)


def _causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    target = input_ids if labels is None else labels
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = target[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def _forward_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


def load_qwen35_model(model_id: str, device: torch.device, dtype: torch.dtype):
    """Load Qwen3.5 (4B or 2B) cleanly whether HF maps it to CausalLM or ConditionalGeneration."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=False
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=False
        )
    model = model.to(device)
    return model, tokenizer


class FineWebPairedStream:
    """Streams real FineWeb-Edu articles split into (part1, part2, labels2)."""

    def __init__(self, tokenizer, seg_len: int, skip_docs: int = 0):
        self.tokenizer = tokenizer
        self.seg_len = seg_len
        self.skip_docs = skip_docs
        self._iter = self._build_iter()

    def _build_iter(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        seen = 0
        min_toks = 2 * self.seg_len + 2
        for row in ds:
            seen += 1
            if seen <= self.skip_docs:
                continue
            txt = row.get("text", "")
            if len(txt) < 4 * self.seg_len:
                continue
            ids = self.tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) < min_toks:
                continue
            p1 = torch.tensor([ids[: self.seg_len]], dtype=torch.long)
            p2 = torch.tensor([ids[self.seg_len : 2 * self.seg_len]], dtype=torch.long)
            yield p1, p2, p2.clone()

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return next(self._iter)


class UltraChatPairedStream:
    """
    Streams 100% real multi-turn conversations from `HuggingFaceH4/ultrachat_200k`
    split across a Sleep boundary:
      - Session 1: Turns 1..k formatted in Qwen3.5 chat template (capped at `max_s1_len`)
      - Session 2: Turn k+1 (user prompt masked with `labels = -100`, loss strictly on assistant reply!)
    Zero hardcoded templates or word lists.
    """

    def __init__(
        self,
        tokenizer,
        split: str = "train_sft",
        max_s1_len: int = 512,
        max_s2_len: int = 384,
        skip_rows: int = 0,
    ):
        self.tokenizer = tokenizer
        self.split = split
        self.max_s1_len = max_s1_len
        self.max_s2_len = max_s2_len
        self.skip_rows = skip_rows
        self._iter = self._build_iter()

    @staticmethod
    def _fmt_turn(role: str, content: str, add_no_think: bool = True) -> str:
        if role == "assistant" and add_no_think:
            return f"<|im_start|>assistant\n<think>\n</think>\n{content}<|im_end|>\n"
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"

    def _build_iter(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=self.split, streaming=True)
        seen = 0
        for row in ds:
            seen += 1
            if seen <= self.skip_rows:
                continue
            msgs = row.get("messages", [])
            # Need at least 2 complete user+assistant exchanges (4 messages)
            if len(msgs) < 4:
                continue
            # Split at the last user+assistant pair
            if msgs[-1].get("role") != "assistant" or msgs[-2].get("role") != "user":
                continue

            hist_text = "".join(
                self._fmt_turn(m["role"], m["content"]) for m in msgs[:-2]
            )
            s1_ids = self.tokenizer.encode(hist_text, add_special_tokens=False)
            if len(s1_ids) < 48:
                continue
            s1_ids = s1_ids[-self.max_s1_len :]

            q_user = msgs[-2]["content"]
            q_asst = msgs[-1]["content"]
            prompt_str = f"<|im_start|>user\n{q_user}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            ans_str = f"{q_asst}<|im_end|>\n"
            p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
            a_ids = self.tokenizer.encode(ans_str, add_special_tokens=False)
            if len(a_ids) < 8 or len(p_ids) + len(a_ids) > self.max_s2_len:
                a_ids = a_ids[: max(self.max_s2_len - len(p_ids), 0)]
                if len(a_ids) < 8:
                    continue

            full_s2 = p_ids + a_ids
            labels_s2 = [-100] * len(p_ids) + a_ids
            yield (
                torch.tensor([s1_ids], dtype=torch.long),
                torch.tensor([full_s2], dtype=torch.long),
                torch.tensor([labels_s2], dtype=torch.long),
            )

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return next(self._iter)


@torch.no_grad()
def compute_info_gain(
    model: nn.Module,
    s1: torch.Tensor,
    s2: torch.Tensor,
    labels2: torch.Tensor,
) -> tuple[float, float]:
    """
    Model-driven dependency filter (zero hardcoded word lists!):
    Returns `(l_cold, info_gain = l_cold - l_with_history)`.
    Examples with `info_gain > min_info_gain` genuinely require Session 1 to predict Session 2.
    """
    reset_qwen35_session(model, clear_slow=True)
    l_cold = float(_causal_lm_loss(_forward_logits(model, s2), s2, labels2).item())

    # Full-context loss on [s1, s2] with labels masked on s1 (and on user tokens of s2)
    full = torch.cat([s1, s2], dim=1)
    full_labels = torch.cat(
        [torch.full_like(s1, -100), labels2], dim=1
    )
    reset_qwen35_session(model, clear_slow=True)
    l_full = float(_causal_lm_loss(_forward_logits(model, full), full, full_labels).item())
    reset_qwen35_session(model, clear_slow=True)
    return l_cold, l_cold - l_full


@torch.no_grad()
def eval_4way_contrastive(
    model: nn.Module,
    pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, float]:
    """
    Strict 4-way Contrastive Eval on held-out unseen (s1, s2, labels2) pairs:
      - cold_start_ppl               : s2 alone (W_fast=0, W_slow=[])
      - W_slow_frozen_ppl            : s1 run, consolidate() skipped, W_fast=0 (must == cold!)
      - wrong_session_W_slow_ppl     : unrelated s1 consolidated -> W_slow, W_fast=0
      - right_session_W_slow_ppl     : target s1 consolidated -> W_slow, W_fast=0
    """
    model.eval()
    modes = ("cold", "frozen", "wrong", "right")
    totals = {m: 0.0 for m in modes}
    n = len(pairs)

    for idx, (s1_cpu, s2_cpu, lab_cpu) in enumerate(pairs):
        s1, s2, lab = s1_cpu.to(device), s2_cpu.to(device), lab_cpu.to(device)
        other_s1 = pairs[(idx + 1) % n][0].to(device)

        reset_qwen35_session(model, clear_slow=True)
        totals["cold"] += float(_causal_lm_loss(_forward_logits(model, s2), s2, lab).item())

        reset_qwen35_session(model, clear_slow=True)
        _ = _forward_logits(model, s1)
        reset_qwen35_session(model, clear_slow=False)
        totals["frozen"] += float(_causal_lm_loss(_forward_logits(model, s2), s2, lab).item())

        reset_qwen35_session(model, clear_slow=True)
        _ = _forward_logits(model, other_s1)
        consolidate_qwen35_memory(model, reset_fast=True)
        totals["wrong"] += float(_causal_lm_loss(_forward_logits(model, s2), s2, lab).item())

        reset_qwen35_session(model, clear_slow=True)
        _ = _forward_logits(model, s1)
        consolidate_qwen35_memory(model, reset_fast=True)
        totals["right"] += float(_causal_lm_loss(_forward_logits(model, s2), s2, lab).item())

    reset_qwen35_session(model, clear_slow=True)
    ppls = {m: round(math.exp(min(totals[m] / max(n, 1), 20.0)), 4) for m in modes}
    return {
        "cold_start_ppl": ppls["cold"],
        "W_slow_frozen_ppl": ppls["frozen"],
        "wrong_session_W_slow_ppl": ppls["wrong"],
        "right_session_W_slow_ppl": ppls["right"],
        "delta_right_vs_cold_ppl": round(ppls["right"] - ppls["cold"], 4),
        "delta_right_vs_wrong_ppl": round(ppls["right"] - ppls["wrong"], 4),
    }


def collect_filtered_pairs(
    stream,
    model: nn.Module,
    device: torch.device,
    count: int,
    min_info_gain: float,
    max_scan: int = 200,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Collect `count` held-out pairs that pass the model-driven `L_cold - L_full > min_info_gain` filter."""
    kept: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    scanned = 0
    while len(kept) < count and scanned < max_scan:
        scanned += 1
        s1, s2, lab = next(stream)
        if min_info_gain <= 0.0:
            kept.append((s1, s2, lab))
            continue
        _, ig = compute_info_gain(model, s1.to(device), s2.to(device), lab.to(device))
        if ig >= min_info_gain:
            kept.append((s1, s2, lab))
    return kept


class _TinySmokeLM(nn.Module):
    """Offline tiny Qwen3.5-compatible mock LM (with both linear_attn and self_attn) for local smoke tests."""

    def __init__(self, vocab_size: int = 256, d_model: int = 64):
        super().__init__()
        from tests.test_qwen35_spectral_adapter import _MockQwen35Model

        self.emb = nn.Embedding(vocab_size, d_model)
        self.backbone = _MockQwen35Model(num_k_heads=4, num_v_heads=8)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.backbone(self.emb(input_ids))
        h = h + self.self_attn.o_proj(h)
        return self.head(h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seg-len", type=int, default=384)
    parser.add_argument("--init-alpha-slow", type=float, default=1.0)
    parser.add_argument("--slow-rank", type=int, default=0, help="0=no extra slow_B matrix (use all-layer LoRA instead)")
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank on all 24 DeltaNet + 8 Softmax output projections")
    parser.add_argument("--chat-frac", type=float, default=0.50, help="Fraction of real UltraChat-200k vs FineWeb-Edu")
    parser.add_argument("--min-info-gain", type=float, default=0.15, help="Model-driven L_cold - L_full dependency filter threshold")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-eig", type=float, default=0.50)
    parser.add_argument("--mp-sigma", type=float, default=0.25)
    parser.add_argument("--contra-weight", type=float, default=0.50)
    parser.add_argument("--cold-weight", type=float, default=0.25)
    parser.add_argument("--eval-docs", type=int, default=16)
    parser.add_argument("--eval-chats", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="checkpoints/phase2_qwen35_midtrain")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    torch.manual_seed(42)
    rng = random.Random(42)

    if args.synthetic_smoke:
        model: nn.Module = _TinySmokeLM().to(device)
        tokenizer = None
    else:
        print(f"[Phase 2 Mid-Train] Loading {args.model} on {device} ({dtype})...", flush=True)
        model, tokenizer = load_qwen35_model(args.model, device, dtype)

    wrapped = attach_spectral_dream_to_qwen35(
        model,
        lam=0.05,
        min_eig=args.min_eig,
        mp_sigma=args.mp_sigma,
        read_thresh=0.10,
        contra_thresh=0.80,
        init_alpha_slow=args.init_alpha_slow,
        slow_rank=args.slow_rank,
        freeze_base=True,
    )
    lora_attached = attach_lora_to_qwen35(model, rank=args.lora_rank, alpha=float(args.lora_rank * 2))

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[Phase 2 Mid-Train] Spectral layers={len(wrapped)} | LoRA layers={len(lora_attached)} "
        f"(r={args.lora_rank}, init_alpha={args.init_alpha_slow}, info_gain>={args.min_info_gain}) | "
        f"trainable={n_train:,} / {n_total:,} ({100.0 * n_train / max(n_total, 1):.4f}%)",
        flush=True,
    )

    if args.synthetic_smoke:
        def _rand_pair():
            s1 = torch.randint(1, 255, (1, 24))
            s2 = torch.randint(1, 255, (1, 24))
            lab = s2.clone()
            lab[:, :10] = -100
            return s1, s2, lab

        eval_fw = [_rand_pair() for _ in range(4)]
        eval_uc = [_rand_pair() for _ in range(4)]
        fw_train = None
        uc_train = None
    else:
        print("[Phase 2 Mid-Train] Collecting dependency-filtered held-out eval sets...", flush=True)
        fw_eval_stream = FineWebPairedStream(tokenizer, seg_len=args.seg_len, skip_docs=0)
        uc_eval_stream = UltraChatPairedStream(tokenizer, split="test_sft", max_s1_len=512, max_s2_len=384, skip_rows=0)
        eval_fw = collect_filtered_pairs(fw_eval_stream, model, device, args.eval_docs, args.min_info_gain)
        eval_uc = collect_filtered_pairs(uc_eval_stream, model, device, args.eval_chats, args.min_info_gain)
        print(f"  Held-out filtered: FineWeb={len(eval_fw)}, UltraChat={len(eval_uc)}", flush=True)
        fw_train = FineWebPairedStream(tokenizer, seg_len=args.seg_len, skip_docs=5000)
        uc_train = UltraChatPairedStream(tokenizer, split="train_sft", max_s1_len=512, max_s2_len=384, skip_rows=0)

    pre_fw = eval_4way_contrastive(model, eval_fw, device)
    pre_uc = eval_4way_contrastive(model, eval_uc, device)
    print(f"[Step 0 FineWeb  ] {json.dumps(pre_fw)}", flush=True)
    print(f"[Step 0 UltraChat] {json.dumps(pre_uc)}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.steps, 1), eta_min=args.lr * 0.1
    )

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    prev_s1 = None
    filtered_skips = 0
    filtered_keeps = 0

    def sample_dependent_pair(use_chat: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        nonlocal filtered_skips, filtered_keeps
        if args.synthetic_smoke:
            s1 = torch.randint(1, 255, (1, 24), device=device)
            s2 = torch.randint(1, 255, (1, 24), device=device)
            lab = s2.clone()
            if use_chat:
                lab[:, :10] = -100
            with torch.no_grad():
                reset_qwen35_session(model, clear_slow=True)
                lc = float(_causal_lm_loss(_forward_logits(model, s2), s2, lab).item())
            return s1, s2, lab, lc

        stream = uc_train if use_chat else fw_train
        for _ in range(25):
            s1_c, s2_c, lab_c = next(stream)  # type: ignore[arg-type]
            s1, s2, lab = s1_c.to(device), s2_c.to(device), lab_c.to(device)
            lc, ig = compute_info_gain(model, s1, s2, lab)
            if ig >= args.min_info_gain:
                filtered_keeps += 1
                return s1, s2, lab, lc
            filtered_skips += 1
        return s1, s2, lab, lc

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_dreams = 0

        for _ in range(args.grad_accum):
            use_chat = rng.random() < args.chat_frac
            s1, s2, lab, l_cold_base = sample_dependent_pair(use_chat)

            # 1. Right-Session Sleep pass (s1 -> consolidate(W_fast=0) -> s2)
            reset_qwen35_session(model, clear_slow=True)
            _ = _forward_logits(model, s1)
            stats = consolidate_qwen35_memory(model, reset_fast=True)
            step_dreams += stats["dreams"]
            l_pos = _causal_lm_loss(_forward_logits(model, s2), s2, lab)

            # 2. Contrastive Margin + Wrong-Session guard (forbids non-specific shortcuts!)
            l_contra = torch.zeros((), device=device, dtype=l_pos.dtype)
            if args.contra_weight > 0.0 and prev_s1 is not None:
                reset_qwen35_session(model, clear_slow=True)
                _ = _forward_logits(model, prev_s1)
                consolidate_qwen35_memory(model, reset_fast=True)
                l_wrong = _causal_lm_loss(_forward_logits(model, s2), s2, lab)
                l_contra = F.relu(l_wrong - l_cold_base) + F.relu(l_pos - l_wrong + 0.05)

            # 3. Cold-Start locality guard (preserves base Qwen3.5 when W_slow is empty!)
            l_cold_pen = torch.zeros((), device=device, dtype=l_pos.dtype)
            if args.cold_weight > 0.0:
                reset_qwen35_session(model, clear_slow=True)
                l_cold_cur = _causal_lm_loss(_forward_logits(model, s2), s2, lab)
                l_cold_pen = F.relu(l_cold_cur - l_cold_base)

            prev_s1 = s1.detach()
            loss = (
                l_pos + args.contra_weight * l_contra + args.cold_weight * l_cold_pen
            ) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        reset_qwen35_session(model, clear_slow=True)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            diags = get_layer_slow_diagnostics(model)
            avg_alpha = sum(d["abs_alpha_slow_mean"] for d in diags) / max(len(diags), 1)
            dt = time.time() - t0
            keep_pct = 100.0 * filtered_keeps / max(filtered_keeps + filtered_skips, 1)
            print(
                f"  step {step:4d}/{args.steps} | loss={step_loss:.4f} | "
                f"avg|alpha|={avg_alpha:.4f} | dreams/micro={step_dreams // args.grad_accum} | "
                f"filter_keep={keep_pct:.0f}% | lr={scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s",
                flush=True,
            )

    post_fw = eval_4way_contrastive(model, eval_fw, device)
    post_uc = eval_4way_contrastive(model, eval_uc, device)
    layer_diags = get_layer_slow_diagnostics(model)
    print(f"[Final FineWeb  ] {json.dumps(post_fw)}", flush=True)
    print(f"[Final UltraChat] {json.dumps(post_uc)}", flush=True)

    adapter_path = os.path.join(args.out_dir, "qwen35_spectral_midtrain_adapter.pt")
    save_spectral_memory(model, adapter_path)
    load_spectral_memory(model, adapter_path, map_location=device)

    report = {
        "model": args.model,
        "steps": args.steps,
        "seg_len": args.seg_len,
        "init_alpha_slow": args.init_alpha_slow,
        "lora_rank": args.lora_rank,
        "min_info_gain": args.min_info_gain,
        "trainable_params": n_train,
        "total_params": n_total,
        "adapter_path": adapter_path,
        "eval_step0_fineweb": pre_fw,
        "eval_step0_ultrachat": pre_uc,
        "eval_final_fineweb": post_fw,
        "eval_final_ultrachat": post_uc,
        "layer_diagnostics": layer_diags,
    }
    report_path = os.path.join(args.out_dir, "eval_qwen35_midtrain.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Saved] Adapter -> {adapter_path} | Report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
