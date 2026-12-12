"""
Phase 1 Standard Public Benchmark Suite for `FastWeightLM` Checkpoints
(`transformer`, `deltanet`, `spectral_dream`).

Evaluates any saved Phase-1 checkpoint on:
  1. Standard Perplexity (WikiText-2 / FineWeb-Edu validation).
  2. Pure-Article Cross-Session PPL (Cold Start vs Immediate vs After 4,000
     unrelated tokens vs New Session W_fast=0).
  3. BABILong-Style Long-Context Retrieval (1K, 4K, 8K, 16K real English tokens).
  4. Zero-Shot Reasoning via EleutherAI `lm-evaluation-harness`
     (lambada_openai, piqa, hellaswag, winogrande, arc_easy, boolq) when installed.

Usage:
    python phase1/eval_phase1_suite.py --checkpoint checkpoints/phase1/spectral_dream_150m_step5000.pt --run-lm-eval
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectral_dream_moe.spectral_attention import FastWeightLM


def load_phase1_checkpoint(ckpt_path: str, device: torch.device) -> tuple[FastWeightLM, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    extra = {}
    if cfg["attn_type"] in ("spectral_dream", "spectral_hybrid"):
        extra = {
            "chunk_size": cfg.get("chunk_size", 64),
            "lam": 0.05,
            "min_eig": 0.45,
            "mp_sigma": 0.30,
            "read_thresh": 0.12,
            "contra_thresh": 0.80,
            "center_keys": False,
        }
        if cfg["attn_type"] == "spectral_hybrid":
            extra["hybrid_ratio"] = cfg.get("hybrid_ratio", 4)
            extra["window_size"] = cfg.get("window_size") or 512
    elif cfg["attn_type"] in ("deltanet", "deltanet_hybrid"):
        extra = {"chunk_size": cfg.get("chunk_size", 64)}
        if cfg["attn_type"] == "deltanet_hybrid":
            extra["hybrid_ratio"] = cfg.get("hybrid_ratio", 4)
            extra["window_size"] = cfg.get("window_size") or 512
    elif cfg["attn_type"] == "transformer" and cfg.get("window_size"):
        extra = {"window_size": cfg["window_size"]}

    model = FastWeightLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        attn_type=cfg["attn_type"],
        **extra,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


@torch.no_grad()
def feed_chunked(model: FastWeightLM, ids: torch.Tensor, states, step_len: int = 256):
    T = ids.shape[1]
    for s in range(0, T, step_len):
        _, states, _ = model(ids[:, s : s + step_len], states=states)
    return states


@torch.no_grad()
def eval_stream_ppl(
    model: FastWeightLM,
    token_stream: torch.Tensor,
    device: torch.device,
    seq_len: int = 512,
    max_chunks: int = 32,
) -> float:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    losses = []
    n_chunks = min(max_chunks, (len(token_stream) - 1) // seq_len)
    for i in range(n_chunks):
        s = i * seq_len
        x = token_stream[s : s + seq_len].unsqueeze(0).to(device)
        y = token_stream[s + 1 : s + seq_len + 1].unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    return round(math.exp(min(sum(losses) / max(len(losses), 1), 20.0)), 3)


@torch.no_grad()
def eval_cross_session_article_ppl(
    model: FastWeightLM,
    docs: list[list[int]],
    distractor_stream: torch.Tensor,
    device: torch.device,
    part_len: int = 256,
    distract_len: int = 2000,
    max_docs: int = 20,
) -> dict[str, float]:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eval_docs = [d for d in docs if len(d) >= 2 * part_len][:max_docs]
    rng = random.Random(2026)

    has_spectral = model.attn_type in ("spectral_dream", "spectral_hybrid")

    def run_mode(mode: str) -> float:
        losses = []
        for idx, d in enumerate(eval_docs):
            p1 = torch.tensor([d[:part_len]], dtype=torch.long, device=device)
            p2_in = torch.tensor([d[part_len - 1 : 2 * part_len - 1]], dtype=torch.long, device=device)
            p2_tg = torch.tensor([d[part_len : 2 * part_len]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if mode == "cold":
                    _, _, loss = model(p2_in, targets=p2_tg)
                elif mode == "immediate":
                    _, st, _ = model(p1)
                    _, _, loss = model(p2_in, states=st, targets=p2_tg)
                elif mode == "after_distractors":
                    _, st, _ = model(p1)
                    if has_spectral:
                        st = model.consolidate_states(st, reset_fast=False)
                    start = rng.randint(0, max(len(distractor_stream) - distract_len - 1, 0))
                    dist = distractor_stream[start : start + distract_len].unsqueeze(0).to(device)
                    st = feed_chunked(model, dist, st, step_len=256)
                    _, _, loss = model(p2_in, states=st, targets=p2_tg)
                elif mode == "new_session":
                    _, st, _ = model(p1)
                    if has_spectral:
                        st = model.consolidate_states(st, reset_fast=True)
                    else:
                        for s in st:
                            s.reset_fast()
                    _, _, loss = model(p2_in, states=st, targets=p2_tg)
                elif mode == "new_session_frozen_wslow":
                    # Ablation 1: Part 1 run, consolidate() DISABLED, W_fast wiped -> must match cold_start
                    _, st, _ = model(p1)
                    for s in st:
                        s.reset_fast()
                    _, _, loss = model(p2_in, states=st, targets=p2_tg)
                elif mode == "new_session_wrong_article":
                    # Ablation 2: Consolidate an UNRELATED article into W_slow, wipe W_fast, eval on Article idx
                    other_d = eval_docs[(idx + 1) % len(eval_docs)]
                    other_p1 = torch.tensor([other_d[:part_len]], dtype=torch.long, device=device)
                    _, st, _ = model(other_p1)
                    if has_spectral:
                        st = model.consolidate_states(st, reset_fast=True)
                    else:
                        for s in st:
                            s.reset_fast()
                    _, _, loss = model(p2_in, states=st, targets=p2_tg)
                else:
                    raise ValueError(mode)
            losses.append(float(loss.item()))
        return round(math.exp(min(sum(losses) / max(len(losses), 1), 20.0)), 3)

    return {
        "cold_start_ppl": run_mode("cold"),
        "immediate_ppl": run_mode("immediate"),
        f"after_{distract_len}_toks_ppl": run_mode("after_distractors"),
        "new_session_W_fast_zero_ppl": run_mode("new_session"),
        "new_session_W_slow_frozen_ppl": run_mode("new_session_frozen_wslow"),
        "new_session_wrong_article_W_slow_ppl": run_mode("new_session_wrong_article"),
    }


@torch.no_grad()
def eval_babilong_long_context(
    model: FastWeightLM,
    tokenizer,
    haystack_stream: torch.Tensor,
    device: torch.device,
    horizons: list[int] | None = None,
    n_trials: int = 16,
) -> dict[str, dict[str, float]]:
    """
    BABILong-style long-context needle-in-a-haystack benchmark at 1K, 4K, 8K, 16K
    real English tokens. Measures exact next-token accuracy and target log-prob
    when a fact is placed at the start of a long distractor haystack.
    """
    horizons = horizons or [1024, 4096, 8192, 16384]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = random.Random(2026)

    names = ["John", "Mary", "Daniel", "Sandra", "Peter", "Sarah", "David", "Emma"]
    places = ["kitchen", "garden", "office", "hallway", "bedroom", "bathroom", "library", "garage"]
    place_ids = [tokenizer.encode(" " + p, add_special_tokens=False)[0] for p in places]

    results: dict[str, dict[str, float]] = {}
    for H in horizons:
        if len(haystack_stream) <= H + 10:
            continue
        ok = 0
        lp_sum = 0.0
        for _ in range(n_trials):
            nm = rng.choice(names)
            pl_idx = rng.randrange(len(places))
            pl = places[pl_idx]
            tgt_id = place_ids[pl_idx]

            # Needle (repeated 2x at start of session so Marchenko-Pastur can consolidate it)
            needle = tokenizer.encode(
                f"{nm} moved to the {pl}. {nm} is currently in the {pl}.\n",
                add_special_tokens=False,
            )
            query = tokenizer.encode(f"Question: Where is {nm}? Answer: {nm} is in the", add_special_tokens=False)

            start = rng.randint(0, len(haystack_stream) - H - 1)
            haystack = haystack_stream[start : start + H].unsqueeze(0).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, st, _ = model(torch.tensor([needle], dtype=torch.long, device=device))
                if model.attn_type in ("spectral_dream", "spectral_hybrid"):
                    st = model.consolidate_states(st, reset_fast=False)
                st = feed_chunked(model, haystack, st, step_len=256)
                logits, _, _ = model(torch.tensor([query], dtype=torch.long, device=device), states=st)

            # Restrict candidate comparison to the 8 candidate room tokens (clean multiple-choice)
            last_lp = F.log_softmax(logits[0, -1].float(), dim=-1)
            cand_lps = torch.tensor([last_lp[pid].item() for pid in place_ids])
            if int(cand_lps.argmax().item()) == pl_idx:
                ok += 1
            lp_sum += float(last_lp[tgt_id].item())

        results[str(H)] = {
            "mc8_acc": round(ok / n_trials, 4),
            "target_logprob": round(lp_sum / n_trials, 3),
        }
    return results


def run_lm_eval_harness(
    model: FastWeightLM, tokenizer, device: torch.device, tasks: list[str], limit: int | None = None
) -> dict:
    """Run EleutherAI lm-evaluation-harness zero-shot benchmarks if `lm_eval` is installed."""
    try:
        import lm_eval
        from lm_eval.api.model import LM
    except ImportError:
        return {"status": "skipped", "reason": "lm_eval not installed (pip install lm-eval)"}

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    class FastWeightLMEvalWrapper(LM):
        def __init__(self):
            super().__init__()
            self._rank = 0
            self._world_size = 1

        @property
        def eot_token_id(self):
            return tokenizer.eos_token_id

        @property
        def max_length(self):
            return 1024

        @property
        def max_gen_toks(self):
            return 64

        @property
        def batch_size(self):
            return 1

        @property
        def device(self):
            return device

        def tok_encode(self, string: str, **kwargs):
            return tokenizer.encode(string, add_special_tokens=False)

        def tok_decode(self, tokens, **kwargs):
            return tokenizer.decode(tokens)

        @torch.no_grad()
        def loglikelihood(self, requests):
            results = []
            for req in requests:
                ctx, cont = req.args
                ctx_ids = self.tok_encode(ctx) if ctx else [self.eot_token_id]
                cont_ids = self.tok_encode(cont)
                full = (ctx_ids + cont_ids)[-self.max_length :]
                c_len = min(len(cont_ids), len(full) - 1)
                inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    logits, _, _ = model(inp)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                cont_lp = log_probs[0, -c_len:, :]
                cont_tgt = tgt[0, -c_len:]
                ll = float(cont_lp.gather(-1, cont_tgt.unsqueeze(-1)).sum().item())
                is_greedy = bool((cont_lp.argmax(dim=-1) == cont_tgt).all().item())
                results.append((ll, is_greedy))
            return results

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            raise NotImplementedError

    wrapper = FastWeightLMEvalWrapper()
    eval_out = lm_eval.simple_evaluate(model=wrapper, tasks=tasks, limit=limit)
    return eval_out.get("results", {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--run-lm-eval", action="store_true")
    parser.add_argument(
        "--tasks",
        type=str,
        default="lambada_openai,piqa,hellaswag,winogrande,arc_easy,boolq",
    )
    parser.add_argument("--lm-eval-limit", type=int, default=None)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_phase1_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    print(
        f"[Eval] Loaded {cfg['attn_type']} ({model.num_parameters():,} params, "
        f"step={ckpt['step']}, tokens={ckpt['tokens_seen']:,}) on {device}",
        flush=True,
    )

    report = {
        "checkpoint": args.checkpoint,
        "attn_type": cfg["attn_type"],
        "params": model.num_parameters(),
        "step": ckpt["step"],
        "tokens_seen": ckpt["tokens_seen"],
    }

    if args.synthetic_smoke:
        g = torch.Generator().manual_seed(0)
        stream = torch.randint(0, cfg["vocab_size"], (4096,), generator=g)
        docs = [stream[i * 128 : (i + 1) * 128].tolist() for i in range(8)]
        report["val_ppl"] = eval_stream_ppl(model, stream, device, seq_len=64, max_chunks=8)
        report["cross_session_article_ppl"] = eval_cross_session_article_ppl(
            model, docs, stream, device, part_len=64, distract_len=256, max_docs=4
        )
    else:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        eos = tokenizer.eos_token_id

        # 1. WikiText-2 Standard Val PPL
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        wt_ids = []
        for row in wt:
            if len(row["text"]) > 40:
                wt_ids.extend(tokenizer.encode(row["text"], add_special_tokens=False) + [eos])
        wt_stream = torch.tensor(wt_ids, dtype=torch.long)
        report["wikitext2_val_ppl"] = eval_stream_ppl(model, wt_stream, device, seq_len=512, max_chunks=64)

        # 2. FineWeb-Edu Pure-Article Cross-Session PPL
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_docs, fw_dist = [], []
        for idx, row in enumerate(fw):
            if idx < 50000:
                continue  # disjoint tail slice for eval
            toks = tokenizer.encode(row["text"][:4000], add_special_tokens=False)
            if len(toks) >= 512 and len(fw_docs) < 24:
                fw_docs.append(toks[:512])
            elif len(fw_dist) < 20000:
                fw_dist.extend(toks + [eos])
            if len(fw_docs) >= 24 and len(fw_dist) >= 20000:
                break
        report["cross_session_article_ppl"] = eval_cross_session_article_ppl(
            model, fw_docs, torch.tensor(fw_dist, dtype=torch.long), device, part_len=256, distract_len=2000
        )

        # 3. BABILong-style long-context retrieval (1K -> 16K real FineWeb-Edu tokens)
        report["babilong_long_context"] = eval_babilong_long_context(
            model,
            tokenizer,
            torch.tensor(fw_dist, dtype=torch.long),
            device,
            horizons=[1024, 4096, 8192, 16384],
            n_trials=16,
        )

        # 4. Optional EleutherAI lm-evaluation-harness
        if args.run_lm_eval:
            task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
            report["lm_eval"] = run_lm_eval_harness(
                model, tokenizer, device, tasks=task_list, limit=args.lm_eval_limit
            )

    print(json.dumps(report, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Eval] Saved report -> {args.out}")


if __name__ == "__main__":
    main()
