"""
M1 Benchmark: Stage 1 (CoarseToFineDreamMoE) on 10,000 ZsRE Edits.

Evaluates:
  - Reliability (edited prompts)
  - Generalization (human paraphrases)
  - Locality (unrelated prompts)
  - Early vs. Late Retention across sequential consolidation batches
  - Peak Routing VRAM (GB), Persistent Memory Footprint (GB), and ms/edit

Usage:
  PYTHONPATH=. python3 benchmarks/bench_m1_zsre.py \
      --model Qwen/Qwen2.5-7B-Instruct \
      --num-edits 10000 \
      --batch-size 64
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_dream_moe.moe import CoarseToFineDreamMoE


def load_zsre_data(num_edits: int, cache_dir: str = "data") -> list[dict]:
    """
    Loads ZsRE editing benchmark samples (src, rephrase, alt, loc, loc_ans).
    Tries HuggingFace datasets first, then EasyEdit's official zsre JSON mirror.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    local_json = Path(cache_dir) / "zsre_mend_eval.json"

    if not local_json.exists():
        # Try HuggingFace datasets
        try:
            from datasets import load_dataset

            for ds_name, split in [
                ("mowentao/zsre", "train"),
                ("yinzhu/zsre", "train"),
            ]:
                try:
                    ds = load_dataset(ds_name, split=split)
                    rows = []
                    for item in ds:
                        src = item.get("src") or item.get("prompt") or item.get("subject")
                        alt = item.get("alt") or item.get("target_new") or item.get("answers", [""])[0]
                        rep = item.get("rephrase") or item.get("rephrase_prompt") or src
                        loc = item.get("loc") or item.get("locality_prompt") or ""
                        loc_ans = item.get("loc_ans") or item.get("locality_ground_truth") or ""
                        if isinstance(alt, list):
                            alt = alt[0] if alt else ""
                        if isinstance(loc_ans, list):
                            loc_ans = loc_ans[0] if loc_ans else ""
                        if src and alt:
                            rows.append(
                                {
                                    "src": str(src),
                                    "rephrase": str(rep),
                                    "alt": str(alt),
                                    "loc": str(loc),
                                    "loc_ans": str(loc_ans),
                                }
                            )
                        if len(rows) >= num_edits:
                            break
                    if rows:
                        print(f"Loaded {len(rows)} ZsRE samples from HF dataset `{ds_name}`.")
                        return rows
                except Exception:
                    continue
        except ImportError:
            pass

        # Fallback: download official EasyEdit / MEND zsre_mend_eval.json
        import urllib.request

        urls = [
            "https://huggingface.co/datasets/zjunlp/KnowEdit/resolve/main/benchmark/ZsRE/zsre_mend_eval.json",
            "https://raw.githubusercontent.com/zjunlp/EasyEdit/main/data/zsre_mend_eval.json",
        ]
        for url in urls:
            try:
                print(f"Downloading ZsRE eval JSON from {url} ...")
                urllib.request.urlretrieve(url, local_json)
                break
            except Exception as e:
                print(f"  Failed ({e}), trying next mirror...")

    if local_json.exists():
        raw = json.loads(local_json.read_text())
        rows = []
        for item in raw:
            src = item.get("src", "")
            rep = item.get("rephrase", src)
            alt = item.get("alt", "")
            loc = item.get("loc", "")
            loc_ans = item.get("loc_ans", "")
            if src and alt:
                rows.append(
                    {
                        "src": str(src),
                        "rephrase": str(rep),
                        "alt": str(alt),
                        "loc": str(loc),
                        "loc_ans": str(loc_ans),
                    }
                )
        if len(rows) < num_edits:
            print(
                f"Warning: ZsRE file has {len(rows)} samples (< requested {num_edits}); "
                f"running on all {len(rows)} available samples."
            )
        return rows[:num_edits]

    raise RuntimeError(
        "Could not load ZsRE dataset. Place `zsre_mend_eval.json` in `data/` or install `datasets`."
    )


def last_non_pad(attn_mask: torch.Tensor) -> torch.Tensor:
    seq_len = attn_mask.size(1)
    pos = torch.arange(1, seq_len + 1, device=attn_mask.device).unsqueeze(0)
    return (attn_mask.long() * pos).argmax(dim=1)


@torch.no_grad()
def extract_final_hidden(
    model, tok, prompts: list[str], batch_size: int, device: torch.device
) -> torch.Tensor:
    """Extracts post-norm final hidden states (exact input to `lm_head`)."""
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        out = model.model(**enc)
        h = out.last_hidden_state.float()
        idx = last_non_pad(enc["attention_mask"])
        outs.append(h[torch.arange(len(chunk), device=device), idx])
    return torch.cat(outs, dim=0)


def persistent_moe_bytes(moe: CoarseToFineDreamMoE) -> int:
    total = 0
    for lst in (moe.W_slow, moe.cov_V, moe.cov_L, moe.F_proj, moe.subcentroids, moe.subcentroid_counts):
        for t in lst:
            total += t.numel() * t.element_size()
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--num-edits", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--consolidate-every", type=int, default=64)
    parser.add_argument("--lift-dim", type=int, default=4096)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--coarse-top-m", type=int, default=8)
    parser.add_argument("--entry-thresh", type=float, default=0.45)
    parser.add_argument("--eval-subset", type=int, default=1000)
    parser.add_argument("--out", default="results/m1_zsre_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    print(f"Loading {args.model} on {device} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = model.config.hidden_size
    lm_head_w = model.lm_head.weight.float()  # (V, d)

    rows = load_zsre_data(args.num_edits)
    N = len(rows)
    print(f"Loaded {N} ZsRE edits. Formatting prompts...")

    src_prompts = [f"Question: {r['src']}\nAnswer:" for r in rows]
    rep_prompts = [f"Question: {r['rephrase']}\nAnswer:" for r in rows]
    loc_prompts = [f"Question: {r['loc']}\nAnswer:" for r in rows if r["loc"]]

    # First answer token ID for each edit (with leading space for standard BPE)
    alt_tok_ids = torch.tensor(
        [tok.encode(" " + r["alt"].strip(), add_special_tokens=False)[0] for r in rows],
        device=device,
        dtype=torch.long,
    )

    moe = CoarseToFineDreamMoE(
        in_dim=d_model,
        lift_dim=args.lift_dim,
        top_k=args.top_k,
        cap=args.cap,
        coarse_top_m=args.coarse_top_m,
        num_subcentroids=4,
        cluster_thresh=0.25,
    ).to(device)

    # 1. Calibrate ZCA whitening on locality / background prompts
    calib_prompts = loc_prompts[: min(512, len(loc_prompts))] or src_prompts[:256]
    print(f"Calibrating ZCA whitening on {len(calib_prompts)} prompts...")
    h_calib = extract_final_hidden(model, tok, calib_prompts, args.batch_size, device)
    moe.calibrate_whitening(h_calib, reg=0.05)

    # 2. Extract source hidden states and compute output-head steering targets
    print(f"Extracting final hidden states for {N} edits...")
    t_ext = time.perf_counter()
    h_src = extract_final_hidden(model, tok, src_prompts, args.batch_size, device)
    print(f"Extracted {N} hidden states in {time.perf_counter() - t_ext:.1f}s.")

    # Target residual shift at lm_head: push hidden state strongly along target unembedding vector
    # scaled to match h_src norm so lm_head(h + delta) cleanly selects alt_tok_ids
    u_target = F.normalize(lm_head_w[alt_tok_ids], dim=-1)
    h_norms = h_src.norm(dim=-1, keepdim=True)
    v_target = (2.5 * h_norms) * u_target - h_src

    # 3. Sequential lifelong consolidation
    print(f"Running sequential lifelong consolidation ({N} edits, chunk={args.consolidate_every})...")
    t0 = time.perf_counter()
    for i in range(0, N, args.consolidate_every):
        k_chunk = h_src[i : i + args.consolidate_every]
        v_chunk = v_target[i : i + args.consolidate_every]
        moe.write_online(k_chunk, v_chunk, session_weight=2.0)
        moe.consolidate(min_eig=1.1)
        if (i + args.consolidate_every) % 1000 < args.consolidate_every:
            print(
                f"  Edits {min(i + args.consolidate_every, N):5d}/{N} | "
                f"experts={moe.num_experts} | "
                f"MoE={persistent_moe_bytes(moe) / 1e9:.2f} GB"
            )
    total_edit_s = time.perf_counter() - t0
    ms_per_edit = (total_edit_s / max(N, 1)) * 1000.0

    # 4. Evaluate Reliability, Generalization, Locality, Early vs Late Retention, Peak Routing VRAM
    eval_n = min(args.eval_subset, N)
    early_idx = torch.arange(0, min(500, N))
    late_idx = torch.arange(max(0, N - 500), N)
    eval_idx = torch.linspace(0, N - 1, eval_n).long()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_mem_gb = torch.cuda.memory_allocated(device) / 1e9
    else:
        base_mem_gb = 0.0

    @torch.no_grad()
    def eval_accuracy(h_queries: torch.Tensor, target_ids: torch.Tensor) -> tuple[float, float]:
        correct, claimed_sum = 0, 0
        for i in range(0, h_queries.size(0), args.batch_size):
            hq = h_queries[i : i + args.batch_size]
            tid = target_ids[i : i + args.batch_size]
            delta, claimed, lev = moe.readout(hq, thresh=args.entry_thresh)
            gate = CoarseToFineDreamMoE.smooth_gate(lev, args.entry_thresh, beta=0.05).unsqueeze(-1)
            logits = (hq + gate * delta) @ lm_head_w.T
            preds = logits.argmax(dim=-1)
            correct += int((preds == tid).sum().item())
            claimed_sum += int(claimed.sum().item())
        return correct / h_queries.size(0), claimed_sum / h_queries.size(0)

    rel_acc, rel_claim = eval_accuracy(h_src[eval_idx], alt_tok_ids[eval_idx])
    early_acc, _ = eval_accuracy(h_src[early_idx], alt_tok_ids[early_idx])
    late_acc, _ = eval_accuracy(h_src[late_idx], alt_tok_ids[late_idx])

    h_rep = extract_final_hidden(
        model, tok, [rep_prompts[int(i)] for i in eval_idx], args.batch_size, device
    )
    gen_acc, gen_claim = eval_accuracy(h_rep, alt_tok_ids[eval_idx])

    loc_eval = loc_prompts[512 : 512 + eval_n] if len(loc_prompts) > 512 else loc_prompts[:eval_n]
    h_loc = extract_final_hidden(model, tok, loc_eval, args.batch_size, device)
    loc_unclaimed = 0
    for i in range(0, h_loc.size(0), args.batch_size):
        _, claimed, _ = moe.readout(h_loc[i : i + args.batch_size], thresh=args.entry_thresh)
        loc_unclaimed += int((~claimed).sum().item())
    locality = loc_unclaimed / max(h_loc.size(0), 1)

    if device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
        peak_routing_overhead_gb = max(0.0, peak_mem_gb - base_mem_gb)
    else:
        peak_mem_gb = 0.0
        peak_routing_overhead_gb = 0.0

    report = {
        "benchmark": "M1_ZsRE",
        "model": args.model,
        "num_edits": N,
        "num_experts": moe.num_experts,
        "reliability_acc": round(rel_acc, 4),
        "reliability_claim_rate": round(rel_claim, 4),
        "generalization_acc": round(gen_acc, 4),
        "generalization_claim_rate": round(gen_claim, 4),
        "locality_preservation": round(locality, 4),
        "early_500_acc": round(early_acc, 4),
        "late_500_acc": round(late_acc, 4),
        "ms_per_edit": round(ms_per_edit, 2),
        "persistent_moe_gb": round(persistent_moe_bytes(moe) / 1e9, 3),
        "peak_routing_vram_overhead_gb": round(peak_routing_overhead_gb, 3),
        "peak_total_vram_gb": round(peak_mem_gb, 3),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== M1 ZsRE Benchmark Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
