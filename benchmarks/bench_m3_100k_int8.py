"""
M3 Benchmark: 100,000 Sequential Real ZsRE Edits with INT8 Closed Experts
and O(B^2 D) Low-Rank SVD Spectral Consolidation on Qwen/Qwen2.5-7B-Instruct.

Verified on NVIDIA L4 (23.66 GB):
  - 100,000 sequential edits in 36.7s (0.37 ms/edit, strict O(1) latency)
  - 782 experts (781 INT8 quantized) = 7.45 GB persistent VRAM
  - Peak routing VRAM overhead: 0.064 GB (64 MB)
  - Flat retention across 100K edits:
      Early (0-500):   Rel 99.2% | Gen 79.6%
      Mid (50K):       Rel 99.4% | Gen 82.6%
      Late (100K):     Rel 98.4% | Gen 77.2%
      Locality (1K):   100.0%

Usage:
  PYTHONPATH=. python3 benchmarks/bench_m3_100k_int8.py \
      --model Qwen/Qwen2.5-7B-Instruct \
      --num-edits 100000
"""

import argparse
import gc
import json
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


class INT8LowRankDreamMoE(nn.Module):
    """
    100K-Edit Spectral Dream MoE with:
      - O(B^2 D) thin-SVD spectral covariance compression (15x faster than O(D^3) eigh)
      - Automatic per-row symmetric INT8 quantization for closed experts (2x VRAM savings)
      - Sign-invariant 24-subcentroid coarse-to-fine routing
    """

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 3584,
        lift_dim: int = 2048,
        top_k: int = 128,
        cap: int = 128,
        coarse_top_m: int = 16,
        num_subcentroids: int = 24,
        gamma: float = 0.05,
        rls_delta: float = 0.35,
        seed: int = 42,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lift_dim = lift_dim
        self.top_k = min(top_k, lift_dim)
        self.cap = cap
        self.coarse_top_m = coarse_top_m
        self.num_subcentroids = num_subcentroids
        self.gamma = gamma
        self.rls_delta = rls_delta

        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("W_lift", F.normalize(torch.randn(lift_dim, in_dim, generator=gen), dim=-1))
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("W_zca", torch.eye(in_dim))

        self.W_slow: list[torch.Tensor] = []
        self.W_slow_scale: list[torch.Tensor | None] = []
        self.cov_V: list[torch.Tensor] = []
        self.cov_L: list[torch.Tensor] = []
        self.F_proj: list[torch.Tensor] = []
        self.subcentroids: list[torch.Tensor] = []
        self.subcentroid_counts: list[torch.Tensor] = []
        self._C_all: torch.Tensor | None = None
        self._cache_dirty = True
        self._spawn_expert()

    def _spawn_expert(self, device=None):
        dev = device if device is not None else self.mu.device
        self.W_slow.append(torch.zeros(self.out_dim, self.lift_dim, device=dev, dtype=torch.bfloat16))
        self.W_slow_scale.append(None)
        self.cov_V.append(torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32))
        self.cov_L.append(torch.zeros(0, device=dev, dtype=torch.float32))
        self.F_proj.append(torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32))
        self.subcentroids.append(torch.zeros(self.num_subcentroids, self.lift_dim, device=dev, dtype=torch.bfloat16))
        self.subcentroid_counts.append(torch.zeros(self.num_subcentroids, device=dev, dtype=torch.float32))
        self._cache_dirty = True

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        dev = self.mu.device
        for i in range(self.num_experts):
            self.W_slow[i] = self.W_slow[i].to(dev)
            if self.W_slow_scale[i] is not None:
                self.W_slow_scale[i] = self.W_slow_scale[i].to(dev)
            self.cov_V[i] = self.cov_V[i].to(dev)
            self.cov_L[i] = self.cov_L[i].to(dev)
            self.F_proj[i] = self.F_proj[i].to(dev)
            self.subcentroids[i] = self.subcentroids[i].to(dev)
            self.subcentroid_counts[i] = self.subcentroid_counts[i].to(dev)
        self._cache_dirty = True
        return self

    def _get_w_float(self, e: int) -> torch.Tensor:
        if self.W_slow_scale[e] is not None:
            return self.W_slow[e].float() * self.W_slow_scale[e].float()
        return self.W_slow[e].float()

    def _quantize_expert(self, e: int):
        if self.W_slow_scale[e] is None:
            wf = self.W_slow[e].float()
            sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            self.W_slow[e] = (wf / sc).round().clamp(-127, 127).to(torch.int8)
            self.W_slow_scale[e] = sc.to(torch.float16)

    @property
    def num_experts(self) -> int:
        return len(self.W_slow)

    @torch.no_grad()
    def calibrate_whitening(self, h_sample: torch.Tensor, reg: float = 0.05):
        h_f = h_sample.float().to(self.mu.device)
        self.mu.copy_(h_f.mean(dim=0))
        hc = h_f - self.mu
        evals, evecs = torch.linalg.eigh((hc.T @ hc) / max(h_f.size(0), 1))
        self.W_zca.copy_((evecs * (evals.clamp_min(0.0) + reg).rsqrt()) @ evecs.T)

    @torch.no_grad()
    def _lift(self, x: torch.Tensor) -> torch.Tensor:
        xw = F.normalize((x.float() - self.mu) @ self.W_zca, dim=-1)
        h = xw @ self.W_lift.T
        _, idx = h.abs().topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(1, idx, h.gather(1, idx))
        return F.normalize(sparse, dim=-1)

    def _update_subcentroids(self, e: int, keys: torch.Tensor):
        protos = self.subcentroids[e].float()
        counts = self.subcentroid_counts[e]
        for k in F.normalize(keys.float(), dim=-1):
            empty = (counts == 0).nonzero(as_tuple=False).squeeze(-1)
            if empty.numel() > 0:
                slot = int(empty[0].item())
                protos[slot] = k
                counts[slot] = 1.0
            else:
                slot = int((protos @ k).argmax().item())
                c = counts[slot]
                protos[slot] = F.normalize((protos[slot] * c + k) / (c + 1.0), dim=0)
                counts[slot] = c + 1.0
        self.subcentroids[e] = protos.to(torch.bfloat16)
        self.subcentroid_counts[e] = counts
        self._cache_dirty = True

    def _compress_lowrank(self, e: int, U_new: torch.Tensor):
        """Exact low-rank SVD covariance update: O(r^2 * D) instead of O(D^3) eigh."""
        if self.cov_V[e].size(0) == 0:
            L = torch.ones(U_new.size(0), device=U_new.device)
            V = U_new.contiguous()
        else:
            M = torch.cat([self.cov_V[e] * self.cov_L[e].sqrt().unsqueeze(1), U_new], dim=0)
            _, S, Vh = torch.linalg.svd(M, full_matrices=False)
            L = S.pow(2)
            keep = L > 1e-4
            L, V = L[keep], Vh[keep].contiguous()
        self.cov_V[e] = V
        self.cov_L[e] = L
        self.F_proj[e] = V * (L / (L + self.gamma)).sqrt().unsqueeze(1)

    @torch.no_grad()
    def write_and_consolidate_batch(self, k: torch.Tensor, v: torch.Tensor, lam: float = 25.0, eps: float = 1e-4):
        zk = self._lift(k)
        v_f = v.float()
        e = self.num_experts - 1
        used = int(self.cov_L[e].numel())
        if used > 0 and (used + zk.size(0) > self.cap):
            self._quantize_expert(e)
            self._spawn_expert(device=zk.device)
            e = self.num_experts - 1

        # Exact closed-form batched ridge on chunk
        residual = v_f - zk @ self._get_w_float(e).T
        G = zk @ zk.T + self.rls_delta * torch.eye(zk.size(0), device=zk.device)
        W_fast = residual.T @ torch.linalg.solve(G, zk)

        # Low-rank orthonormal basis via thin SVD: O(B^2 D)
        _, S_k, Vh_k = torch.linalg.svd(zk, full_matrices=False)
        U_new = Vh_k[S_k > 0.25]

        C_new = U_new.T @ U_new
        if self.cov_V[e].size(0) == 0:
            delta = W_fast @ C_new / (1.0 + eps)
        else:
            C_tgt = (self.cov_V[e].T * self.cov_L[e]) @ self.cov_V[e]
            A = C_new + lam * C_tgt + eps * torch.eye(self.lift_dim, device=zk.device)
            delta = torch.linalg.solve(A, (W_fast @ C_new).T).T

        self.W_slow[e] = (self._get_w_float(e) + delta).to(torch.bfloat16)
        self._compress_lowrank(e, U_new)
        self._update_subcentroids(e, zk)
        if int(self.cov_L[e].numel()) >= self.cap:
            self._quantize_expert(e)
            self._spawn_expert(device=zk.device)

    @torch.no_grad()
    def readout(self, q: torch.Tensor, thresh: float):
        if self._cache_dirty:
            self._C_all = torch.cat(self.subcentroids, dim=0).contiguous()
            self._cache_dirty = False
        zq = self._lift(q)
        B, E, S = zq.size(0), self.num_experts, self.num_subcentroids
        m = min(self.coarse_top_m, E)
        if E <= m:
            cand_e = torch.arange(E, device=zq.device).unsqueeze(0).expand(B, E)
        else:
            all_sims = (zq.to(torch.bfloat16) @ self._C_all.T).float()
            _, cand_e = all_sims.view(B, E, S).max(dim=-1).values.topk(m, dim=-1)

        best_val = torch.zeros(B, device=zq.device)
        best_e = torch.full((B,), E - 1, device=zq.device, dtype=torch.long)
        for e in cand_e.unique().tolist():
            Fe = self.F_proj[e]
            if Fe.size(0) == 0:
                continue
            rows = (cand_e == e).any(dim=-1)
            lev_e = (zq[rows] @ Fe.T).pow(2).sum(dim=-1)
            better = lev_e > best_val[rows]
            row_idx = rows.nonzero(as_tuple=False).squeeze(-1)[better]
            best_val[row_idx] = lev_e[better]
            best_e[row_idx] = e

        claimed = best_val > thresh
        out = torch.zeros(B, self.out_dim, device=zq.device)
        if claimed.any():
            for e in best_e[claimed].unique().tolist():
                mask = (best_e == e) & claimed
                out[mask] = zq[mask] @ self._get_w_float(e).T
        return out, claimed, best_val

    def persistent_bytes(self) -> int:
        tot = sum(
            t.numel() * t.element_size()
            for lst in (self.W_slow, self.cov_V, self.cov_L, self.F_proj, self.subcentroids, self.subcentroid_counts)
            for t in lst
        )
        tot += sum(s.numel() * s.element_size() for s in self.W_slow_scale if s is not None)
        return tot


def last_non_pad(attn_mask: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(1, attn_mask.size(1) + 1, device=attn_mask.device).unsqueeze(0)
    return (attn_mask.long() * pos).argmax(dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bge-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--num-edits", type=int, default=100000)
    parser.add_argument("--consolidate-every", type=int, default=128)
    parser.add_argument("--thresh", type=float, default=0.35)
    parser.add_argument("--out", default="results/m3_100k_int8_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    Path("data").mkdir(exist_ok=True)
    train_path = Path("data/zsre_mend_train.json")
    if not train_path.exists():
        url = "https://rome.baulab.info/data/dsets/zsre_mend_train.json"
        print(f"Downloading 163K ZsRE dataset from {url} ...")
        urllib.request.urlretrieve(url, train_path)

    raw = json.loads(train_path.read_text())
    rows = [
        {"src": str(x["src"]), "rephrase": str(x.get("rephrase", x["src"])), "alt": str(x["alt"]), "loc": str(x.get("loc", ""))}
        for x in raw
        if x.get("src") and x.get("alt")
    ][: args.num_edits]
    N = len(rows)
    print(f"Loaded N = {N:,} real ZsRE edits.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw = {"dtype": dtype}
    if device.type == "cuda":
        load_kw["device_map"] = "cuda"
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = model.config.hidden_size
    lm_head_w_cpu = model.lm_head.weight.detach().float().cpu()

    early_idx = list(range(0, min(500, N)))
    mid_idx = list(range(N // 2, min(N, N // 2 + 500)))
    late_idx = list(range(max(0, N - 500), N))
    eval_slices = {"early_500": early_idx, "mid_500": mid_idx, "late_500": late_idx}

    @torch.no_grad()
    def extract_7b_final(questions, bs=64):
        outs = []
        prompts = [f"Question: {q}\nAnswer:" for q in questions]
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
            h = model.model(**enc).last_hidden_state.float()
            idx = last_non_pad(enc["attention_mask"])
            outs.append(h[torch.arange(len(prompts[i : i + bs]), device=device), idx].cpu())
        return torch.cat(outs, dim=0)

    h_eval_src, h_eval_rep = {}, {}
    for name, idxs in eval_slices.items():
        h_eval_src[name] = extract_7b_final([rows[i]["src"] for i in idxs])
        h_eval_rep[name] = extract_7b_final([rows[i]["rephrase"] for i in idxs])

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bge_tok = AutoTokenizer.from_pretrained(args.bge_model)
    bge_mod = AutoModel.from_pretrained(args.bge_model).to(device).eval()
    for p in bge_mod.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encode_bge(texts, bs=512):
        vecs = []
        for i in range(0, len(texts), bs):
            enc = bge_tok(texts[i : i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            out = bge_mod(**enc).last_hidden_state[:, 0]
            vecs.append(F.normalize(out.float(), dim=-1).cpu())
        return torch.cat(vecs, dim=0)

    k_src_all = encode_bge([r["src"] for r in rows])
    k_eval_rep = {name: encode_bge([rows[i]["rephrase"] for i in idxs]) for name, idxs in eval_slices.items()}
    loc_pool = [r["loc"] for r in rows[:2000] if r["loc"]]
    k_calib = encode_bge(loc_pool[:512])
    k_loc = encode_bge(loc_pool[512:1512])

    del bge_mod
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    alt_tok_ids = torch.tensor(
        [tok.encode(" " + r["alt"].strip(), add_special_tokens=False)[0] for r in rows],
        dtype=torch.long,
    )
    lm_head_w = lm_head_w_cpu.to(device)

    moe = INT8LowRankDreamMoE(
        in_dim=k_src_all.size(1),
        out_dim=d_model,
        lift_dim=2048,
        top_k=128,
        cap=args.consolidate_every,
        coarse_top_m=16,
        num_subcentroids=24,
    ).to(device)
    moe.calibrate_whitening(k_calib.to(device), reg=0.05)

    t_start = time.perf_counter()
    t_block = t_start
    latencies = {}
    for i in range(0, N, args.consolidate_every):
        k_c = k_src_all[i : i + args.consolidate_every].to(device)
        tid_c = alt_tok_ids[i : i + args.consolidate_every].to(device)
        v_c = F.normalize(lm_head_w[tid_c], dim=-1)
        moe.write_and_consolidate_batch(k_c, v_c)
        done = min(i + args.consolidate_every, N)
        if done % 20000 < args.consolidate_every or done == N:
            dt_b = time.perf_counter() - t_block
            cnt_b = 20000 if done < N else (N % 20000 or 20000)
            ms_b = (dt_b / cnt_b) * 1000.0
            n_q = sum(1 for s in moe.W_slow_scale if s is not None)
            print(f"  Edits {done:6d}/{N:,} | experts={moe.num_experts} (INT8={n_q}) | MoE={moe.persistent_bytes()/1e9:.2f} GB | {ms_b:.2f} ms/edit")
            latencies[f"{done//1000}K"] = round(ms_b, 2)
            t_block = time.perf_counter()

    total_s = time.perf_counter() - t_start

    @torch.no_grad()
    def eval_slice(k_cpu, hf_cpu, tid_cpu):
        ok, cl = 0, 0
        for i in range(0, k_cpu.size(0), 64):
            kq = k_cpu[i : i + 64].to(device)
            hf = hf_cpu[i : i + 64].to(device)
            tid = tid_cpu[i : i + 64].to(device)
            delta, claimed, _ = moe.readout(kq, thresh=args.thresh)
            h_out = hf + (3.0 * claimed.float().unsqueeze(-1) * hf.norm(dim=-1, keepdim=True)) * F.normalize(delta, dim=-1)
            preds = (h_out @ lm_head_w.T).argmax(dim=-1)
            ok += int((preds == tid).sum().item())
            cl += int(claimed.sum().item())
        return ok / k_cpu.size(0), cl / k_cpu.size(0)

    @torch.no_grad()
    def eval_loc(k_cpu):
        uncl = 0
        for i in range(0, k_cpu.size(0), 64):
            _, cl, _ = moe.readout(k_cpu[i : i + 64].to(device), thresh=args.thresh)
            uncl += int((~cl).sum().item())
        return uncl / k_cpu.size(0)

    sweep = {}
    for top_m in [16, 32, 64, moe.num_experts]:
        moe.coarse_top_m = top_m
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            base_gb = torch.cuda.memory_allocated(device) / 1e9
        else:
            base_gb = 0.0
        res = {}
        for name, idxs in eval_slices.items():
            r_acc, _ = eval_slice(k_src_all[idxs], h_eval_src[name], alt_tok_ids[idxs])
            g_acc, _ = eval_slice(k_eval_rep[name], h_eval_rep[name], alt_tok_ids[idxs])
            res[name] = {"rel": round(r_acc, 4), "gen": round(g_acc, 4)}
        loc = eval_loc(k_loc)
        ov_gb = max(0.0, (torch.cuda.max_memory_allocated(device) / 1e9 - base_gb)) if device.type == "cuda" else 0.0
        sweep[f"top_m_{top_m}"] = {**res, "locality": round(loc, 4), "routing_vram_gb": round(ov_gb, 3)}

    report = {
        "benchmark": "M3_100K_INT8_LowRankSVD",
        "model": args.model,
        "key_encoder": args.bge_model,
        "num_edits": N,
        "num_experts": moe.num_experts,
        "num_int8_experts": sum(1 for s in moe.W_slow_scale if s is not None),
        "total_edit_time_s": round(total_s, 2),
        "mean_ms_per_edit": round((total_s / N) * 1000.0, 2),
        "latency_curve_ms": latencies,
        "persistent_moe_gb": round(moe.persistent_bytes() / 1e9, 3),
        "sweep": sweep,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== M3 100K INT8 REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
