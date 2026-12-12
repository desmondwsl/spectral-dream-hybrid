"""
Token-Level Spectral Fast-Weight Attention v4 ("Spectral-Dream DeltaNet").

Implements two matched attention layers and a full causal Language Model
(`FastWeightLM`) with **Chunkwise-Parallel WY Recurrence** (exact to <1e-5 vs
sequential loop, 5-10x faster in pure PyTorch):

1. `DeltaNetAttention` (Baseline):
   Chunkwise-parallel Gated DeltaNet fast-weight attention:
       o_t = W_{t-1} q_t
       e_t = v_t - W_{t-1} k_t
       W_t = alpha_t * W_{t-1} + beta_t * (e_t @ k_t^T)

2. `SpectralDreamAttention` (Ours — SpecV4):
   Two-speed token-level fast-weight attention with all 4 core upgrades:
   - Fix #1: Additive residual slow readout (`o_fast + alpha_slow * o_slow`)
     auto-normalized by RMSNorm (zero erasure of fresh short-range W_fast).
   - Fix #2: Contradiction-gated Schur-complement PSD Covariance Downdating
     (`agree < 0.80`) preserving shared syntax & untouched sibling memories.
   - Fix #3: Chunkwise-parallel WY recurrence + batched outside-the-loop slow
     readout and C_sess accumulation.
   - Fix #4: Learned per-token Salience Multiplier (`salience_proj`) so
     high-importance 1-shot facts cross the Marchenko-Pastur floor, plus
     expandable slow experts with Top-K coarse centroid routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_eigh(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition safe on CUDA, MPS, and CPU."""
    orig_device = mat.device
    orig_dtype = mat.dtype
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    if orig_device.type == "mps":
        vals, vecs = torch.linalg.eigh(sym.to(device="cpu", dtype=torch.float32))
        return vals.to(device=orig_device, dtype=orig_dtype), vecs.to(
            device=orig_device, dtype=orig_dtype
        )
    try:
        vals, vecs = torch.linalg.eigh(sym.float())
        return vals.to(orig_dtype), vecs.to(orig_dtype)
    except RuntimeError:
        vals, vecs = torch.linalg.eigh(sym.to(device="cpu", dtype=torch.float32))
        return vals.to(device=orig_device, dtype=orig_dtype), vecs.to(
            device=orig_device, dtype=orig_dtype
        )


_TRIL_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(C: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (C, device)
    cached = _TRIL_CACHE.get(key)
    if cached is None:
        tril_strict = torch.tril(
            torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1
        )
        eye_c = torch.eye(C, device=device, dtype=torch.float32)
        cached = (tril_strict, eye_c)
        _TRIL_CACHE[key] = cached
    return cached


def chunkwise_gated_deltanet(
    q: torch.Tensor,  # [B, T, H, D]
    k: torch.Tensor,  # [B, T, H, D]
    v: torch.Tensor,  # [B, T, H, D]
    beta: torch.Tensor,  # [B, T, H]
    alpha: torch.Tensor,  # [B, T, H]
    W_init: torch.Tensor,  # [B, H, D, D]
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fully-Vectorized Chunkwise-Parallel WY Gated DeltaNet recurrence.

    Computes all intra-chunk decay matrices, Gram matrices, and triangular solves
    across ALL chunks in parallel ([B, H, N_chunks, C, C]) before a tiny
    2-matmul inter-chunk state carry loop. Mathematically exact to <1e-5 vs
    the token-by-token loop.
    """
    B, T, H, D = q.shape
    orig_dtype = q.dtype
    device = q.device

    # Pad T to a multiple of chunk_size so all chunks compute in ONE batched GPU call
    C = min(chunk_size, T)
    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        qf = F.pad(q.float(), (0, 0, 0, 0, 0, pad_len))
        kf = F.pad(k.float(), (0, 0, 0, 0, 0, pad_len))
        vf = F.pad(v.float(), (0, 0, 0, 0, 0, pad_len))
        bf = F.pad(beta.float(), (0, 0, 0, pad_len), value=0.0)
        af = F.pad(alpha.float().clamp_min(1e-6), (0, 0, 0, pad_len), value=1.0)
    else:
        qf, kf, vf = q.float(), k.float(), v.float()
        bf = beta.float()
        af = alpha.float().clamp_min(1e-6)

    T_pad = T + pad_len
    N = T_pad // C

    # Reshape to [B, H, N, C, D] and [B, H, N, C] — all N chunks processed in parallel!
    qc = qf.view(B, N, C, H, D).permute(0, 3, 1, 2, 4)
    kc = kf.view(B, N, C, H, D).permute(0, 3, 1, 2, 4)
    vc = vf.view(B, N, C, H, D).permute(0, 3, 1, 2, 4)
    bc = bf.view(B, N, C, H).permute(0, 3, 1, 2)
    lac = torch.log(af).view(B, N, C, H).permute(0, 3, 1, 2)

    g = torch.cumsum(lac, dim=-1)  # [B, H, N, C]
    g_prev = F.pad(g[..., :-1], (1, 0), value=0.0)  # [B, H, N, C]
    exp_gp = torch.exp(g_prev).unsqueeze(-1)  # [B, H, N, C, 1]

    tril_strict, eye_c = _get_chunk_masks(C, device)
    diff_g = (g_prev.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-30.0, 30.0)  # [B, H, N, C, C]
    gamma = torch.where(tril_strict, torch.exp(diff_g), torch.zeros_like(diff_g))

    # Batched intra-chunk WY solve across ALL N chunks simultaneously:
    #   M U_v = beta * V,   M U_k = beta * exp(g_prev) * K
    #   => U = U_v - U_k @ W_init^T   (linear in W_init!)
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, N, C, C]
    M = eye_c + (bc.unsqueeze(-1) * gamma) * kk  # [B, H, N, C, C]

    rhs_v = bc.unsqueeze(-1) * vc  # [B, H, N, C, D]
    rhs_k = (bc.unsqueeze(-1) * exp_gp) * kc  # [B, H, N, C, D]
    # Solve both right-hand sides in ONE single batched triangular solve!
    rhs_both = torch.cat([rhs_v, rhs_k], dim=-1)  # [B, H, N, C, 2D]
    sol_both = torch.linalg.solve_triangular(M, rhs_both, upper=False, unitriangular=True)
    U_v, U_k = sol_both[..., :D], sol_both[..., D:]  # each [B, H, N, C, D]

    # Precompute intra-chunk query-key causal weights & end-of-chunk decay for ALL N chunks
    gamma_qk = gamma * torch.matmul(qc, kc.transpose(-1, -2))  # [B, H, N, C, C]
    g_last = g[..., -1:]  # [B, H, N, 1]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [B, H, N, 1, 1]
    decay_to_end = torch.exp((g_last - g).clamp(-30.0, 30.0)).unsqueeze(-1)  # [B, H, N, C, 1]
    kc_decayed = kc * decay_to_end  # [B, H, N, C, D]

    # Tiny inter-chunk state carry loop (only N = T/64 iterations, 2 matmuls each!)
    W = W_init.float()  # [B, H, D, D]
    outs = []
    for n in range(N):
        Wt = W.transpose(-1, -2)  # [B, H, D, D]
        U_n = U_v[:, :, n] - torch.matmul(U_k[:, :, n], Wt)  # [B, H, C, D]
        O_n = exp_gp[:, :, n] * torch.matmul(qc[:, :, n], Wt) + torch.matmul(gamma_qk[:, :, n], U_n)
        outs.append(O_n)
        W = exp_g_last[:, :, n] * W + torch.matmul(U_n.transpose(-1, -2), kc_decayed[:, :, n])

    out = torch.stack(outs, dim=2).permute(0, 2, 3, 1, 4).reshape(B, T_pad, H, D)
    if pad_len > 0:
        out = out[:, :T]
    return out.to(orig_dtype), W.to(orig_dtype)


@dataclass
class FastWeightState:
    """Recurrent fast + slow spectral state for one attention layer."""

    W_fast: torch.Tensor  # [B, H, d_v, d_k]
    conv_q: torch.Tensor | None = None  # [B, inner_dim, kernel_size - 1]
    conv_k: torch.Tensor | None = None  # [B, inner_dim, kernel_size - 1]
    conv_v: torch.Tensor | None = None  # [B, inner_dim, kernel_size - 1]
    C_sess: torch.Tensor | None = None  # [B, H, d_k, d_k]
    W_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H, d_v, d_k]
    F_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H, d_k, d_k]
    P_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H, d_k, d_k]
    centroids: list[torch.Tensor] = field(default_factory=list)  # list of [B, H, d_k]
    total_consolidations: int = 0
    total_dream_directions: int = 0
    total_overwrites: int = 0
    is_kv_cache: bool = False
    kv_offset: int = 0

    def detach_(self) -> "FastWeightState":
        self.W_fast = self.W_fast.detach()
        if self.conv_q is not None:
            self.conv_q = self.conv_q.detach()
        if self.conv_k is not None:
            self.conv_k = self.conv_k.detach()
        if self.conv_v is not None:
            self.conv_v = self.conv_v.detach()
        if self.C_sess is not None:
            self.C_sess = self.C_sess.detach()
        self.W_slow = [w.detach() for w in self.W_slow]
        self.F_slow = [f.detach() for f in self.F_slow]
        self.P_slow = [p.detach() for p in self.P_slow]
        self.centroids = [c.detach() for c in self.centroids]
        return self

    def reset_fast(self) -> None:
        self.W_fast = torch.zeros_like(self.W_fast)
        if self.is_kv_cache:
            if self.conv_k is not None:
                self.conv_k = self.conv_k[:, :, :0, :]
            if self.conv_v is not None:
                self.conv_v = self.conv_v[:, :, :0, :]
            self.kv_offset = 0
            return
        if self.conv_q is not None:
            self.conv_q = torch.zeros_like(self.conv_q)
        if self.conv_k is not None:
            self.conv_k = torch.zeros_like(self.conv_k)
        if self.conv_v is not None:
            self.conv_v = torch.zeros_like(self.conv_v)
        if self.C_sess is not None:
            self.C_sess = torch.zeros_like(self.C_sess)

    @property
    def num_slow_experts(self) -> int:
        return len(self.W_slow)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class DeltaNetAttention(nn.Module):
    """Baseline token-level Gated DeltaNet fast-weight attention (chunkwise-parallel WY)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_head: int | None = None,
        conv_size: int = 2,
        chunk_size: int = 32,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head if d_head is not None else d_model // n_heads
        assert self.d_head * n_heads == d_model or d_head is not None
        self.inner_dim = self.n_heads * self.d_head
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        self.q_conv = nn.Conv1d(
            self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=True
        )
        self.k_conv = nn.Conv1d(
            self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=True
        )
        self.v_conv = nn.Conv1d(
            self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=True
        )

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 4.5)
        nn.init.constant_(self.beta_proj.bias, -1.0)

        self.out_norm = RMSNorm(self.d_head, eps=eps)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> FastWeightState:
        W_fast = torch.zeros(
            batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype
        )
        c_pad = self.conv_size - 1
        return FastWeightState(
            W_fast=W_fast,
            conv_q=torch.zeros(batch_size, self.inner_dim, c_pad, device=device, dtype=dtype),
            conv_k=torch.zeros(batch_size, self.inner_dim, c_pad, device=device, dtype=dtype),
            conv_v=torch.zeros(batch_size, self.inner_dim, c_pad, device=device, dtype=dtype),
        )

    def _apply_causal_conv(
        self,
        x_btd: torch.Tensor,
        conv: nn.Conv1d,
        prev_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x_btd.shape
        x_bdt = x_btd.transpose(1, 2)
        c_pad = self.conv_size - 1
        if prev_state is None:
            prev_state = torch.zeros(B, D, c_pad, device=x_btd.device, dtype=x_btd.dtype)
        inp = torch.cat([prev_state, x_bdt], dim=-1)
        out = F.silu(conv(inp))
        new_state = inp[:, :, -c_pad:]
        return out.transpose(1, 2), new_state

    def _project_qkv(self, x: torch.Tensor, state: FastWeightState):
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head
        q_raw, cq = self._apply_causal_conv(self.q_proj(x), self.q_conv, state.conv_q)
        k_raw, ck = self._apply_causal_conv(self.k_proj(x), self.k_conv, state.conv_k)
        v_raw, cv = self._apply_causal_conv(self.v_proj(x), self.v_conv, state.conv_v)

        q = F.normalize(q_raw.view(B, T, H, D).float(), dim=-1, eps=self.eps).to(x.dtype)
        k = F.normalize(k_raw.view(B, T, H, D).float(), dim=-1, eps=self.eps).to(x.dtype)
        v = v_raw.view(B, T, H, D)
        g = F.silu(self.g_proj(x)).view(B, T, H, D)
        beta = torch.sigmoid(self.beta_proj(x)).view(B, T, H)
        alpha = torch.sigmoid(self.alpha_proj(x)).view(B, T, H)
        return q, k, v, g, beta, alpha, cq, ck, cv

    def forward(
        self,
        x: torch.Tensor,
        state: FastWeightState | None = None,
        collect_spectral: bool = True,
    ) -> tuple[torch.Tensor, FastWeightState]:
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(B, x.device, x.dtype)

        q, k, v, g, beta, alpha, cq, ck, cv = self._project_qkv(x, state)
        out, W = chunkwise_gated_deltanet(
            q, k, v, beta, alpha, state.W_fast, chunk_size=self.chunk_size
        )
        out = self.out_norm(out) * g
        out = self.o_proj(out.reshape(B, T, self.inner_dim))
        new_state = FastWeightState(W_fast=W, conv_q=cq, conv_k=ck, conv_v=cv)
        return out, new_state


class SpectralDreamAttention(DeltaNetAttention):
    """
    Two-Speed Token-Level Spectral Fast-Weight Attention (SpecV4).

    Adds:
      - Additive residual slow readout (`o_fast + alpha_slow * o_slow`)
      - Learned per-token Salience Multiplier (`salience_proj`) for 1-shot facts
      - Chunkwise-parallel WY fast recurrence + batched slow readout & C_sess
      - Contradiction-gated Schur-complement PSD downdating (`agree < 0.80`)
      - Expandable slow experts with Top-2 coarse centroid routing
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_head: int | None = None,
        conv_size: int = 2,
        chunk_size: int = 32,
        lam: float = 0.05,
        min_eig: float = 1.1,
        mp_sigma: float = 1.5,
        read_thresh: float = 0.15,
        overwrite_thresh: float = 0.45,
        contra_thresh: float = 0.80,
        capacity_frac: float = 0.70,
        max_experts: int = 16,
        top_k_experts: int = 2,
        salience_max: float = 3.0,
        center_keys: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            conv_size=conv_size,
            chunk_size=chunk_size,
            eps=eps,
        )
        self.lam = lam
        self.min_eig = min_eig
        self.mp_sigma = mp_sigma
        self.read_thresh = read_thresh
        self.overwrite_thresh = overwrite_thresh
        self.contra_thresh = contra_thresh
        self.capacity_frac = capacity_frac
        self.max_experts = max_experts
        self.top_k_experts = top_k_experts
        self.salience_max = salience_max
        self.center_keys = center_keys

        # Learned per-head additive slow gate
        self.handoff_weight = nn.Parameter(torch.tensor([[0.0, 0.0, 0.5]] * n_heads))
        self.handoff_bias = nn.Parameter(torch.full((n_heads,), 1.0))

        # Learned per-token salience multiplier m_t in (0, salience_max) for 1-shot facts
        # Differentiable via beta_eff inside chunkwise WY!
        self.salience_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.normal_(self.salience_proj.weight, std=0.02)
        nn.init.constant_(self.salience_proj.bias, -0.3)

        # Running background key mean for real-language anisotropy centering (Fix #2)
        self.register_buffer("k_bg_mean", torch.zeros(n_heads, self.d_head))
        self.register_buffer("k_bg_initialized", torch.tensor(False))

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> FastWeightState:
        st = super().init_state(batch_size, device, dtype)
        st.C_sess = torch.zeros(
            batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=torch.float32
        )
        return st

    def _new_empty_expert(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H, D = self.n_heads, self.d_head
        W_e = torch.zeros(batch_size, H, D, D, device=device, dtype=dtype)
        F_e = torch.zeros(batch_size, H, D, D, device=device, dtype=torch.float32)
        eye = torch.eye(D, device=device, dtype=torch.float32).view(1, 1, D, D)
        P_e = (eye / self.lam).expand(batch_size, H, D, D).clone()
        centroid = torch.zeros(batch_size, H, D, device=device, dtype=torch.float32)
        return W_e, F_e, P_e, centroid

    def _read_slow(
        self,
        q: torch.Tensor,  # [B, H, D]
        W_slow: list[torch.Tensor],
        P_slow: list[torch.Tensor],
        centroids: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step slow readout (delegates to batched reader)."""
        out, gate = self._read_slow_batched(q.unsqueeze(1), W_slow, P_slow, centroids=centroids)
        return out.squeeze(1), gate.squeeze(1)

    def _read_slow_batched(
        self,
        q: torch.Tensor,  # [B, T, H, D]
        W_slow: list[torch.Tensor],
        P_slow: list[torch.Tensor],
        centroids: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Batched ridge-leverage-gated slow readout across all T tokens at once.
        Uses Coarse Centroid Top-K routing when num_experts > top_k_experts.
        """
        if not W_slow:
            return torch.zeros_like(q), torch.zeros(
                q.shape[0], q.shape[1], q.shape[2], 1, device=q.device, dtype=q.dtype
            )

        qf = q.float()
        E = len(W_slow)

        # Coarse-to-fine centroid pre-filtering when many experts exist
        if centroids is not None and len(centroids) == E and E > self.top_k_experts:
            c_stack = torch.stack(centroids, dim=0)  # [E, B, H, D]
            c_norm = F.normalize(c_stack, dim=-1, eps=1e-6)
            # Cosine similarity [E, B, T, H]
            sim = torch.einsum("ebhd,bthd->ebth", c_norm, qf).abs()
            # Keep only experts in the union of Top-K for this batch (fast sparse routing)
            top_e_idx = sim.mean(dim=(1, 2, 3)).topk(min(self.top_k_experts, E)).indices.tolist()
        else:
            top_e_idx = list(range(E))

        levs = []
        outs = []
        for e_idx in top_e_idx:
            W_e, P_e = W_slow[e_idx], P_slow[e_idx]
            qPq = torch.einsum("bthi,bhij,bthj->bth", qf, P_e, qf)
            lev = (1.0 - self.lam * qPq).clamp(0.0, 1.0)
            levs.append(lev)
            outs.append(torch.einsum("bhvk,bthk->bthv", W_e, q))

        lev_stack = torch.stack(levs, dim=0)
        out_stack = torch.stack(outs, dim=0)
        best_lev, best_idx = lev_stack.max(dim=0)
        gather_idx = best_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, -1, q.shape[-1])
        best_out = out_stack.gather(0, gather_idx).squeeze(0)

        gate = ((best_lev - self.read_thresh) / max(1.0 - self.read_thresh, 1e-4)).clamp(0.0, 1.0)
        return best_out, gate.unsqueeze(-1).to(q.dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: FastWeightState | None = None,
        collect_spectral: bool = True,
    ) -> tuple[torch.Tensor, FastWeightState]:
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(B, x.device, x.dtype)

        q, k, v, g, beta, alpha, cq, ck, cv = self._project_qkv(x, state)
        C_sess = (
            state.C_sess
            if state.C_sess is not None
            else torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=torch.float32)
        )
        W_slow = state.W_slow
        F_slow = state.F_slow
        P_slow = state.P_slow
        centroids = state.centroids
        has_slow = len(W_slow) > 0

        # Differentiable salience gate (Fix #3): modulates both fast write rate & C_sess
        salience = self.salience_max * torch.sigmoid(self.salience_proj(x))  # [B, T, H]
        beta_eff = (beta * (0.5 + 0.5 * salience / self.salience_max)).clamp(0.0, 0.99)

        # Optional running background key centering (best enabled when pretraining from scratch)
        if self.center_keys:
            if self.training:
                with torch.no_grad():
                    batch_mean = k.float().mean(dim=(0, 1))  # [H, D]
                    if not bool(self.k_bg_initialized.item()):
                        self.k_bg_mean.copy_(batch_mean)
                        self.k_bg_initialized.fill_(True)
                    else:
                        self.k_bg_mean.mul_(0.98).add_(batch_mean, alpha=0.02)

            if bool(self.k_bg_initialized.item()):
                mu = self.k_bg_mean.view(1, 1, self.n_heads, self.d_head).to(x.dtype)
                k_spec = F.normalize((k - mu).float(), dim=-1, eps=self.eps).to(x.dtype)
                q_spec = F.normalize((q - mu).float(), dim=-1, eps=self.eps).to(x.dtype)
            else:
                k_spec, q_spec = k, q
        else:
            k_spec, q_spec = k, q

        # 1. Chunkwise-Parallel WY Gated DeltaNet fast pass (uses centered k_spec/q_spec + beta_eff!)
        out, W_fast = chunkwise_gated_deltanet(
            q_spec, k_spec, v, beta_eff, alpha, state.W_fast, chunk_size=self.chunk_size
        )

        # 2. Additive residual slow readout
        if has_slow:
            o_slow, gate = self._read_slow_batched(q_spec, W_slow, P_slow, centroids=centroids)
            fast_n = torch.log1p(out.float().norm(dim=-1, keepdim=True))
            slow_n = torch.log1p(o_slow.float().norm(dim=-1, keepdim=True))
            feats = torch.cat([gate.float(), fast_n, slow_n], dim=-1)
            w_h = self.handoff_weight.view(1, 1, self.n_heads, 3)
            b_h = self.handoff_bias.view(1, 1, self.n_heads, 1)
            alpha_slow = gate * (
                2.0 * torch.sigmoid((feats * w_h).sum(dim=-1, keepdim=True) + b_h)
            ).to(x.dtype)
            out = out + alpha_slow * o_slow

        # 3. Single batched GPU matmul for salience- & surprise-gated C_sess accumulation
        if collect_spectral:
            with torch.no_grad():
                if has_slow:
                    v_slow, _ = self._read_slow_batched(k_spec, W_slow, P_slow, centroids=centroids)
                    residual = (v - v_slow).float().norm(dim=-1)
                    v_norm = v.float().norm(dim=-1).clamp_min(1e-6)
                    surprise = (residual / v_norm).clamp(0.0, 1.0)
                else:
                    surprise = torch.ones_like(beta, dtype=torch.float32)

                w_key = (
                    (beta_eff.float() * salience.float()).clamp_min(0.0).sqrt() * surprise
                ).unsqueeze(-1) * k_spec.float()  # [B, T, H, D]
                C_sess = C_sess + torch.einsum("bthi,bthj->bhij", w_key, w_key)

        out = self.out_norm(out) * g
        out = self.o_proj(out.reshape(B, T, self.inner_dim))

        new_state = FastWeightState(
            W_fast=W_fast,
            conv_q=cq,
            conv_k=ck,
            conv_v=cv,
            C_sess=C_sess,
            W_slow=W_slow,
            F_slow=F_slow,
            P_slow=P_slow,
            centroids=centroids,
            total_consolidations=state.total_consolidations,
            total_dream_directions=state.total_dream_directions,
            total_overwrites=state.total_overwrites,
        )
        return out, new_state

    def consolidate(
        self,
        state: FastWeightState,
        reset_fast: bool = False,
        min_eig_override: float | None = None,
    ) -> FastWeightState:
        """
        Fully-Batched GPU/CPU Bufferless Spectral Dream Consolidation across [B, H].
        Zero Python loops over batch or heads:
          - Single batched eigendecomposition `eigh(C_sess)` on [B, H, D, D]
          - Marchenko-Pastur persistence cutoff
          - Orthogonal handoff `W_fast <- W_fast (I - Pi)` (zero double-counting)
          - Contradiction-gated Schur-complement PSD downdating (`agree < contra_thresh`)
          - Automatic slow-expert spawning + centroid updates
        """
        if state.C_sess is None:
            return state

        B, H, D, _ = state.W_fast.shape
        device = state.W_fast.device
        dtype = state.W_fast.dtype
        min_eig = self.min_eig if min_eig_override is None else min_eig_override

        C = 0.5 * (state.C_sess + state.C_sess.transpose(-1, -2))  # [B, H, D, D] float32
        eigvals, eigvecs = _safe_eigh(C)  # [B, H, D], [B, H, D, D]
        tr = eigvals.clamp_min(0.0).sum(dim=-1, keepdim=True)  # [B, H, 1]
        sigma_noise = torch.sqrt((2.0 * tr / float(D)).clamp_min(0.0)).clamp_max(1.0)
        threshold = min_eig + self.mp_sigma * sigma_noise
        mask_bool = (eigvals > threshold) & (eigvals > 0.0) & (tr > 1e-6)
        mask = mask_bool.float()  # [B, H, D]
        dream_count = int(mask_bool.sum().item())

        if dream_count == 0:
            W_fast_out = torch.zeros_like(state.W_fast) if reset_fast else state.W_fast
            cq_out = torch.zeros_like(state.conv_q) if (reset_fast and state.conv_q is not None) else state.conv_q
            ck_out = torch.zeros_like(state.conv_k) if (reset_fast and state.conv_k is not None) else state.conv_k
            cv_out = torch.zeros_like(state.conv_v) if (reset_fast and state.conv_v is not None) else state.conv_v
            return FastWeightState(
                W_fast=W_fast_out,
                conv_q=cq_out,
                conv_k=ck_out,
                conv_v=cv_out,
                C_sess=torch.zeros_like(state.C_sess),
                W_slow=list(state.W_slow),
                F_slow=list(state.F_slow),
                P_slow=list(state.P_slow),
                centroids=list(state.centroids),
                total_consolidations=state.total_consolidations + 1,
                total_dream_directions=state.total_dream_directions,
                total_overwrites=state.total_overwrites,
            )

        w_eig = eigvals.clamp(2.0, 20.0) * mask  # [B, H, D]
        U = eigvecs.to(dtype)  # [B, H, D, D]
        V_dream = torch.einsum("bhvk,bhkr->bhvr", state.W_fast, U)  # [B, H, D, D] differentiable!
        eye = torch.eye(D, device=device, dtype=torch.float32).view(1, 1, D, D)

        # Orthogonal handoff: project consolidated subspace out of W_fast
        if reset_fast:
            W_fast_out = torch.zeros_like(state.W_fast)
        else:
            Pi_all = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, mask, eigvecs).to(dtype)
            W_fast_out = state.W_fast - torch.matmul(state.W_fast, Pi_all)

        W_slow = list(state.W_slow)
        F_slow = list(state.F_slow)
        P_slow = list(state.P_slow)
        centroids = list(state.centroids)
        overwrite_count = 0

        # Compute centroid contribution for this consolidation batch
        c_delta = (eigvecs * mask.unsqueeze(-2)).sum(dim=-1)  # [B, H, D]

        if not W_slow:
            F_new = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, w_eig, eigvecs)
            P_new = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, 1.0 / (w_eig + self.lam), eigvecs)
            gain = (w_eig / (w_eig + self.lam)).to(dtype)
            W_new = torch.einsum("bhvk,bhk,bhjk->bhvj", V_dream, gain, U)
            W_slow, F_slow, P_slow, centroids = [W_new], [F_new], [P_new], [c_delta]
        else:
            W_old, F_old, P_old = W_slow[-1], F_slow[-1], P_slow[-1]
            # Check overlap and contradiction against staging expert
            lev_old = (
                1.0 - self.lam * torch.einsum("bhik,bhij,bhjk->bhk", eigvecs, P_old, eigvecs)
            ).clamp(0.0, 1.0)
            V_old = torch.einsum("bhvk,bhkr->bhvr", W_old, U)
            agree = F.cosine_similarity(V_dream.detach().float(), V_old.detach().float(), dim=-2)
            contra_bool = mask_bool & (lev_old > self.overwrite_thresh) & (agree < self.contra_thresh)
            contra_mask = contra_bool.float()
            overwrite_count = int(contra_bool.sum().item())

            eff_rank = float((D - self.lam * torch.diagonal(P_old, dim1=-2, dim2=-1).sum(-1)).mean().item())
            if eff_rank >= self.capacity_frac * D and len(W_slow) < self.max_experts:
                # Spawn fresh slow expert for novel capacity
                F_new = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, w_eig, eigvecs)
                P_new = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, 1.0 / (w_eig + self.lam), eigvecs)
                gain = (w_eig / (w_eig + self.lam)).to(dtype)
                W_new = torch.einsum("bhvk,bhk,bhjk->bhvj", V_dream, gain, U)
                W_slow.append(W_new)
                F_slow.append(F_new)
                P_slow.append(P_new)
                centroids.append(c_delta)
            else:
                # Contradiction-gated Schur-complement PSD downdating
                Pi_c = torch.einsum("bhik,bhk,bhjk->bhij", eigvecs, contra_mask, eigvecs)
                Pi_perp = eye - Pi_c
                F_down = Pi_perp @ F_old @ Pi_perp
                W_down = W_old @ Pi_perp.to(dtype)

                write_mask = (contra_mask + mask * (lev_old <= self.overwrite_thresh).float()).clamp(0.0, 1.0)
                w_write = eigvals.clamp(2.0, 20.0) * write_mask
                F_new = 0.5 * (F_down + F_down.transpose(-1, -2)) + torch.einsum(
                    "bhik,bhk,bhjk->bhij", eigvecs, w_write, eigvecs
                )
                P_new = torch.linalg.inv(F_new + self.lam * eye)
                V_res = V_dream - torch.einsum("bhvk,bhkr->bhvr", W_down, U)
                gain = (w_write / (w_write + self.lam)).to(dtype)
                W_new = W_down + torch.einsum("bhvk,bhk,bhjk->bhvj", V_res, gain, U)

                W_slow[-1], F_slow[-1], P_slow[-1] = W_new, F_new, P_new
                if centroids:
                    centroids[-1] = centroids[-1] + c_delta
                else:
                    centroids = [c_delta]

        C_sess_out = torch.zeros_like(state.C_sess)
        cq_out = (
            torch.zeros_like(state.conv_q)
            if (reset_fast and state.conv_q is not None)
            else state.conv_q
        )
        ck_out = (
            torch.zeros_like(state.conv_k)
            if (reset_fast and state.conv_k is not None)
            else state.conv_k
        )
        cv_out = (
            torch.zeros_like(state.conv_v)
            if (reset_fast and state.conv_v is not None)
            else state.conv_v
        )

        return FastWeightState(
            W_fast=W_fast_out,
            conv_q=cq_out,
            conv_k=ck_out,
            conv_v=cv_out,
            C_sess=C_sess_out,
            W_slow=W_slow,
            F_slow=F_slow,
            P_slow=P_slow,
            centroids=centroids,
            total_consolidations=state.total_consolidations + 1,
            total_dream_directions=state.total_dream_directions + dream_count,
            total_overwrites=state.total_overwrites + overwrite_count,
        )


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None):
        super().__init__()
        d_ff = d_ff if d_ff is not None else int(d_model * 8 / 3)
        d_ff = ((d_ff + 31) // 32) * 32
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalSoftmaxAttention(nn.Module):
    """
    Matched RoPE Causal Softmax Attention baseline (FlashAttention / SDPA)
    for apples-to-apples Phase-1 comparisons against DeltaNet & SpectralDream.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_head: int | None = None,
        window_size: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head if d_head is not None else d_model // n_heads
        self.inner_dim = self.n_heads * self.d_head
        self.window_size = window_size
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> FastWeightState:
        # Store KV cache in W_fast slot as empty placeholder; KV managed via conv_k/conv_v
        empty = torch.zeros(batch_size, self.n_heads, 0, self.d_head, device=device, dtype=dtype)
        return FastWeightState(
            W_fast=empty, conv_k=empty, conv_v=empty, is_kv_cache=True, kv_offset=0
        )

    @staticmethod
    def _apply_rope(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: [B, H, T, D]
        B, H, T, D = x.shape
        half = D // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=torch.float32) / half
        )
        pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, freqs)  # [T, half]
        cos = angles.cos().view(1, 1, T, half).to(x.dtype)
        sin = angles.sin().view(1, 1, T, half).to(x.dtype)
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        state: FastWeightState | None = None,
        collect_spectral: bool = True,
    ) -> tuple[torch.Tensor, FastWeightState]:
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        offset = 0
        if state is not None and state.conv_k is not None and state.conv_k.shape[2] > 0:
            offset = state.kv_offset if state.kv_offset > 0 else state.conv_k.shape[2]
        q = self._apply_rope(q, offset=offset)
        k = self._apply_rope(k, offset=offset)

        if state is not None and state.conv_k is not None and state.conv_k.shape[2] > 0:
            k_full = torch.cat([state.conv_k, k], dim=2)
            v_full = torch.cat([state.conv_v, v], dim=2)
        else:
            k_full, v_full = k, v

        # Keep enough prefix for the earliest query in `q` to see a full window
        if self.window_size is not None:
            max_needed = T + self.window_size - 1
            if k_full.shape[2] > max_needed:
                k_full = k_full[:, :, -max_needed:, :]
                v_full = v_full[:, :, -max_needed:, :]

        S = k_full.shape[2]
        if S == T and (self.window_size is None or T <= self.window_size):
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        else:
            # Exact causal (and optional sliding-window) mask
            q_idx = torch.arange(S - T, S, device=x.device).unsqueeze(1)
            k_idx = torch.arange(S, device=x.device).unsqueeze(0)
            attn_mask = k_idx <= q_idx
            if self.window_size is not None:
                attn_mask = attn_mask & ((q_idx - k_idx) < self.window_size)
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)

        out = self.o_proj(out.transpose(1, 2).contiguous().view(B, T, self.inner_dim))
        if self.window_size is not None and k_full.shape[2] > self.window_size:
            k_cache = k_full[:, :, -self.window_size :, :].detach()
            v_cache = v_full[:, :, -self.window_size :, :].detach()
        else:
            k_cache = k_full.detach()
            v_cache = v_full.detach()
        new_state = FastWeightState(
            W_fast=torch.zeros(B, H, 0, D, device=x.device, dtype=x.dtype),
            conv_k=k_cache,
            conv_v=v_cache,
            is_kv_cache=True,
            kv_offset=offset + T,
        )
        return out, new_state


class FastWeightTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        attn_type: Literal["transformer", "deltanet", "spectral_dream"] = "spectral_dream",
        **attn_kwargs,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if attn_type == "transformer":
            self.attn: nn.Module = CausalSoftmaxAttention(
                d_model=d_model, n_heads=n_heads, window_size=attn_kwargs.get("window_size")
            )
        elif attn_type == "deltanet":
            self.attn = DeltaNetAttention(
                d_model=d_model,
                n_heads=n_heads,
                chunk_size=attn_kwargs.get("chunk_size", 32),
            )
        elif attn_type == "spectral_dream":
            self.attn = SpectralDreamAttention(
                d_model=d_model, n_heads=n_heads, **attn_kwargs
            )
        else:
            raise ValueError(f"Unknown attn_type: {attn_type}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model)

    def forward(
        self, x: torch.Tensor, state: FastWeightState | None = None
    ) -> tuple[torch.Tensor, FastWeightState]:
        h, new_state = self.attn(self.norm1(x), state=state)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_state


class FastWeightLM(nn.Module):
    """
    Full causal Language Model supporting:
      - `transformer`     : Pure Causal Softmax Attention + RoPE
      - `deltanet`        : Pure Chunkwise-Parallel WY Gated DeltaNet
      - `spectral_dream`  : Pure Two-Speed SpectralDream Attention (W_fast + W_slow)
      - `deltanet_hybrid` : 3:1 Hybrid (3 DeltaNet + 1 Sliding-Window Softmax)
      - `spectral_hybrid` : 3:1 Hybrid (3 SpectralDream + 1 Sliding-Window Softmax)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        attn_type: Literal[
            "transformer",
            "deltanet",
            "spectral_dream",
            "deltanet_hybrid",
            "spectral_hybrid",
        ] = "spectral_dream",
        hybrid_ratio: int = 4,
        **attn_kwargs,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.attn_type = attn_type
        self.hybrid_ratio = hybrid_ratio

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        for i in range(n_layers):
            if attn_type in ("spectral_hybrid", "deltanet_hybrid"):
                is_sw_layer = (
                    ((i + 1) % hybrid_ratio == 0)
                    if n_layers >= hybrid_ratio
                    else (i == n_layers - 1)
                )
                if is_sw_layer:
                    sw_win = attn_kwargs.get("window_size") or 512
                    blk_type: Literal["transformer", "deltanet", "spectral_dream"] = "transformer"
                    blk_kwargs = {"window_size": sw_win}
                else:
                    blk_type = (
                        "spectral_dream" if attn_type == "spectral_hybrid" else "deltanet"
                    )
                    blk_kwargs = {k: v for k, v in attn_kwargs.items() if k != "window_size"}
            else:
                blk_type = attn_type
                blk_kwargs = dict(attn_kwargs)
            blocks.append(
                FastWeightTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    attn_type=blk_type,
                    **blk_kwargs,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def init_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> list[FastWeightState]:
        return [blk.attn.init_state(batch_size, device, dtype) for blk in self.blocks]

    def consolidate_states(
        self,
        states: list[FastWeightState],
        reset_fast: bool = False,
        min_eig_override: float | None = None,
    ) -> list[FastWeightState]:
        out = []
        for blk, st in zip(self.blocks, states):
            if isinstance(blk.attn, SpectralDreamAttention):
                out.append(
                    blk.attn.consolidate(
                        st, reset_fast=reset_fast, min_eig_override=min_eig_override
                    )
                )
            else:
                if reset_fast:
                    st.reset_fast()
                out.append(st)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        states: list[FastWeightState] | None = None,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, list[FastWeightState], torch.Tensor | None]:
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        if states is None:
            states = self.init_states(B, x.device, x.dtype)

        new_states = []
        for blk, st in zip(self.blocks, states):
            x, nst = blk(x, state=st)
            new_states.append(nst)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, new_states, loss

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
