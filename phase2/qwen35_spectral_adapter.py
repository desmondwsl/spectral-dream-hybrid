"""
Phase 2: Native SpectralDream Slow-Memory (`W_slow`) Adapter for Qwen3.5 (`Qwen/Qwen3.5-2B` & `4B`).

Because Qwen3.5 is ALREADY built on a 3:1 Gated DeltaNet + Gated Attention hybrid architecture
(`Qwen3_5GatedDeltaNet`), we do NOT need expensive Stage-1 Softmax->DeltaNet distillation.
Instead, `SpectralDreamQwen35GatedDeltaNet` wraps each pretrained `Qwen3_5GatedDeltaNet` layer:

  1. Keeps 100% of Qwen3.5's pretrained Gated DeltaNet fast-weight (`W_fast`) computation intact.
  2. Adds a lightweight differentiable `salience_proj` + `alpha_slow` (initialized to `0.0`, so
     Step 0 is bit-for-bit identical to unmodified Qwen3.5!).
  3. Tracks session key covariance `C_sess = sum_t (beta_t * salience_t) k_t k_t^T`.
  4. Reads persistent `o_slow` from expandable `W_slow` experts (Top-2 centroid routing +
     subspace confidence gate) and blends `core_attn_out + alpha_slow * o_slow`.
  5. During Sleep (`consolidate()`), runs batched Marchenko-Pastur eigendecomposition,
     contradiction-gated Schur-complement PSD downdating, orthogonal handoff out of `W_fast`,
     and over-capacity expert spawning — plus `save_spectral_memory()` / `load_spectral_memory()`
     for a tiny (~10-25 MB) persistent Personal OS memory file on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_dream_moe.spectral_attention import _safe_eigh


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


@dataclass
class SpectralSlowMemoryState:
    """Persistent slow-memory state attached to a single `SpectralDreamQwen35GatedDeltaNet` layer."""

    C_sess: torch.Tensor | None = None  # [B, H_v, D_k, D_k]
    W_fast: torch.Tensor | None = None  # [B, H_v, D_k, D_v] (Qwen3.5 layout)
    W_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H_v, D_v, D_k]
    F_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H_v, D_k, D_k]
    P_slow: list[torch.Tensor] = field(default_factory=list)  # list of [B, H_v, D_k, D_k]
    centroids: list[torch.Tensor] = field(default_factory=list)  # list of [B, H_v, D_k]
    total_consolidations: int = 0
    total_dream_directions: int = 0
    total_overwrites: int = 0

    def detach_(self) -> "SpectralSlowMemoryState":
        if self.C_sess is not None:
            self.C_sess = self.C_sess.detach()
        if self.W_fast is not None:
            self.W_fast = self.W_fast.detach()
        self.W_slow = [w.detach() for w in self.W_slow]
        self.F_slow = [f.detach() for f in self.F_slow]
        self.P_slow = [p.detach() for p in self.P_slow]
        self.centroids = [c.detach() for c in self.centroids]
        return self

    def reset_session(self) -> None:
        """Wipe ephemeral session buffers (`C_sess`, `W_fast`) while keeping `W_slow` intact."""
        if self.C_sess is not None:
            self.C_sess = torch.zeros_like(self.C_sess)
        if self.W_fast is not None:
            self.W_fast = torch.zeros_like(self.W_fast)

    def clear_all(self) -> None:
        """Reset both fast session state and persistent slow memory."""
        self.C_sess = None
        self.W_fast = None
        self.W_slow = []
        self.F_slow = []
        self.P_slow = []
        self.centroids = []
        self.total_consolidations = 0
        self.total_dream_directions = 0
        self.total_overwrites = 0

    @property
    def num_slow_experts(self) -> int:
        return len(self.W_slow)


class SpectralDreamQwen35GatedDeltaNet(nn.Module):
    """
    Drop-in wrapper around `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet`
    that adds native SpectralDream persistent `W_slow` memory with zero Step-0 degradation.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        lam: float = 0.05,
        min_eig: float = 0.45,
        mp_sigma: float = 0.30,
        read_thresh: float = 0.12,
        contra_thresh: float = 0.80,
        max_experts: int = 8,
        capacity_frac: float = 0.70,
        init_alpha_slow: float = 0.0,
        slow_rank: int = 16,
    ):
        super().__init__()
        self.base = base_layer
        self.layer_idx = getattr(base_layer, "layer_idx", 0)
        self.hidden_size = int(base_layer.hidden_size)
        self.num_k_heads = int(base_layer.num_k_heads)
        self.num_v_heads = int(base_layer.num_v_heads)
        self.head_k_dim = int(base_layer.head_k_dim)
        self.head_v_dim = int(base_layer.head_v_dim)
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.slow_rank = int(slow_rank)

        self.lam = lam
        self.min_eig = min_eig
        self.mp_sigma = mp_sigma
        self.read_thresh = read_thresh
        self.contra_thresh = contra_thresh
        self.max_experts = max_experts
        self.capacity_frac = capacity_frac

        # Match device & dtype of base_layer weights
        ref_param = next(base_layer.parameters())
        dev, dt = ref_param.device, ref_param.dtype

        # Lightweight trainable SpectralDream adapter parameters (<0.1% of model params)
        # 1. Per-V-head residual slow readout scale (0.0 at init -> exact Step-0 Qwen3.5 equivalence!)
        self.alpha_slow = nn.Parameter(
            torch.full((1, 1, self.num_v_heads, 1), float(init_alpha_slow), device=dev, dtype=dt)
        )
        # 2. Learned 1-shot salience gate (amplifies high-salience tokens in C_sess)
        self.salience_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=True, device=dev, dtype=dt)
        nn.init.zeros_(self.salience_proj.weight)
        nn.init.constant_(self.salience_proj.bias, -2.0)
        # 3. Zero-init low-rank slow-readout alignment projection (value_dim -> r -> hidden_size)
        #    Aligns retrieved W_slow memories directly into Qwen3.5's residual stream while
        #    guaranteeing bit-for-bit Step-0 equivalence (slow_B = 0 at init).
        if self.slow_rank > 0:
            self.slow_A: nn.Linear | None = nn.Linear(
                self.value_dim, self.slow_rank, bias=False, device=dev, dtype=dt
            )
            self.slow_B: nn.Linear | None = nn.Linear(
                self.slow_rank, self.hidden_size, bias=False, device=dev, dtype=dt
            )
            nn.init.normal_(self.slow_A.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.slow_B.weight)
        else:
            self.slow_A = None
            self.slow_B = None

        self.memory = SpectralSlowMemoryState()
        self.collect_spectral: bool = True

    def _read_slow(
        self,
        q_norm: torch.Tensor,  # [B, T, H_v, D_k]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-2 centroid-routed slow readout matching Qwen3.5's `1/sqrt(D_k)` query scaling."""
        B, T, H, D_k = q_norm.shape
        D_v = self.head_v_dim
        if len(self.memory.W_slow) == 0:
            return (
                torch.zeros(B, T, H, D_v, device=q_norm.device, dtype=q_norm.dtype),
                torch.zeros(B, T, H, 1, device=q_norm.device, dtype=q_norm.dtype),
            )

        scale = 1.0 / (D_k ** 0.5)
        q_f = q_norm.float()
        q_scaled = q_f * scale
        E = len(self.memory.W_slow)

        if E == 1:
            W = self.memory.W_slow[0].float()  # [B, H, D_v, D_k]
            P = self.memory.P_slow[0].float()  # [B, H, D_k, D_k]
            o_slow = torch.einsum("bhdv,bthv->bthd", W, q_scaled) if False else torch.einsum("bhvk,bthk->bthv", W, q_scaled)
            Pq = torch.einsum("bhij,bthj->bthi", P, q_f)
            q_proj_sq = (q_f * Pq).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            gate = torch.clamp(
                (q_proj_sq - self.read_thresh) / max(1.0 - self.read_thresh, 1e-4),
                0.0,
                1.0,
            )
            return (gate * o_slow).to(q_norm.dtype), gate.to(q_norm.dtype)

        # Multi-expert Top-2 centroid routing
        C_stack = torch.stack(self.memory.centroids, dim=0).float()  # [E, B, H, D_k]
        sims = torch.einsum("ebhk,bthk->ebth", C_stack, q_f).abs()  # [E, B, T, H]
        top_k = min(2, E)
        top_vals, top_idx = torch.topk(sims, k=top_k, dim=0)  # [top_k, B, T, H]
        route_w = F.softmax(top_vals * 6.0, dim=0)

        W_stack = torch.stack(self.memory.W_slow, dim=0).float()  # [E, B, H, D_v, D_k]
        P_stack = torch.stack(self.memory.P_slow, dim=0).float()  # [E, B, H, D_k, D_k]
        all_o = torch.einsum("ebhvk,bthk->ebthv", W_stack, q_scaled)
        all_Pq = torch.einsum("ebhij,bthj->ebthi", P_stack, q_f)
        all_qsq = (q_f.unsqueeze(0) * all_Pq).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        all_g = torch.clamp(
            (all_qsq - self.read_thresh) / max(1.0 - self.read_thresh, 1e-4), 0.0, 1.0
        )

        idx_v = top_idx.unsqueeze(-1).expand(-1, -1, -1, -1, D_v)
        idx_1 = top_idx.unsqueeze(-1)
        sel_o = torch.gather(all_o, 0, idx_v)
        sel_g = torch.gather(all_g, 0, idx_1)
        rw = route_w.unsqueeze(-1)

        o_mix = (rw * sel_g * sel_o).sum(dim=0)
        g_mix = (rw * sel_g).sum(dim=0)
        return o_mix.to(q_norm.dtype), g_mix.to(q_norm.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any | None = None,
        cache_params: Any | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        base = self.base
        cache = cache if cache is not None else cache_params
        if attention_mask is not None:
            if attention_mask.ndim == 2 and attention_mask.shape[1] == hidden_states.shape[1]:
                hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)

        batch_size, seq_len, _ = hidden_states.shape
        has_prev = False
        conv_state = None
        recurrent_state = None
        if cache is not None:
            if hasattr(cache, "get_recurrent_state"):
                recurrent_state = cache.get_recurrent_state(base.layer_idx, state_idx=0)
                has_prev = recurrent_state is not None
            elif hasattr(cache, "has_previous_state") and cache.has_previous_state(base.layer_idx):
                has_prev = True
                conv_state = cache.layers[base.layer_idx].conv_states
                recurrent_state = cache.layers[base.layer_idx].recurrent_states

        mixed_qkv = base.in_proj_qkv(hidden_states).transpose(1, 2)
        z = base.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, base.head_v_dim)
        b = base.in_proj_b(hidden_states)
        a = base.in_proj_a(hidden_states)

        conv_fn = getattr(base, "causal_conv1d_fn", None)
        conv_upd = getattr(base, "causal_conv1d_update", None)
        if has_prev and seq_len == 1 and conv_state is not None and conv_upd is not None:
            mixed_qkv = conv_upd(
                mixed_qkv,
                conv_state,
                base.conv1d.weight.squeeze(1),
                base.conv1d.bias,
                base.activation,
            )
        else:
            if has_prev and conv_state is not None:
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            if cache is not None and hasattr(cache, "update_conv_state"):
                new_conv_state = F.pad(mixed_qkv, (base.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache.update_conv_state(new_conv_state, base.layer_idx)
            if conv_fn is not None:
                mixed_qkv = conv_fn(
                    x=mixed_qkv,
                    weight=base.conv1d.weight.squeeze(1),
                    bias=base.conv1d.bias,
                    activation=base.activation,
                    seq_idx=kwargs.get("seq_idx"),
                )
            else:
                mixed_qkv = F.silu(base.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
            if has_prev and conv_state is not None:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [base.key_dim, base.key_dim, base.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, base.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, base.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, base.head_v_dim)

        beta = b.sigmoid()
        g = -base.A_log.float().exp() * F.softplus(a.float() + base.dt_bias)
        if base.num_v_heads // base.num_k_heads > 1:
            query = query.repeat_interleave(base.num_v_heads // base.num_k_heads, dim=2)
            key = key.repeat_interleave(base.num_v_heads // base.num_k_heads, dim=2)

        chunk_fn = getattr(base, "chunk_gated_delta_rule", None)
        rec_fn = getattr(base, "recurrent_gated_delta_rule", None)
        if chunk_fn is None or rec_fn is None:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                torch_chunk_gated_delta_rule,
                torch_recurrent_gated_delta_rule,
            )

            chunk_fn = chunk_fn or torch_chunk_gated_delta_rule
            rec_fn = rec_fn or torch_recurrent_gated_delta_rule

        need_final_state = (cache is not None) or self.collect_spectral
        if has_prev and seq_len == 1:
            core_attn_out, last_recurrent_state = rec_fn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=need_final_state,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = chunk_fn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if has_prev else None,
                output_final_state=need_final_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=kwargs.get("cu_seq_lens_q"),
            )

        if cache is not None and hasattr(cache, "update_recurrent_state"):
            cache.update_recurrent_state(last_recurrent_state, base.layer_idx)

        # ---- SpectralDream Slow-Memory Integration ----
        if self.collect_spectral:
            self.memory.W_fast = last_recurrent_state
            salience = 1.0 + 3.0 * torch.sigmoid(self.salience_proj(hidden_states))  # [B, T, H_v]
            k_norm = _l2norm(key.float(), dim=-1, eps=1e-6)
            w_k = k_norm * (beta.float() * salience.float()).unsqueeze(-1)
            C_delta = torch.einsum("bthi,bthj->bhij", w_k, k_norm)  # [B, H_v, D_k, D_k]
            if (
                self.memory.C_sess is None
                or self.memory.C_sess.shape != C_delta.shape
                or self.memory.C_sess.device != C_delta.device
            ):
                self.memory.C_sess = C_delta
            else:
                self.memory.C_sess = self.memory.C_sess + C_delta

        o_slow = None
        if len(self.memory.W_slow) > 0:
            q_norm = _l2norm(query, dim=-1, eps=1e-6)
            o_slow, _ = self._read_slow(q_norm)
            core_attn_out = core_attn_out + self.alpha_slow.to(core_attn_out.dtype) * o_slow

        core_attn_out = core_attn_out.reshape(-1, base.head_v_dim)
        z = z.reshape(-1, base.head_v_dim)
        core_attn_out = base.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        out = base.out_proj(core_attn_out)
        if o_slow is not None and self.slow_A is not None and self.slow_B is not None:
            o_slow_flat = o_slow.reshape(batch_size, seq_len, self.value_dim).to(self.slow_A.weight.dtype)
            out = out + self.slow_B(self.slow_A(o_slow_flat)).to(out.dtype)
        return out

    def consolidate(
        self,
        cache_params: Any | None = None,
        reset_fast: bool = False,
        min_eig_override: float | None = None,
    ) -> dict[str, int]:
        """
        Batched Marchenko-Pastur Sleep Consolidation + Orthogonal Handoff + PSD Downdating
        directly on Qwen3.5's `W_fast` (`recurrent_state: [B, H_v, D_k, D_v]`) and `C_sess`.
        Uses a NaN-safe straight-through Rayleigh quotient so `salience_proj` receives
        end-to-end gradients during Stage-2 Sleep training while running with zero autograd
        overhead under `torch.no_grad()`.
        """
        mem = self.memory
        W_fast_kv = mem.W_fast
        if W_fast_kv is None and cache_params is not None and cache_params.has_previous_state(self.layer_idx):
            W_fast_kv = cache_params.layers[self.layer_idx].recurrent_states
        if W_fast_kv is None or mem.C_sess is None:
            if reset_fast:
                mem.reset_session()
            return {"dreams": 0, "overwrites": 0, "experts": mem.num_slow_experts}

        # Convert Qwen3.5 [B, H_v, D_k, D_v] -> [B, H_v, D_v, D_k] so W @ k = v
        W_fast = W_fast_kv.transpose(-1, -2).float()
        C_sess = mem.C_sess.float()
        B, H, D_v, D_k = W_fast.shape
        device = W_fast.device
        dtype = W_fast_kv.dtype
        eye_k = torch.eye(D_k, device=device, dtype=torch.float32)

        with torch.no_grad():
            vals, vecs = _safe_eigh(C_sess.detach())  # [B, H, D_k], [B, H, D_k, D_k]
            vals = vals.clamp(min=0.0)
        q_ratio = 1.0 / max(D_k, 1)
        mp_edge = self.mp_sigma * ((1.0 + q_ratio ** 0.5) ** 2)
        thresh = max(min_eig_override if min_eig_override is not None else self.min_eig, mp_edge)

        keep_mask = vals > thresh  # [B, H, D_k]
        n_keep = keep_mask.sum(dim=-1)  # [B, H]
        total_dreams = int(n_keep.sum().item())
        if total_dreams == 0:
            mem.C_sess = torch.zeros_like(mem.C_sess.detach())
            mem.total_consolidations += 1
            if reset_fast:
                mem.reset_session()
                if cache_params is not None and cache_params.has_previous_state(self.layer_idx):
                    cache_params.layers[self.layer_idx].recurrent_states.zero_()
                    cache_params.layers[self.layer_idx].conv_states.zero_()
            return {"dreams": 0, "overwrites": 0, "experts": mem.num_slow_experts}

        # Straight-through differentiable gate via Rayleigh quotient u^T C_sess u (NaN-free!)
        if torch.is_grad_enabled() and C_sess.requires_grad:
            eig_est = (vecs * torch.matmul(C_sess, vecs)).sum(dim=-2)  # [B, H, D_k]
            soft_gate = torch.sigmoid((eig_est - thresh) * 4.0)
            mask_f = keep_mask.to(torch.float32) + (soft_gate - soft_gate.detach())
        else:
            mask_f = keep_mask.to(torch.float32)  # [B, H, D_k]
        U_m = vecs * mask_f.unsqueeze(-2)  # [B, H, D_k, D_k]
        V_m = torch.matmul(W_fast, U_m)  # [B, H, D_v, D_k]
        # Orthogonal handoff out of W_fast so consolidated facts aren't double-counted
        Pi_m = torch.matmul(U_m, U_m.transpose(-1, -2))  # [B, H, D_k, D_k]
        W_fast_after = W_fast - torch.matmul(W_fast, Pi_m)

        # Ensure at least 1 slow expert exists
        if len(mem.W_slow) == 0:
            mem.W_slow.append(torch.zeros(B, H, D_v, D_k, device=device, dtype=dtype))
            mem.F_slow.append(torch.zeros(B, H, D_k, D_k, device=device, dtype=dtype))
            mem.P_slow.append(torch.zeros(B, H, D_k, D_k, device=device, dtype=dtype))
            mem.centroids.append(torch.zeros(B, H, D_k, device=device, dtype=dtype))

        # Check capacity of last expert -> spawn new expert if saturated
        with torch.no_grad():
            F_last = mem.F_slow[-1].detach().float()
            f_vals, _ = _safe_eigh(F_last)
            occ_max = float((f_vals > 0.25).float().mean(dim=-1).max().item())
        if occ_max >= self.capacity_frac and len(mem.W_slow) < self.max_experts:
            mem.W_slow.append(torch.zeros(B, H, D_v, D_k, device=device, dtype=dtype))
            mem.F_slow.append(torch.zeros(B, H, D_k, D_k, device=device, dtype=dtype))
            mem.P_slow.append(torch.zeros(B, H, D_k, D_k, device=device, dtype=dtype))
            mem.centroids.append(torch.zeros(B, H, D_k, device=device, dtype=dtype))

        W_s = mem.W_slow[-1].float()
        F_s = mem.F_slow[-1].float()
        P_s = mem.P_slow[-1].float()
        cent = mem.centroids[-1].float()

        # Contradiction-gated Schur-complement PSD downdating
        # Compare new dream values V_m against existing slow recall W_s @ U_m
        V_old = torch.matmul(W_s, U_m)  # [B, H, D_v, D_k]
        Pu = torch.matmul(P_s, U_m)  # [B, H, D_k, D_k]
        in_subspace = (U_m * Pu).sum(dim=-2)  # [B, H, D_k]
        cos_sim = F.cosine_similarity(V_m, V_old, dim=-2, eps=1e-6)  # [B, H, D_k]
        contra_mask = keep_mask & (in_subspace > 0.45) & (cos_sim < self.contra_thresh)
        total_overwrites = int(contra_mask.sum().item())

        if total_overwrites > 0:
            # Schur-complement PSD downdate along contradicting directions:
            # F_new = F - F U_c (U_c^T F U_c + eps I)^-1 U_c^T F  (guaranteed PSD!)
            U_c = vecs * contra_mask.to(torch.float32).unsqueeze(-2)  # [B, H, D_k, D_k]
            FU = torch.matmul(F_s, U_c)  # [B, H, D_k, D_k]
            gram = torch.matmul(U_c.transpose(-1, -2), FU) + 1e-4 * eye_k
            gram_inv_FU_T = torch.linalg.solve(gram, FU.transpose(-1, -2))
            F_s = F_s - torch.matmul(FU, gram_inv_FU_T)
            F_s = 0.5 * (F_s + F_s.transpose(-1, -2))
            # Also zero out old W_s along U_c before writing new V_m
            Pi_c = torch.matmul(U_c, U_c.transpose(-1, -2))
            W_s = W_s - torch.matmul(W_s, Pi_c)

        # Ridge-regularized Fisher consolidation:
        # W_new = (W_s F_s + V_m U_m^T) (F_s + U_m U_m^T + lam I)^-1
        B_rhs = torch.matmul(W_s, F_s) + torch.matmul(V_m, U_m.transpose(-1, -2))
        F_new = F_s + Pi_m
        A_lhs = F_new + self.lam * eye_k
        W_new = torch.linalg.solve(A_lhs.transpose(-1, -2), B_rhs.transpose(-1, -2)).transpose(-1, -2)

        # Update subspace projector P_new = F_new (F_new + lam I)^-1
        P_new = torch.linalg.solve(A_lhs, F_new)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))

        # Update expert centroid (running normalized mean of consolidated dream keys)
        u_mean = U_m.sum(dim=-1) / n_keep.clamp(min=1).unsqueeze(-1).float()  # [B, H, D_k]
        has_new = (n_keep > 0).unsqueeze(-1).float()
        cent_new = F.normalize(cent + has_new * u_mean, dim=-1, eps=1e-6)

        mem.W_slow[-1] = W_new.to(dtype)
        mem.F_slow[-1] = F_new.to(dtype)
        mem.P_slow[-1] = P_new.to(dtype)
        mem.centroids[-1] = cent_new.to(dtype)

        mem.C_sess = torch.zeros_like(mem.C_sess)
        mem.total_consolidations += 1
        mem.total_dream_directions += total_dreams
        mem.total_overwrites += total_overwrites

        if reset_fast:
            mem.W_fast = torch.zeros_like(W_fast_kv)
            if cache_params is not None and cache_params.has_previous_state(self.layer_idx):
                cache_params.layers[self.layer_idx].recurrent_states.zero_()
                cache_params.layers[self.layer_idx].conv_states.zero_()
        else:
            W_fast_kv_after = W_fast_after.transpose(-1, -2).to(dtype)
            mem.W_fast = W_fast_kv_after
            if cache_params is not None and cache_params.has_previous_state(self.layer_idx):
                cache_params.layers[self.layer_idx].recurrent_states.copy_(W_fast_kv_after)

        return {
            "dreams": total_dreams,
            "overwrites": total_overwrites,
            "experts": mem.num_slow_experts,
        }


def iter_spectral_layers(model: nn.Module) -> list[SpectralDreamQwen35GatedDeltaNet]:
    return [m for m in model.modules() if isinstance(m, SpectralDreamQwen35GatedDeltaNet)]


def attach_spectral_dream_to_qwen35(
    model: nn.Module,
    lam: float = 0.05,
    min_eig: float = 0.45,
    mp_sigma: float = 0.30,
    read_thresh: float = 0.12,
    contra_thresh: float = 0.80,
    max_experts: int = 8,
    init_alpha_slow: float = 0.0,
    slow_rank: int = 16,
    freeze_base: bool = False,
) -> list[SpectralDreamQwen35GatedDeltaNet]:
    """
    Walk a Qwen3.5 model (either `Qwen3_5ForCausalLM` or `Qwen3_5ForConditionalGeneration`)
    and wrap every `linear_attn` (`Qwen3_5GatedDeltaNet`) module in-place with
    `SpectralDreamQwen35GatedDeltaNet`.
    """
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    wrapped: list[SpectralDreamQwen35GatedDeltaNet] = []
    for module in model.modules():
        if hasattr(module, "linear_attn") and not isinstance(
            module.linear_attn, SpectralDreamQwen35GatedDeltaNet
        ):
            spec = SpectralDreamQwen35GatedDeltaNet(
                module.linear_attn,
                lam=lam,
                min_eig=min_eig,
                mp_sigma=mp_sigma,
                read_thresh=read_thresh,
                contra_thresh=contra_thresh,
                max_experts=max_experts,
                init_alpha_slow=init_alpha_slow,
                slow_rank=slow_rank,
            )
            module.linear_attn = spec
            wrapped.append(spec)
    return wrapped


def consolidate_qwen35_memory(
    model: nn.Module,
    cache_params: Any | None = None,
    reset_fast: bool = False,
    min_eig_override: float | None = None,
) -> dict[str, int]:
    """Consolidate all SpectralDream GatedDeltaNet layers in a Qwen3.5 model (Sleep Cycle)."""
    tot_dreams = 0
    tot_overwrites = 0
    max_exp = 0
    layers = iter_spectral_layers(model)
    for layer in layers:
        stats = layer.consolidate(
            cache_params=cache_params,
            reset_fast=reset_fast,
            min_eig_override=min_eig_override,
        )
        tot_dreams += stats["dreams"]
        tot_overwrites += stats["overwrites"]
        max_exp = max(max_exp, stats["experts"])
    return {
        "layers": len(layers),
        "dreams": tot_dreams,
        "overwrites": tot_overwrites,
        "max_experts": max_exp,
    }


def reset_qwen35_session(model: nn.Module, clear_slow: bool = False) -> None:
    """Wipe fast session buffers (or all memory if `clear_slow=True`) across all wrapped layers."""
    for layer in iter_spectral_layers(model):
        if clear_slow:
            layer.memory.clear_all()
        else:
            layer.memory.reset_session()


def save_spectral_memory(model: nn.Module, path: str) -> dict[str, Any]:
    """Save persistent `W_slow` memory + adapter weights to a compact `.pt` file on disk."""
    layers = iter_spectral_layers(model)
    payload: dict[str, Any] = {
        "num_layers": len(layers),
        "adapter_params": {},
        "slow_memory": {},
        "lora_params": save_lora_weights(model),
    }
    for i, layer in enumerate(layers):
        ap_entry: dict[str, Any] = {
            "alpha_slow": layer.alpha_slow.detach().cpu(),
            "salience_proj": {k: v.detach().cpu() for k, v in layer.salience_proj.state_dict().items()},
        }
        if layer.slow_A is not None and layer.slow_B is not None:
            ap_entry["slow_A"] = layer.slow_A.weight.detach().cpu()
            ap_entry["slow_B"] = layer.slow_B.weight.detach().cpu()
        payload["adapter_params"][i] = ap_entry
        mem = layer.memory
        payload["slow_memory"][i] = {
            "W_slow": [t.detach().cpu() for t in mem.W_slow],
            "F_slow": [t.detach().cpu() for t in mem.F_slow],
            "P_slow": [t.detach().cpu() for t in mem.P_slow],
            "centroids": [t.detach().cpu() for t in mem.centroids],
            "total_consolidations": mem.total_consolidations,
            "total_dream_directions": mem.total_dream_directions,
            "total_overwrites": mem.total_overwrites,
        }
    torch.save(payload, path)
    return {"path": path, "layers": len(layers)}


def load_spectral_memory(model: nn.Module, path: str, map_location: str | torch.device = "cpu") -> int:
    """Restore persistent `W_slow` memory + adapter weights from disk into a wrapped Qwen3.5 model."""
    payload = torch.load(path, map_location=map_location)
    layers = iter_spectral_layers(model)
    loaded = 0
    for i, layer in enumerate(layers):
        if i not in payload["slow_memory"]:
            continue
        ref = layer.alpha_slow
        dev, dt = ref.device, ref.dtype
        ap = payload["adapter_params"][i]
        with torch.no_grad():
            layer.alpha_slow.copy_(ap["alpha_slow"].to(device=dev, dtype=dt))
            layer.salience_proj.load_state_dict(
                {k: v.to(device=dev, dtype=dt) for k, v in ap["salience_proj"].items()}
            )
            if "slow_A" in ap and layer.slow_A is not None and layer.slow_B is not None:
                layer.slow_A.weight.copy_(ap["slow_A"].to(device=dev, dtype=dt))
                layer.slow_B.weight.copy_(ap["slow_B"].to(device=dev, dtype=dt))
        sm = payload["slow_memory"][i]
        layer.memory.W_slow = [t.to(device=dev, dtype=dt) for t in sm["W_slow"]]
        layer.memory.F_slow = [t.to(device=dev, dtype=dt) for t in sm["F_slow"]]
        layer.memory.P_slow = [t.to(device=dev, dtype=dt) for t in sm["P_slow"]]
        layer.memory.centroids = [t.to(device=dev, dtype=dt) for t in sm["centroids"]]
        layer.memory.total_consolidations = int(sm["total_consolidations"])
        layer.memory.total_dream_directions = int(sm["total_dream_directions"])
        layer.memory.total_overwrites = int(sm["total_overwrites"])
        loaded += 1
    if "lora_params" in payload and payload["lora_params"]:
        load_lora_weights(model, payload["lora_params"], map_location=map_location)
    return loaded


def get_layer_slow_diagnostics(model: nn.Module) -> list[dict[str, float]]:
    """Per-layer `|alpha_slow|` and `||slow_B||_F` diagnostic to identify active vs. prunable layers."""
    diags = []
    for idx, layer in enumerate(iter_spectral_layers(model)):
        entry = {
            "spectral_idx": idx,
            "layer_idx": int(layer.layer_idx),
            "abs_alpha_slow_mean": round(float(layer.alpha_slow.detach().abs().mean().item()), 5),
            "abs_alpha_slow_max": round(float(layer.alpha_slow.detach().abs().max().item()), 5),
            "slow_B_norm": (
                round(float(layer.slow_B.weight.detach().float().norm().item()), 5)
                if layer.slow_B is not None
                else 0.0
            ),
        }
        diags.append(entry)
    return diags


class LoRALinear(nn.Module):
    """Zero-init lightweight LoRA wrapper (`B = 0` at init -> exact Step-0 equivalence)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / max(int(rank), 1)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=dev, dtype=dt)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=dev, dtype=dt)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_B(self.lora_A(x))


def attach_lora_to_qwen35(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> list[str]:
    """
    Attach zero-init LoRA to output projections of BOTH the 24 Gated DeltaNet layers
    (`linear_attn.base.out_proj`) AND the 8 Softmax Attention layers (`self_attn.o_proj`)
    so Softmax layers learn to cooperate with `W_slow` instead of overriding it.
    """
    if rank <= 0:
        return []
    attached: list[str] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, SpectralDreamQwen35GatedDeltaNet):
            if isinstance(mod.base.out_proj, nn.Linear):
                mod.base.out_proj = LoRALinear(mod.base.out_proj, rank=rank, alpha=alpha)
                attached.append(f"{name}.base.out_proj")
        elif hasattr(mod, "o_proj") and isinstance(mod.o_proj, nn.Linear) and "self_attn" in name:
            mod.o_proj = LoRALinear(mod.o_proj, rank=rank, alpha=alpha)
            attached.append(f"{name}.o_proj")
    return attached


def save_lora_weights(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            out[name] = {
                "lora_A": mod.lora_A.weight.detach().cpu(),
                "lora_B": mod.lora_B.weight.detach().cpu(),
            }
    return out


def load_lora_weights(
    model: nn.Module, lora_dict: dict[str, dict[str, torch.Tensor]], map_location: str | torch.device = "cpu"
) -> int:
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear) and name in lora_dict:
            dev, dt = mod.lora_A.weight.device, mod.lora_A.weight.dtype
            with torch.no_grad():
                mod.lora_A.weight.copy_(lora_dict[name]["lora_A"].to(device=dev, dtype=dt))
                mod.lora_B.weight.copy_(lora_dict[name]["lora_B"].to(device=dev, dtype=dt))
            loaded += 1
    return loaded
