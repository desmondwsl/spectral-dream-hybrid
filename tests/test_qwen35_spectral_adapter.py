"""
Unit & Stress Tests for `phase2/qwen35_spectral_adapter.py` (`Qwen/Qwen3.5-2B` & `4B`).

Verifies all 6 core invariants on both symmetric (`2B`: H_k == H_v) and asymmetric
(`4B`: H_v == 2 * H_k) Qwen3_5GatedDeltaNet geometries:
  1. Step-0 bit-for-bit exactness (`alpha_slow = 0.0` -> `0.00e+00` diff vs base Qwen3.5)
  2. Marchenko-Pastur cross-session `W_slow` recall with `W_fast = 0` & noise rejection
  3. Orthogonal handoff (`reset_fast=False`) without double-counting
  4. PSD Schur-complement contradiction downdating (clean overwrite, intact siblings)
  5. Stage-2 Sleep end-to-end gradient flow into BOTH `alpha_slow` and `salience_proj`
  6. Persistent `save_spectral_memory()` / `load_spectral_memory()` disk round-trip
"""

from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase2.qwen35_spectral_adapter import (
    SpectralDreamQwen35GatedDeltaNet,
    _l2norm,
    attach_spectral_dream_to_qwen35,
    consolidate_qwen35_memory,
    load_spectral_memory,
    reset_qwen35_session,
    save_spectral_memory,
)


def _mock_torch_recurrent_gdn(
    query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs
):
    """Exact mirror of `transformers.models.qwen3_5.modeling_qwen3_5.torch_recurrent_gated_delta_rule`."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    B, H, T, D_k = key.shape
    D_v = value.shape[-1]
    query = query * (1.0 / (D_k ** 0.5))

    out = torch.zeros(B, H, T, D_v, dtype=value.dtype, device=value.device)
    state = (
        torch.zeros(B, H, D_k, D_v, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for t in range(T):
        q_t, k_t, v_t = query[:, :, t], key[:, :, t], value[:, :, t]
        g_t = g[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, t].unsqueeze(-1)
        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    if not output_final_state:
        state = None
    return out.transpose(1, 2).contiguous().to(initial_dtype), state


class _MockRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight * F.silu(gate)


class _MockQwen35GatedDeltaNet(nn.Module):
    """Exact structural & API mirror of `Qwen3_5GatedDeltaNet` for fast offline unit tests."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_k_heads: int = 4,
        num_v_heads: int = 8,
        head_k_dim: int = 16,
        head_v_dim: int = 16,
        conv_kernel_size: int = 4,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = head_k_dim * num_k_heads
        self.value_dim = head_v_dim * num_v_heads
        self.conv_kernel_size = conv_kernel_size
        self.layer_idx = layer_idx
        self.activation = "silu"

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(num_v_heads).uniform_(0.1, 2.0)))
        self.norm = _MockRMSNormGated(head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)

        self.causal_conv1d_fn = None
        self.causal_conv1d_update = None
        self.chunk_gated_delta_rule = _mock_torch_recurrent_gdn
        self.recurrent_gated_delta_rule = _mock_torch_recurrent_gdn

    def forward(self, hidden_states: torch.Tensor, cache_params=None, attention_mask=None, **kwargs):
        B, T, _ = hidden_states.shape
        mixed = F.silu(self.conv1d(self.in_proj_qkv(hidden_states).transpose(1, 2))[:, :, :T]).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, -1, self.head_k_dim)
        k = k.reshape(B, T, -1, self.head_k_dim)
        v = v.reshape(B, T, -1, self.head_v_dim)
        if self.num_v_heads // self.num_k_heads > 1:
            q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        out, _ = self.chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
        )
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, T, -1)
        return self.out_proj(out)


class _MockQwen35Model(nn.Module):
    def __init__(self, num_k_heads: int = 4, num_v_heads: int = 8):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "linear_attn": _MockQwen35GatedDeltaNet(
                            hidden_size=64,
                            num_k_heads=num_k_heads,
                            num_v_heads=num_v_heads,
                            head_k_dim=16,
                            head_v_dim=16,
                            layer_idx=i,
                        )
                    }
                )
                for i in range(2)
            ]
        )
        # Expose `.linear_attn` attribute directly like `Qwen3_5DecoderLayer`
        for blk in self.layers:
            blk.linear_attn = blk["linear_attn"]  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            x = x + blk.linear_attn(x)
        return x


def test_step0_bit_exactness_2b_and_4b():
    """With init_alpha_slow=0.0, wrapped Qwen3.5 matches base Qwen3.5 to 0.00e+00 (2B & 4B layouts)."""
    torch.manual_seed(7)
    for label, hk, hv in [("Qwen3.5-2B (symmetric)", 4, 4), ("Qwen3.5-4B (asymmetric 2:1)", 4, 8)]:
        base = _MockQwen35GatedDeltaNet(num_k_heads=hk, num_v_heads=hv)
        x = torch.randn(2, 24, 64)
        with torch.no_grad():
            y_base = base(x)

        wrapped = SpectralDreamQwen35GatedDeltaNet(base, init_alpha_slow=0.0, min_eig=0.1)
        with torch.no_grad():
            y_wrap_pre = wrapped(x)
            wrapped.consolidate(reset_fast=True)
            y_wrap_post = wrapped(x)

        diff_pre = (y_base - y_wrap_pre).abs().max().item()
        diff_post = (y_base - y_wrap_post).abs().max().item()
        assert diff_pre == 0.0, f"{label} pre-sleep diff={diff_pre}"
        assert diff_post == 0.0, f"{label} post-sleep diff={diff_post}"
        print(f"[PASS] Step-0 exactness [{label}]: pre={diff_pre:.2e}, post={diff_post:.2e}")


def test_cross_session_wslow_recall_handoff_and_psd_overwrite():
    """Verify Marchenko-Pastur consolidation, W_fast=0 recall, orthogonal handoff, and PSD overwrite."""
    torch.manual_seed(42)
    D = 16
    base = _MockQwen35GatedDeltaNet(hidden_size=64, num_k_heads=2, num_v_heads=4, head_k_dim=D, head_v_dim=D)
    spec = SpectralDreamQwen35GatedDeltaNet(
        base, lam=0.05, min_eig=1.1, mp_sigma=0.4, contra_thresh=0.80, init_alpha_slow=1.0
    )

    Q, _ = torch.linalg.qr(torch.randn(D, D))
    V, _ = torch.linalg.qr(torch.randn(D, D))
    k_a, v_a1, v_a2 = Q[:, 0], V[:, 0], V[:, 1]
    k_sib, v_sib = Q[:, 2], V[:, 2]
    k_local, v_local = Q[:, 3], V[:, 3]
    k_noise = Q[:, 4]

    # Build synthetic Qwen3.5 [B=1, H=4, D_k, D_v] W_fast & C_sess
    W_fast = torch.zeros(1, 4, D, D)
    C_sess = torch.zeros(1, 4, D, D)
    for h in range(4):
        # Persistent facts (k_a -> v_a1, k_sib -> v_sib) repeated 5x
        W_fast[0, h] = (
            torch.outer(k_a, v_a1) + torch.outer(k_sib, v_sib) + torch.outer(k_local, v_local)
        )
        C_sess[0, h] = 5.0 * torch.outer(k_a, k_a) + 5.0 * torch.outer(k_sib, k_sib) + 0.3 * torch.outer(k_local, k_local)

    spec.memory.W_fast = W_fast.clone()
    spec.memory.C_sess = C_sess.clone()

    # 1. Consolidate with reset_fast=False -> test orthogonal handoff
    stats1 = spec.consolidate(reset_fast=False)
    assert stats1["dreams"] == 8  # 2 persistent dirs * 4 heads
    # k_a projected out of W_fast, k_local still intact in W_fast!
    fast_a_norm = (spec.memory.W_fast[0, 0].T @ k_a).norm().item()
    fast_local_cos = F.cosine_similarity(spec.memory.W_fast[0, 0].T @ k_local, v_local, dim=0).item()
    assert fast_a_norm < 1e-5, f"Orthogonal handoff failed: {fast_a_norm}"
    assert fast_local_cos > 0.99, f"Local fact damaged: {fast_local_cos}"

    # 2. Wipe W_fast = 0 and verify cross-session W_slow recall + noise rejection
    spec.memory.reset_session()
    assert spec.memory.W_fast.abs().max().item() == 0.0
    o_a, g_a = spec._read_slow(k_a.view(1, 1, 1, D).expand(1, 1, 4, D))
    o_sib, _ = spec._read_slow(k_sib.view(1, 1, 1, D).expand(1, 1, 4, D))
    _, g_noise = spec._read_slow(k_noise.view(1, 1, 1, D).expand(1, 1, 4, D))
    cos_a = F.cosine_similarity(o_a[0, 0, 0], v_a1, dim=0).item()
    cos_sib = F.cosine_similarity(o_sib[0, 0, 0], v_sib, dim=0).item()
    assert cos_a > 0.98 and g_a[0, 0, 0].item() > 0.90
    assert cos_sib > 0.98
    assert g_noise[0, 0, 0].item() == 0.0

    # 3. PSD Contradiction Downdate: overwrite k_a -> v_a2 while leaving k_sib untouched!
    W_fast2 = torch.zeros(1, 4, D, D)
    C_sess2 = torch.zeros(1, 4, D, D)
    for h in range(4):
        W_fast2[0, h] = torch.outer(k_a, v_a2)
        C_sess2[0, h] = 5.0 * torch.outer(k_a, k_a)
    spec.memory.W_fast = W_fast2
    spec.memory.C_sess = C_sess2
    stats2 = spec.consolidate(reset_fast=True)
    assert stats2["overwrites"] == 4  # 1 overwritten dir * 4 heads

    o_a_new, _ = spec._read_slow(k_a.view(1, 1, 1, D).expand(1, 1, 4, D))
    o_sib_after, _ = spec._read_slow(k_sib.view(1, 1, 1, D).expand(1, 1, 4, D))
    cos_new = F.cosine_similarity(o_a_new[0, 0, 0], v_a2, dim=0).item()
    cos_old = abs(F.cosine_similarity(o_a_new[0, 0, 0], v_a1, dim=0).item())
    cos_sib_after = F.cosine_similarity(o_sib_after[0, 0, 0], v_sib, dim=0).item()
    f_min_eig = torch.linalg.eigvalsh(spec.memory.F_slow[0][0, 0]).min().item()
    assert cos_new > 0.98 and cos_old < 0.05 and cos_sib_after > 0.98 and f_min_eig > -1e-5
    print(
        f"[PASS] Cross-session W_slow + handoff + PSD overwrite: "
        f"recall={cos_a:.3f}, noise_gate={g_noise[0,0,0].item():.3f}, "
        f"upd_new={cos_new:.3f}, upd_old={cos_old:.3f}, sib={cos_sib_after:.3f}, F_min_eig={f_min_eig:.2e}"
    )


def test_stage2_sleep_gradient_flow_and_disk_persistence():
    """Verify gradients reach BOTH alpha_slow & salience_proj (base frozen) + disk save/load exactness."""
    torch.manual_seed(99)
    model = _MockQwen35Model(num_k_heads=4, num_v_heads=8)
    wrapped = attach_spectral_dream_to_qwen35(
        model, min_eig=0.1, mp_sigma=0.1, init_alpha_slow=0.2, freeze_base=True
    )
    assert len(wrapped) == 2

    # Segment 1 -> Sleep Consolidate (W_fast = 0) -> Segment 2 -> Backward
    x1 = torch.randn(2, 20, 64)
    x2 = torch.randn(2, 20, 64)
    _ = model(x1)
    stats = consolidate_qwen35_memory(model, reset_fast=True)
    assert stats["dreams"] > 0, f"Expected consolidated dreams, got {stats}"
    y2 = model(x2)
    loss = y2.pow(2).mean()
    loss.backward()

    for idx, layer in enumerate(wrapped):
        assert layer.alpha_slow.grad is not None and torch.isfinite(layer.alpha_slow.grad).all()
        assert layer.alpha_slow.grad.abs().sum().item() > 0, f"Zero alpha_slow grad at layer {idx}"
        assert layer.salience_proj.weight.grad is not None and torch.isfinite(layer.salience_proj.weight.grad).all()
        assert layer.salience_proj.weight.grad.abs().sum().item() > 0, f"Zero salience_proj grad at layer {idx}"
        assert layer.slow_B is not None and layer.slow_B.weight.grad is not None
        assert layer.slow_B.weight.grad.abs().sum().item() > 0, f"Zero slow_B grad at layer {idx}"
        # Base weights must remain frozen
        assert layer.base.in_proj_qkv.weight.grad is None

    # Save persistent W_slow + adapter to disk, clear memory, reload, and verify exact match!
    model.eval()
    with torch.no_grad():
        y_before = model(x2)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "personal_wslow.pt")
            save_spectral_memory(model, p)
            reset_qwen35_session(model, clear_slow=True)
            assert wrapped[0].memory.num_slow_experts == 0
            n_loaded = load_spectral_memory(model, p)
            assert n_loaded == 2
            y_after = model(x2)
    diff = (y_before - y_after).abs().max().item()
    assert diff == 0.0, f"Disk round-trip mismatch: {diff}"
    print(
        f"[PASS] Stage-2 Sleep grads (alpha_slow + salience_proj, base frozen) & "
        f"disk persistence: dreams={stats['dreams']}, reload_diff={diff:.2e}"
    )


if __name__ == "__main__":
    test_step0_bit_exactness_2b_and_4b()
    test_cross_session_wslow_recall_handoff_and_psd_overwrite()
    test_stage2_sleep_gradient_flow_and_disk_persistence()
    print("\nALL QWEN3.5 SPECTRAL DREAM ADAPTER TESTS PASSED!")
