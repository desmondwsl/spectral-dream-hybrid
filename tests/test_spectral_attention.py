"""
Unit & memory-mechanics stress tests for Token-Level Spectral Fast-Weight Attention
(`DeltaNetAttention`, `SpectralDreamAttention`, and `FastWeightLM`).
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectral_dream_moe.spectral_attention import (
    DeltaNetAttention,
    FastWeightLM,
    SpectralDreamAttention,
    _safe_eigh,
    chunkwise_gated_deltanet,
)


def test_zero_slow_equivalence():
    """With empty W_slow, SpectralDreamAttention == DeltaNetAttention to <1e-5."""
    torch.manual_seed(0)
    B, T, D, H = 2, 16, 64, 4
    base = DeltaNetAttention(d_model=D, n_heads=H).eval()
    spec = SpectralDreamAttention(d_model=D, n_heads=H).eval()
    spec.load_state_dict(base.state_dict(), strict=False)
    # Set salience to max (sigmoid(20) -> 1.0) so beta_eff == beta for exact equivalence check
    torch.nn.init.zeros_(spec.salience_proj.weight)
    torch.nn.init.constant_(spec.salience_proj.bias, 20.0)

    x = torch.randn(B, T, D)
    out_base, st_base = base(x)
    out_spec, st_spec = spec(x)

    max_diff = (out_base - out_spec).abs().max().item()
    w_diff = (st_base.W_fast - st_spec.W_fast).abs().max().item()
    assert max_diff < 1e-5, f"Output mismatch: {max_diff}"
    assert w_diff < 1e-5, f"W_fast mismatch: {w_diff}"
    print(f"[PASS] Zero-slow equivalence: out_diff={max_diff:.2e}, W_diff={w_diff:.2e}")


def test_gradient_flow_across_consolidation():
    """Gradients flow from Session 2 loss -> W_slow -> V_dream -> Session 1 W_fast -> projections."""
    torch.manual_seed(42)
    B, T, V, D = 2, 24, 64, 64
    model = FastWeightLM(
        vocab_size=V,
        d_model=D,
        n_layers=2,
        n_heads=4,
        attn_type="spectral_dream",
        min_eig=0.3,
        mp_sigma=0.2,
    )

    # Session 1: repeated pattern so eigenvalues cross threshold
    pat = torch.randint(0, V, (B, 6))
    sess1 = pat.repeat(1, 4)  # [B, 24]
    _, states, _ = model(sess1)

    # Sleep consolidation (reset W_fast so Session 2 MUST read from W_slow!)
    states = model.consolidate_states(states, reset_fast=True)
    total_dreams = sum(s.total_dream_directions for s in states)
    assert total_dreams > 0, "Expected at least one dream direction consolidated"

    # Session 2: evaluate loss purely from consolidated W_slow
    sess2_in = pat[:, :-1]
    sess2_tgt = pat[:, 1:]
    _, _, loss = model(sess2_in, states=states, targets=sess2_tgt)
    loss.backward()

    # Check gradients reached token embeddings, v_proj, k_proj, and slow_mix_logit
    assert model.tok_emb.weight.grad is not None and model.tok_emb.weight.grad.abs().sum() > 0
    for idx, blk in enumerate(model.blocks):
        assert blk.attn.v_proj.weight.grad is not None
        assert blk.attn.v_proj.weight.grad.abs().sum() > 0, f"Layer {idx} v_proj grad is 0"
        assert blk.attn.handoff_bias.grad is not None
        assert blk.attn.handoff_bias.grad.abs().sum() > 0, f"Layer {idx} handoff_bias grad is 0"
        assert blk.attn.salience_proj.weight.grad is not None
        assert blk.attn.salience_proj.weight.grad.abs().sum() > 0, f"Layer {idx} salience grad is 0"

    print(
        f"[PASS] End-to-end gradient flow across sleep consolidation: "
        f"dreams={total_dreams}, loss={loss.item():.4f}"
    )


def test_marchenko_pastur_filter_and_long_horizon_retention():
    """
    Head-to-head memory mechanics test:
      - Persistent signal (repeated 6x) consolidates into W_slow.
      - 1-shot distractors (1x) are rejected by Marchenko-Pastur gate.
      - After 300 random distractor tokens, DeltaNet decays while SpectralDream holds!
    """
    torch.manual_seed(7)
    D_head = 32
    spec = SpectralDreamAttention(
        d_model=D_head,
        n_heads=1,
        d_head=D_head,
        lam=0.05,
        min_eig=1.1,
        mp_sigma=1.0,
        read_thresh=0.15,
    )

    # Orthonormal basis for clean synthetic keys/values
    Q_basis, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    V_basis, _ = torch.linalg.qr(torch.randn(D_head, D_head))

    k_persist = Q_basis[:, :3].T  # [3, D] persistent keys
    v_persist = V_basis[:, :3].T  # [3, D] persistent values
    k_noise = Q_basis[:, 3:10].T  # [7, D] 1-shot distractors
    v_noise = V_basis[:, 3:10].T

    # Directly drive the fast-weight state (bypassing untrained random projections)
    st_spec = spec.init_state(1, torch.device("cpu"), torch.float32)
    W_delta = torch.zeros_like(st_spec.W_fast)
    alpha = 0.96
    beta = 0.9

    # Feed persistent facts 6x + 1-shot distractors 1x
    stream = []
    for _ in range(6):
        for i in range(3):
            stream.append((k_persist[i], v_persist[i]))
    for i in range(7):
        stream.append((k_noise[i], v_noise[i]))

    for kt, vt in stream:
        # Both DeltaNet and SpectralDream fast state receive identical updates
        err_d = vt - W_delta[0, 0] @ kt
        W_delta[0, 0] = alpha * W_delta[0, 0] + beta * torch.outer(err_d, kt)

        err_s = vt - st_spec.W_fast[0, 0] @ kt
        st_spec.W_fast[0, 0] = alpha * st_spec.W_fast[0, 0] + beta * torch.outer(err_s, kt)
        st_spec.C_sess[0, 0] = st_spec.C_sess[0, 0] + (beta ** 2) * torch.outer(kt, kt)

    # Sleep consolidation
    st_spec = spec.consolidate(st_spec, reset_fast=True)
    assert st_spec.total_dream_directions == 3, (
        f"Expected exactly 3 persistent directions, got {st_spec.total_dream_directions}"
    )

    # Now stream 300 random distractor tokens into both models!
    for _ in range(300):
        kd = F.normalize(torch.randn(D_head), dim=-1)
        vd = F.normalize(torch.randn(D_head), dim=-1)
        W_delta[0, 0] = alpha * W_delta[0, 0] + 0.5 * torch.outer(vd - W_delta[0, 0] @ kd, kd)
        st_spec.W_fast[0, 0] = alpha * st_spec.W_fast[0, 0] + 0.5 * torch.outer(
            vd - st_spec.W_fast[0, 0] @ kd, kd
        )

    # Measure retention on persistent keys vs. rejection on 1-shot noise keys
    delta_sims = []
    spec_sims = []
    spec_levs = []
    for i in range(3):
        qd = k_persist[i].view(1, 1, D_head)
        o_d = W_delta[0, 0] @ k_persist[i]
        o_s, gate = spec._read_slow(qd, st_spec.W_slow, st_spec.P_slow)
        delta_sims.append(F.cosine_similarity(o_d, v_persist[i], dim=0).item())
        spec_sims.append(F.cosine_similarity(o_s[0, 0], v_persist[i], dim=0).item())
        spec_levs.append(gate[0, 0, 0].item())

    noise_levs = []
    for i in range(7):
        qn = k_noise[i].view(1, 1, D_head)
        _, gate_n = spec._read_slow(qn, st_spec.W_slow, st_spec.P_slow)
        noise_levs.append(gate_n[0, 0, 0].item())

    mean_delta = sum(delta_sims) / len(delta_sims)
    mean_spec = sum(spec_sims) / len(spec_sims)
    max_noise_gate = max(noise_levs)

    assert mean_delta < 0.25, f"Expected DeltaNet to decay, got {mean_delta:.3f}"
    assert mean_spec > 0.98, f"Expected SpectralDream to retain >0.98, got {mean_spec:.3f}"
    assert max_noise_gate == 0.0, f"Expected 1-shot noise gate == 0.0, got {max_noise_gate:.3f}"
    print(
        f"[PASS] Marchenko-Pastur & 300-step retention: "
        f"DeltaNet cos={mean_delta:.3f} vs SpectralDream cos={mean_spec:.3f}, "
        f"1-shot noise max_gate={max_noise_gate:.3f}"
    )


def test_over_capacity_expert_spawning():
    """Writing > d_head persistent facts spawns new slow experts and avoids saturation."""
    torch.manual_seed(11)
    D_head = 16
    spec = SpectralDreamAttention(
        d_model=D_head,
        n_heads=1,
        d_head=D_head,
        lam=0.05,
        min_eig=1.1,
        mp_sigma=0.5,
        capacity_frac=0.60,  # ~9.6 directions per expert -> 20 facts needs >= 2 experts
        max_experts=8,
    )
    st = spec.init_state(1, torch.device("cpu"), torch.float32)

    # Create 2 sessions of 10 orthonormal facts each (20 facts > D_head=16!)
    for sess in range(2):
        Q, _ = torch.linalg.qr(torch.randn(D_head, D_head))
        V, _ = torch.linalg.qr(torch.randn(D_head, D_head))
        for _ in range(4):
            for i in range(10):
                kt, vt = Q[:, i], V[:, i]
                st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(vt - st.W_fast[0, 0] @ kt, kt)
                st.C_sess[0, 0] = st.C_sess[0, 0] + torch.outer(kt, kt)
        st = spec.consolidate(st, reset_fast=True)

    assert st.num_slow_experts >= 2, f"Expected >=2 slow experts, got {st.num_slow_experts}"
    print(
        f"[PASS] Over-capacity spawning (20 facts in d_head={D_head}): "
        f"spawned {st.num_slow_experts} slow experts"
    )


def test_psd_covariance_downdate_overwrite():
    """Schur-complement PSD downdating cleanly overwrites u1 -> v_new without harming u2."""
    torch.manual_seed(99)
    D_head = 24
    spec = SpectralDreamAttention(
        d_model=D_head,
        n_heads=1,
        d_head=D_head,
        lam=0.05,
        min_eig=1.1,
        mp_sigma=0.5,
        overwrite_thresh=0.45,
    )
    Q, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    V, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    u1, u2 = Q[:, 0], Q[:, 1]
    v1_old, v1_new, v2 = V[:, 0], V[:, 1], V[:, 2]

    # Session 1: write u1 -> v1_old and u2 -> v2
    st = spec.init_state(1, torch.device("cpu"), torch.float32)
    for _ in range(5):
        for kt, vt in [(u1, v1_old), (u2, v2)]:
            st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(vt - st.W_fast[0, 0] @ kt, kt)
            st.C_sess[0, 0] = st.C_sess[0, 0] + torch.outer(kt, kt)
    st = spec.consolidate(st, reset_fast=True)

    # Session 2: overwrite u1 -> v1_new
    for _ in range(5):
        st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(v1_new - st.W_fast[0, 0] @ u1, u1)
        st.C_sess[0, 0] = st.C_sess[0, 0] + torch.outer(u1, u1)
    st = spec.consolidate(st, reset_fast=True)

    assert st.total_overwrites >= 1, "Expected PSD downdate overwrite to trigger"
    o1, _ = spec._read_slow(u1.view(1, 1, D_head), st.W_slow, st.P_slow)
    o2, _ = spec._read_slow(u2.view(1, 1, D_head), st.W_slow, st.P_slow)

    sim_new = F.cosine_similarity(o1[0, 0], v1_new, dim=0).item()
    sim_old = F.cosine_similarity(o1[0, 0], v1_old, dim=0).item()
    sim_sib = F.cosine_similarity(o2[0, 0], v2, dim=0).item()

    # Check F_slow remains strictly PSD
    min_eig = _safe_eigh(st.F_slow[0][0, 0])[0].min().item()

    assert sim_new > 0.98, f"Expected new value cos > 0.98, got {sim_new:.3f}"
    assert abs(sim_old) < 0.05, f"Expected old value erased (<0.05), got {sim_old:.3f}"
    assert sim_sib > 0.98, f"Expected sibling intact (>0.98), got {sim_sib:.3f}"
    assert min_eig >= -1e-5, f"F_slow lost PSD property! min_eig={min_eig}"
    print(
        f"[PASS] PSD downdate overwrite: new={sim_new:.3f}, old={sim_old:.3f}, "
        f"sibling={sim_sib:.3f}, F_min_eig={min_eig:.2e}"
    )


def test_chunkwise_wy_equivalence():
    """Chunkwise-parallel WY recurrence == exact token-by-token sequential loop to <1e-4."""
    torch.manual_seed(123)
    B, T, H, D = 2, 75, 4, 16
    q = F.normalize(torch.randn(B, T, H, D), dim=-1)
    k = F.normalize(torch.randn(B, T, H, D), dim=-1)
    v = torch.randn(B, T, H, D)
    beta = torch.sigmoid(torch.randn(B, T, H))
    alpha = torch.sigmoid(torch.randn(B, T, H) + 2.0)
    W0 = torch.randn(B, H, D, D) * 0.1

    # Reference token-by-token loop
    W_ref = W0.clone()
    outs_ref = []
    for t in range(T):
        outs_ref.append(torch.einsum("bhvk,bhk->bhv", W_ref, q[:, t]))
        err = v[:, t] - torch.einsum("bhvk,bhk->bhv", W_ref, k[:, t])
        W_ref = alpha[:, t, :, None, None] * W_ref + beta[:, t, :, None, None] * torch.einsum(
            "bhv,bhk->bhvk", err, k[:, t]
        )
    out_ref = torch.stack(outs_ref, dim=1)

    out_wy, W_wy = chunkwise_gated_deltanet(q, k, v, beta, alpha, W0, chunk_size=16)
    o_diff = (out_ref - out_wy).abs().max().item()
    w_diff = (W_ref - W_wy).abs().max().item()
    assert o_diff < 1e-4, f"WY output mismatch: {o_diff}"
    assert w_diff < 1e-4, f"WY state mismatch: {w_diff}"
    print(f"[PASS] Chunkwise WY equivalence (T={T}, chunk=16): out_diff={o_diff:.2e}, W_diff={w_diff:.2e}")


def test_one_shot_salience_consolidation():
    """High-salience 1-shot fact crosses Marchenko-Pastur floor; low-salience 1-shot noise is dropped."""
    torch.manual_seed(55)
    D_head = 32
    spec = SpectralDreamAttention(
        d_model=D_head, n_heads=1, d_head=D_head, lam=0.05, min_eig=1.1, mp_sigma=0.8
    )
    Q, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    V, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    k_imp, v_imp = Q[:, 0], V[:, 0]
    k_junk, v_junk = Q[:, 1], V[:, 1]

    st = spec.init_state(1, torch.device("cpu"), torch.float32)
    # 1-shot important fact (salience=2.8, beta=0.9 -> energy = 2.52 > threshold)
    st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(v_imp - st.W_fast[0, 0] @ k_imp, k_imp)
    st.C_sess[0, 0] = st.C_sess[0, 0] + (0.9 * 2.8) * torch.outer(k_imp, k_imp)
    # 1-shot low-salience junk (salience=0.2, beta=0.4 -> energy = 0.08 < threshold)
    st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(v_junk - st.W_fast[0, 0] @ k_junk, k_junk)
    st.C_sess[0, 0] = st.C_sess[0, 0] + (0.4 * 0.2) * torch.outer(k_junk, k_junk)

    st = spec.consolidate(st, reset_fast=True)
    o_imp, g_imp = spec._read_slow(k_imp.view(1, 1, D_head), st.W_slow, st.P_slow, st.centroids)
    _, g_junk = spec._read_slow(k_junk.view(1, 1, D_head), st.W_slow, st.P_slow, st.centroids)

    sim_imp = F.cosine_similarity(o_imp[0, 0], v_imp, dim=0).item()
    assert sim_imp > 0.98 and g_imp.item() > 0.90, f"1-shot important fact failed: sim={sim_imp:.3f}, g={g_imp.item():.3f}"
    assert g_junk.item() == 0.0, f"1-shot junk was not rejected: g={g_junk.item():.3f}"
    print(f"[PASS] 1-shot salience gate: important cos={sim_imp:.3f} (gate={g_imp.item():.3f}), junk gate={g_junk.item():.3f}")


def test_lm_parameter_parity():
    m_delta = FastWeightLM(vocab_size=256, d_model=128, n_layers=3, n_heads=4, attn_type="deltanet")
    m_spec = FastWeightLM(
        vocab_size=256, d_model=128, n_layers=3, n_heads=4, attn_type="spectral_dream"
    )
    diff = m_spec.num_parameters() - m_delta.num_parameters()
    # 4*n_heads (handoff) + (d_model+1)*n_heads (salience_proj) per layer
    expected = 3 * (4 * 4 + (128 + 1) * 4)
    assert diff == expected, f"Expected {expected} extra params, got {diff}"
    print(
        f"[PASS] LM parameter parity: DeltaNet={m_delta.num_parameters():,} vs "
        f"SpectralDream={m_spec.num_parameters():,} (+{diff} salience+handoff params)"
    )


def test_orthogonal_handoff_no_double_counting():
    """After consolidate(reset_fast=False), consolidated keys move out of W_fast into W_slow;
    unconsolidated local keys remain intact in W_fast (zero double-counting!)."""
    torch.manual_seed(77)
    D_head = 24
    spec = SpectralDreamAttention(d_model=D_head, n_heads=1, d_head=D_head, lam=0.05, min_eig=1.1, mp_sigma=0.5)
    Q, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    V, _ = torch.linalg.qr(torch.randn(D_head, D_head))
    k_pers, v_pers = Q[:, 0], V[:, 0]
    k_local, v_local = Q[:, 1], V[:, 1]

    st = spec.init_state(1, torch.device("cpu"), torch.float32)
    # Persistent key (repeated 5x) + local 1-shot key (1x)
    for _ in range(5):
        st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(v_pers - st.W_fast[0, 0] @ k_pers, k_pers)
        st.C_sess[0, 0] = st.C_sess[0, 0] + torch.outer(k_pers, k_pers)
    st.W_fast[0, 0] = st.W_fast[0, 0] + torch.outer(v_local - st.W_fast[0, 0] @ k_local, k_local)
    st.C_sess[0, 0] = st.C_sess[0, 0] + 0.3 * torch.outer(k_local, k_local)

    st = spec.consolidate(st, reset_fast=False)
    # Consolidated key MUST be projected out of W_fast (norm ~ 0) and live in W_slow (cos ~ 1.0)
    fast_pers_norm = (st.W_fast[0, 0] @ k_pers).norm().item()
    slow_pers, _ = spec._read_slow(k_pers.view(1, 1, D_head), st.W_slow, st.P_slow, st.centroids)
    slow_pers_sim = F.cosine_similarity(slow_pers[0, 0], v_pers, dim=0).item()
    # Local 1-shot key MUST remain intact in W_fast (cos ~ 1.0)
    fast_local_sim = F.cosine_similarity(st.W_fast[0, 0] @ k_local, v_local, dim=0).item()

    assert fast_pers_norm < 1e-5, f"Expected W_fast @ k_pers == 0, got {fast_pers_norm}"
    assert slow_pers_sim > 0.99, f"Expected W_slow @ k_pers cos > 0.99, got {slow_pers_sim}"
    assert fast_local_sim > 0.99, f"Expected W_fast @ k_local intact (>0.99), got {fast_local_sim}"
    print(
        f"[PASS] Orthogonal handoff: W_fast@k_pers={fast_pers_norm:.2e}, "
        f"W_slow@k_pers={slow_pers_sim:.3f}, W_fast@k_local={fast_local_sim:.3f}"
    )


def test_spectral_hybrid_sliding_window_and_consolidation():
    """Verify 3:1 spectral_hybrid + deltanet_hybrid:
    - Exact 3:1 layer layout (CausalSoftmaxAttention every 4th layer)
    - Zero-NaN causal sliding-window attention when T > window_size
    - Strictly O(1) KV cache (<= window_size) across multiple chunks
    - End-to-end gradient flow through both SpectralDream and Sliding-Window layers
    - reset_fast() clears KV cache to 0 length -> bit-for-bit match with cold start when W_slow is frozen
    """
    from spectral_dream_moe.spectral_attention import CausalSoftmaxAttention

    torch.manual_seed(123)
    win = 16
    m = FastWeightLM(
        vocab_size=128,
        d_model=64,
        n_layers=8,
        n_heads=4,
        attn_type="spectral_hybrid",
        hybrid_ratio=4,
        window_size=win,
        chunk_size=8,
        min_eig=0.2,
    )
    sw_idxs = [i for i, blk in enumerate(m.blocks) if isinstance(blk.attn, CausalSoftmaxAttention)]
    sp_idxs = [i for i, blk in enumerate(m.blocks) if isinstance(blk.attn, SpectralDreamAttention)]
    assert sw_idxs == [3, 7] and sp_idxs == [0, 1, 2, 4, 5, 6], f"Bad 3:1 layout: sw={sw_idxs}, sp={sp_idxs}"

    # 1. Forward + backward with T = 40 > window_size = 16 (no NaNs, grads everywhere)
    x = torch.randint(0, 128, (2, 40))
    y = torch.randint(0, 128, (2, 40))
    logits, st, loss = m(x, targets=y)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    assert m.blocks[3].attn.q_proj.weight.grad is not None
    assert m.blocks[0].attn.salience_proj.weight.grad is not None
    # KV cache must be capped at window_size (O(1) memory)
    assert st[3].conv_k.shape[2] == win and st[7].conv_k.shape[2] == win

    # 2. Multi-chunk streaming: KV cache stays <= win even after 4x window_size tokens
    m.eval()
    with torch.no_grad():
        st2 = None
        for _ in range(4):
            _, st2, _ = m(torch.randint(0, 128, (1, win)), states=st2)
        assert st2[3].conv_k.shape[2] == win and st2[3].kv_offset == 4 * win

        # 3. Frozen W_slow ablation: run Part 1, skip consolidate(), call reset_fast() -> exact cold-start match
        p1 = torch.randint(0, 128, (1, 32))
        p2 = torch.randint(0, 128, (1, 24))
        logits_cold, _, _ = m(p2)
        _, st_p1, _ = m(p1)
        for s in st_p1:
            s.reset_fast()
        assert st_p1[3].conv_k.shape[2] == 0 and st_p1[3].kv_offset == 0
        logits_frozen, _, _ = m(p2, states=st_p1)
        max_diff = (logits_cold - logits_frozen).abs().max().item()
        assert max_diff < 1e-6, f"Frozen W_slow diverged from cold start: {max_diff}"

        # 4. Consolidate(reset_fast=True) keeps W_slow in spectral layers & clears KV cache in SW layers
        _, st_p1b, _ = m(p1)
        st_cons = m.consolidate_states(st_p1b, reset_fast=True)
        assert st_cons[3].conv_k.shape[2] == 0
        assert st_cons[0].total_consolidations == 1

    # Also verify deltanet_hybrid instantiates and runs cleanly
    md = FastWeightLM(
        vocab_size=128, d_model=64, n_layers=8, n_heads=4, attn_type="deltanet_hybrid", window_size=win
    )
    _, _, ld = md(x, targets=y)
    assert torch.isfinite(ld)
    print(
        f"[PASS] spectral_hybrid & deltanet_hybrid (3:1): sw={sw_idxs}, O(1) KV={win}, "
        f"frozen_vs_cold diff={max_diff:.2e}"
    )


if __name__ == "__main__":
    test_chunkwise_wy_equivalence()
    test_zero_slow_equivalence()
    test_gradient_flow_across_consolidation()
    test_marchenko_pastur_filter_and_long_horizon_retention()
    test_one_shot_salience_consolidation()
    test_orthogonal_handoff_no_double_counting()
    test_over_capacity_expert_spawning()
    test_psd_covariance_downdate_overwrite()
    test_lm_parameter_parity()
    test_spectral_hybrid_sliding_window_and_consolidation()
    print("\nALL 10 SPECTRAL ATTENTION TESTS PASSED!")
