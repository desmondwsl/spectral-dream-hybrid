import torch
import torch.nn.functional as F

from spectral_dream_moe.moe import CoarseToFineDreamMoE
from spectral_dream_moe.residual_llm import DeepResidualDreamLLM


def test_coarse_to_fine_recall_across_many_experts():
    """
    Fix #1: Verifies that sign-invariant raw-key sub-centroids + semantic routing
    maintain high Top-M recall even when E >> coarse_top_m (where single signed
    eigenvector centroids collapse).
    """
    torch.manual_seed(42)
    in_dim, lift_dim = 64, 256
    moe = CoarseToFineDreamMoE(
        in_dim=in_dim,
        lift_dim=lift_dim,
        top_k=32,
        cap=12,
        coarse_top_m=6,
        num_subcentroids=4,
        cluster_thresh=0.35,
        seed=42,
    )

    # Calibrate whitening on random Gaussian background
    bg = torch.randn(512, in_dim)
    moe.calibrate_whitening(bg)

    # Create 24 distinct semantic clusters (200+ total keys -> ~20+ experts, E >> coarse_top_m=6)
    num_clusters = 24
    keys_per_cluster = 6
    centers = F.normalize(torch.randn(num_clusters, in_dim), dim=-1)

    all_k, all_v = [], []
    for c in range(num_clusters):
        k_c = centers[c] + 0.08 * torch.randn(keys_per_cluster, in_dim)
        v_c = torch.randn(keys_per_cluster, in_dim)
        all_k.append(k_c)
        all_v.append(v_c)
        moe.write_online(k_c, v_c, session_weight=2.0)
        moe.consolidate(min_eig=1.1)

    K = torch.cat(all_k, dim=0)
    V = torch.cat(all_v, dim=0)

    assert moe.num_experts > moe.coarse_top_m, (
        f"Expected E > coarse_top_m, got E={moe.num_experts}"
    )

    out, claimed, lev = moe.readout(K, thresh=0.45)
    claim_rate = claimed.float().mean().item()
    cos_sim = F.cosine_similarity(out, V, dim=-1).mean().item()

    # Unrelated locality queries must NOT be claimed
    unrelated = torch.randn(100, in_dim)
    _, un_claimed, _ = moe.readout(unrelated, thresh=0.45)
    locality = 1.0 - un_claimed.float().mean().item()

    print(
        f"[Recall Test] E={moe.num_experts}, claim_rate={claim_rate:.3f}, "
        f"cos_sim={cos_sim:.3f}, locality={locality:.3f}"
    )
    assert claim_rate >= 0.90, f"Coarse-to-fine claim rate too low: {claim_rate:.3f}"
    assert cos_sim >= 0.85, f"Readout cosine similarity too low: {cos_sim:.3f}"
    assert locality >= 0.95, f"Locality too low: {locality:.3f}"


def test_single_pass_rls_and_overwrite():
    """
    Fix #5 + Overwrite: Single-pass weighted write (no 12-epoch loop) consolidates
    cleanly, preserves earlier memories, and supports clean Principal-Angle overwrite.
    """
    torch.manual_seed(7)
    in_dim, lift_dim = 64, 256
    moe = CoarseToFineDreamMoE(in_dim=in_dim, lift_dim=lift_dim, top_k=32, cap=32, seed=7)
    moe.calibrate_whitening(torch.randn(256, in_dim))

    k1 = torch.randn(4, in_dim)
    v1_old = torch.randn(4, in_dim)
    v1_new = -v1_old  # Opposite target to test clean overwrite

    k2 = torch.randn(4, in_dim)
    v2 = torch.randn(4, in_dim)

    # Single-pass writes (no loop!)
    moe.write_online(k1, v1_old, session_weight=2.0)
    moe.consolidate(min_eig=1.1)

    moe.write_online(k2, v2, session_weight=2.0)
    moe.consolidate(min_eig=1.1)

    out1_before, c1, _ = moe.readout(k1, thresh=0.45)
    assert c1.all()
    assert F.cosine_similarity(out1_before, v1_old, dim=-1).mean().item() > 0.95

    # Overwrite k1 -> v1_new while preserving k2 -> v2
    moe.write_online(k1, v1_new, force_overwrite=True, session_weight=2.0)
    moe.consolidate(min_eig=1.1, force_overwrite=True)

    out1_after, _, _ = moe.readout(k1, thresh=0.45)
    out2_after, _, _ = moe.readout(k2, thresh=0.45)

    sim_new = F.cosine_similarity(out1_after, v1_new, dim=-1).mean().item()
    sim_keep = F.cosine_similarity(out2_after, v2, dim=-1).mean().item()
    print(f"[Overwrite Test] sim_new={sim_new:.3f}, sim_preserved={sim_keep:.3f}")
    assert sim_new > 0.90, f"Overwrite failed: {sim_new:.3f}"
    assert sim_keep > 0.90, f"Catastrophic forgetting on k2: {sim_keep:.3f}"


def test_smooth_gate_properties():
    """Fix #3 (Gate): Smooth gate is strictly 0 at/below threshold and monotonic above."""
    lev = torch.tensor([0.0, 0.30, 0.48, 0.50, 0.65, 0.95])
    g = CoarseToFineDreamMoE.smooth_gate(lev, thresh=0.48, beta=0.05, gain=1.0)
    assert torch.all(g[:3] == 0.0)
    assert g[3] > 0.0 and g[4] > g[3] and g[5] > g[4]
    assert g[5] <= 1.0
    print(f"[Smooth Gate Test] gates={g.tolist()}")


def test_last_non_pad_indices_both_sides():
    """Fix #4: Padding-side safe last-token indexing works for both left and right padding."""
    right_padded = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ]
    )
    left_padded = torch.tensor(
        [
            [0, 0, 1, 1, 1],
            [0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    assert DeepResidualDreamLLM._last_non_pad_indices(right_padded).tolist() == [2, 0, 4]
    assert DeepResidualDreamLLM._last_non_pad_indices(left_padded).tolist() == [4, 4, 4]
    print("[Padding Test] Left & right padding indices verified.")


def test_int8_closed_expert_quantization():
    """M3: Verifies INT8 closed-expert quantization cuts W_slow bytes ~2x with near-lossless recall."""
    torch.manual_seed(99)
    in_dim, lift_dim = 64, 256
    moe_bf16 = CoarseToFineDreamMoE(
        in_dim=in_dim, lift_dim=lift_dim, top_k=32, cap=12,
        quantize_closed_int8=False, seed=99,
    )
    moe_int8 = CoarseToFineDreamMoE(
        in_dim=in_dim, lift_dim=lift_dim, top_k=32, cap=12,
        quantize_closed_int8=True, seed=99,
    )
    bg = torch.randn(256, in_dim)
    moe_bf16.calibrate_whitening(bg)
    moe_int8.calibrate_whitening(bg)

    ks, vs = [], []
    for _ in range(8):
        k = torch.randn(8, in_dim)
        v = torch.randn(8, in_dim)
        ks.append(k); vs.append(v)
        moe_bf16.write_online(k, v, session_weight=2.0); moe_bf16.consolidate(min_eig=1.1)
        moe_int8.write_online(k, v, session_weight=2.0); moe_int8.consolidate(min_eig=1.1)

    K, V = torch.cat(ks), torch.cat(vs)
    out_bf16, _, _ = moe_bf16.readout(K, thresh=0.45)
    out_int8, _, _ = moe_int8.readout(K, thresh=0.45)

    sim_bf16 = F.cosine_similarity(out_bf16, V, dim=-1).mean().item()
    sim_int8 = F.cosine_similarity(out_int8, V, dim=-1).mean().item()
    w_bytes_bf16 = sum(w.numel() * w.element_size() for w in moe_bf16.W_slow)
    w_bytes_int8 = sum(w.numel() * w.element_size() for w in moe_int8.W_slow)
    n_quant = sum(1 for s in moe_int8.W_slow_scale if s is not None)

    print(
        f"[INT8 Test] experts={moe_int8.num_experts} (quantized={n_quant}) | "
        f"cos BF16={sim_bf16:.4f} vs INT8={sim_int8:.4f} | "
        f"W_slow bytes: {w_bytes_bf16} -> {w_bytes_int8} ({w_bytes_int8/w_bytes_bf16:.2f}x)"
    )
    assert n_quant >= 1
    assert sim_int8 >= sim_bf16 - 0.01
    assert w_bytes_int8 < w_bytes_bf16 * 0.65


if __name__ == "__main__":
    test_coarse_to_fine_recall_across_many_experts()
    test_single_pass_rls_and_overwrite()
    test_smooth_gate_properties()
    test_last_non_pad_indices_both_sides()
    test_int8_closed_expert_quantization()
    print("\nAll unit tests passed!")
