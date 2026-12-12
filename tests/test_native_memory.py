"""
Unit & Mathematical Equivalence Tests for Path A (`SpectralDreamMemoryLayer`).

Verifies:
  1. Zero-init identity preservation (W_O = 0 -> delta_h == 0 exactly).
  2. Exact equivalence between Dual N x N Woodbury solve (`compute_fast_state`)
     and Primal D x D Ridge solve `V^T K (K^T K + delta I)^-1`.
  3. End-to-end gradient flow through `torch.linalg.solve` into ALL 5 parameter groups:
     W_Q, W_K, W_V, W_O, and w_g (native per-token salience gate).
  4. Deploy-mode handoff (`deploy_write_online` -> `deploy_consolidate` -> `deploy_read`)
     using the persistent `CoarseToFineDreamMoE` backend.
"""

import torch

from spectral_dream_moe.native_memory_layer import SpectralDreamMemoryLayer


def test_zero_init_identity():
    torch.manual_seed(0)
    layer = SpectralDreamMemoryLayer(d_model=64, mem_dim=32, lift_dim=128, top_k=16)
    h_ctx = torch.randn(1, 10, 64)
    h_q = torch.randn(1, 6, 64)
    fs = layer.compute_fast_state(h_ctx)
    delta_h, lev = layer.read_fast(h_q, fs)
    assert torch.allclose(delta_h, torch.zeros_like(delta_h), atol=1e-7)
    assert (lev >= 0.0).all() and (lev <= 1.0 + 1e-6).all()
    print("[Identity Test] Zero-init W_O preserves backbone exactly (delta_h == 0).")


def test_dual_primal_woodbury_equivalence():
    torch.manual_seed(1)
    layer = SpectralDreamMemoryLayer(d_model=64, mem_dim=32, lift_dim=128, top_k=16, rls_delta=0.25)
    h_ctx = torch.randn(12, 64)
    fs = layer.compute_fast_state(h_ctx)

    # Independent Primal D x D computation
    K_w = fs["K_w"]  # (N, D)
    gates = fs["gates"]
    V_w = gates.clamp_min(1e-6).sqrt().unsqueeze(-1) * layer.W_V(h_ctx)
    D = K_w.size(1)
    A_primal = K_w.T @ K_w + layer.rls_delta * torch.eye(D)
    W_primal = torch.linalg.solve(A_primal, K_w.T @ V_w).T  # (mem_dim, D)

    max_diff = (fs["W_fast"] - W_primal).abs().max().item()
    assert max_diff < 1e-5, f"Dual vs Primal mismatch: {max_diff}"

    # Verify exact ridge leverage equivalence against Primal projector
    q = layer._lift_diff(layer.W_Q(torch.randn(1, 5, 64)))  # (1, 5, D)
    _, lev_dual = layer.read_fast(torch.randn(1, 5, 64), fs)
    # Check directly on same h_q
    h_q = torch.randn(1, 5, 64)
    _, lev_dual = layer.read_fast(h_q, fs)
    q_l = layer._lift_diff(layer.W_Q(h_q))[0]  # (5, D)
    P_primal = torch.linalg.solve(K_w.T @ K_w + layer.lev_gamma * torch.eye(D), K_w.T @ K_w)
    lev_primal = (q_l * (q_l @ P_primal.T)).sum(dim=-1)
    lev_diff = (lev_dual[0] - lev_primal).abs().max().item()
    assert lev_diff < 1e-5, f"Leverage dual vs primal mismatch: {lev_diff}"
    print(f"[Equivalence Test] Dual N x N == Primal D x D (W diff={max_diff:.2e}, lev diff={lev_diff:.2e}).")


def test_end_to_end_gradient_flow():
    torch.manual_seed(2)
    layer = SpectralDreamMemoryLayer(d_model=64, mem_dim=32, lift_dim=128, top_k=16)
    # Give W_O non-zero init so outer loss gradients flow back into W_Q, W_K, W_V, w_g
    torch.nn.init.normal_(layer.W_O.weight, std=0.05)

    h_ctx = torch.randn(1, 10, 64)
    h_q = torch.randn(1, 6, 64)
    target = torch.randn(1, 6, 64)

    fs = layer.compute_fast_state(h_ctx)
    delta_h, lev = layer.read_fast(h_q, fs)
    loss = ((delta_h - target) ** 2).mean() + 0.1 * fs["gates"].mean() + 0.1 * lev.mean()
    loss.backward()

    for name in ("W_Q", "W_K", "W_V", "W_O", "w_g"):
        param = getattr(layer, name).weight
        assert param.grad is not None, f"Missing gradient on {name}"
        gnorm = float(param.grad.norm().item())
        assert torch.isfinite(param.grad).all() and gnorm > 0.0, f"Bad grad on {name}: {gnorm}"
        print(f"  grad({name:3s}) norm = {gnorm:.6f}")
    print("[Gradient Test] All 5 parameter groups receive clean, finite gradients through linalg.solve!")


def test_deploy_backend_roundtrip():
    torch.manual_seed(3)
    layer = SpectralDreamMemoryLayer(d_model=64, mem_dim=32, lift_dim=128, top_k=16)
    torch.nn.init.normal_(layer.W_O.weight, std=0.05)
    # Make W_Q == W_K so querying with same token hits high leverage
    layer.W_Q.weight.data.copy_(layer.W_K.weight.data)

    h_ctx = torch.randn(1, 8, 64)
    stats = layer.deploy_write_online(h_ctx, min_gate=0.0)
    layer.deploy_consolidate(min_eig=0.5)
    assert stats["written_tokens"] == 8

    delta_same, lev_same = layer.deploy_read(h_ctx)
    delta_rand, lev_rand = layer.deploy_read(torch.randn(1, 8, 64))
    print(
        f"[Deploy Test] written={stats['written_tokens']} | "
        f"same_lev={lev_same.mean().item():.3f} vs rand_lev={lev_rand.mean().item():.3f}"
    )
    assert lev_same.mean().item() > lev_rand.mean().item() + 0.3
    assert delta_same.norm().item() > 0.0


if __name__ == "__main__":
    test_zero_init_identity()
    test_dual_primal_woodbury_equivalence()
    test_end_to_end_gradient_flow()
    test_deploy_backend_roundtrip()
    print("\nAll Path A NativeSpectralDreamMemoryLayer tests passed!")
