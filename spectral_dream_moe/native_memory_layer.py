"""
Path A (Stage 3): Native End-to-End Spectral Dream Memory Layer.

Replaces external BGE question-guessing and final-token overrides with a native
parametric memory layer inserted directly inside middle Transformer blocks:
  - Trainable projections (W_Q, W_K, W_V, W_O) + per-token salience gate g_t = sigmoid(w_g^T h_t + b_g)
  - Train Mode: Exact differentiable closed-form Woodbury fast-weight write (dual N x N solve)
    so standard outer LM loss gradients flow end-to-end into (W_Q, W_K, W_V, W_O, w_g) + upper LoRA.
  - Deploy Mode: Identical projections feed directly into `CoarseToFineDreamMoE`
    (Woodbury RLS -> Bufferless Spectral Dreaming -> PSD Downdating -> INT8 closed experts)
    for 100K-scale, zero-forgetting lifelong memory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe import CoarseToFineDreamMoE


class SpectralDreamMemoryLayer(nn.Module):
    """
    Native token-level parametric memory layer operating inside a Transformer block.
    """

    def __init__(
        self,
        d_model: int,
        mem_dim: int = 256,
        lift_dim: int = 512,
        top_k: int = 64,
        rls_delta: float = 0.25,
        lev_gamma: float = 0.05,
        gate_thresh: float = 0.25,
        gate_beta: float = 0.10,
        cap: int = 96,
        seed: int = 42,
    ):
        super().__init__()
        self.d_model = d_model
        self.mem_dim = mem_dim
        self.lift_dim = lift_dim
        self.top_k = top_k
        self.rls_delta = rls_delta
        self.lev_gamma = lev_gamma
        self.gate_thresh = gate_thresh
        self.gate_beta = gate_beta

        self.W_Q = nn.Linear(d_model, mem_dim, bias=False)
        self.W_K = nn.Linear(d_model, mem_dim, bias=False)
        self.W_V = nn.Linear(d_model, mem_dim, bias=False)
        self.W_O = nn.Linear(mem_dim, d_model, bias=False)
        self.w_g = nn.Linear(d_model, 1, bias=True)

        # Zero-init output projection so step-0 is an exact identity over the frozen backbone
        nn.init.zeros_(self.W_O.weight)
        # Conservative initial salience bias
        nn.init.constant_(self.w_g.bias, -0.5)

        gen = torch.Generator().manual_seed(seed)
        W_lift = F.normalize(torch.randn(lift_dim, mem_dim, generator=gen), dim=-1)
        self.register_buffer("W_lift", W_lift)

        # Persistent 100K-scale MoE backend sharing the exact same W_lift
        self.moe = CoarseToFineDreamMoE(
            in_dim=mem_dim,
            out_dim=mem_dim,
            lift_dim=lift_dim,
            top_k=top_k,
            cap=cap,
            rls_delta=rls_delta,
            gamma=lev_gamma,
            seed=seed,
        )
        self.moe.W_lift.copy_(self.W_lift)
        self.moe.mu.zero_()
        self.moe.W_zca.copy_(torch.eye(mem_dim))

    def _lift_diff(self, x: torch.Tensor) -> torch.Tensor:
        """
        Differentiable sparse top-k normalized lifting matching `CoarseToFineDreamMoE._lift`
        when mu=0 and W_zca=I.
        x: (..., mem_dim) -> (..., lift_dim)
        """
        orig_shape = x.shape[:-1]
        x_flat = F.normalize(x.float().reshape(-1, self.mem_dim), dim=-1)
        h = x_flat @ self.W_lift.T
        _, idx = h.abs().topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(h).scatter(1, idx, h.gather(1, idx))
        lifted = F.normalize(sparse, dim=-1)
        return lifted.view(*orig_shape, self.lift_dim)

    def compute_fast_state(
        self,
        h_ctx: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Differentiable Inner Write (Exact Closed-Form Woodbury RLS via Dual N x N Solve):
          Given context hidden states `h_ctx` of shape (B, T, d_model) or (N, d_model),
          returns a differentiable fast-weight state dict:
            W_fast: (mem_dim, lift_dim)
            K_weighted: (N, lift_dim)
            gram_lev_inv_K: (N, lift_dim)  for exact O(N*D) ridge leverage
            gates: (N,)
        """
        if h_ctx.dim() == 3:
            if attention_mask is not None:
                valid = attention_mask.bool()
                h_flat = h_ctx[valid]
            else:
                h_flat = h_ctx.reshape(-1, self.d_model)
        else:
            h_flat = h_ctx

        h_f = h_flat.float()
        k_lifted = self._lift_diff(self.W_K(h_f))  # (N, D)
        v_proj = self.W_V(h_f)                     # (N, mem_dim)
        gates = torch.sigmoid(self.w_g(h_f)).squeeze(-1)  # (N,)

        sqrt_g = gates.clamp_min(1e-6).sqrt().unsqueeze(-1)
        K_w = sqrt_g * k_lifted  # (N, D)
        V_w = sqrt_g * v_proj    # (N, mem_dim)

        N = K_w.size(0)
        eye_N = torch.eye(N, device=K_w.device, dtype=K_w.dtype)
        gram = K_w @ K_w.T  # (N, N)

        # Dual Woodbury identity:
        # V^T K (K^T K + delta I_D)^-1 == V^T (K K^T + delta I_N)^-1 K
        A_rls = gram + self.rls_delta * eye_N
        dual_V = torch.linalg.solve(A_rls, V_w)  # (N, mem_dim)
        W_fast = dual_V.T @ K_w                  # (mem_dim, D)

        # Exact ridge projector factor for leverage: l(q) = q^T K^T (K K^T + gamma I_N)^-1 K q
        A_lev = gram + self.lev_gamma * eye_N
        lev_solve_K = torch.linalg.solve(A_lev, K_w)  # (N, D)

        return {
            "W_fast": W_fast,
            "K_w": K_w,
            "lev_solve_K": lev_solve_K,
            "gates": gates,
        }

    def read_fast(
        self,
        h_q: torch.Tensor,
        fast_state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable Outer Readout:
          h_q: (B, T, d_model)
          Returns (delta_h: same shape/dtype as h_q, leverage: (B, T))
        """
        orig_dtype = h_q.dtype
        q_lifted = self._lift_diff(self.W_Q(h_q.float()))  # (B, T, D)

        W_fast = fast_state["W_fast"]            # (mem_dim, D)
        K_w = fast_state["K_w"]                  # (N, D)
        lev_solve_K = fast_state["lev_solve_K"]  # (N, D)

        # Exact ridge leverage in [0, 1] via dual form: sum_n (q K^T)_n * (q lev_solve_K^T)_n
        qK = torch.einsum("btd,nd->btn", q_lifted, K_w)
        qLK = torch.einsum("btd,nd->btn", q_lifted, lev_solve_K)
        lev = (qK * qLK).sum(dim=-1).clamp(0.0, 1.0)  # (B, T)

        # Smooth differentiable gate (stays near 0 on unrelated locality tokens)
        gate = torch.sigmoid((lev - self.gate_thresh) / self.gate_beta)  # (B, T)

        val = torch.einsum("btd,md->btm", q_lifted, W_fast)  # (B, T, mem_dim)
        gated_val = gate.unsqueeze(-1) * val
        delta_h = self.W_O(gated_val).to(orig_dtype)
        return delta_h, lev

    # ------------------------------------------------------------------
    # Deploy Mode: 100K-Scale Persistent `CoarseToFineDreamMoE` Backend
    # ------------------------------------------------------------------
    @torch.no_grad()
    def deploy_write_online(
        self,
        h_ctx: torch.Tensor,
        force_overwrite: bool = False,
        min_gate: float = 0.20,
    ) -> dict[str, float]:
        """
        Zero-backprop online write into `CoarseToFineDreamMoE` using the exact
        trained (W_K, W_V, w_g) projections.
        """
        h_f = h_ctx.reshape(-1, self.d_model).float()
        gates = torch.sigmoid(self.w_g(h_f)).squeeze(-1)
        keep = gates >= min_gate
        if not keep.any():
            return {"written_tokens": 0, "mean_gate": float(gates.mean().item())}

        h_sel = h_f[keep]
        g_sel = gates[keep]
        k_raw = self.W_K(h_sel)
        v_raw = self.W_V(h_sel)

        # Sync W_lift in case layer was moved/loaded
        self.moe.W_lift.copy_(self.W_lift)
        self.moe.mu.zero_()
        self.moe.W_zca.copy_(torch.eye(self.mem_dim, device=self.W_lift.device))

        # Tokens that pass the learned salience gate `min_gate` consolidate with full spectral energy
        self.moe.write_online(
            k_raw,
            v_raw,
            force_overwrite=force_overwrite,
            session_weight=2.0,
        )
        return {
            "written_tokens": int(keep.sum().item()),
            "mean_gate": float(gates.mean().item()),
        }

    @torch.no_grad()
    def deploy_consolidate(self, force_overwrite: bool = False, min_eig: float = 0.5):
        self.moe.consolidate(min_eig=min_eig, force_overwrite=force_overwrite)

    @torch.no_grad()
    def deploy_read(self, h_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-backprop persistent readout from `CoarseToFineDreamMoE`."""
        orig_dtype = h_q.dtype
        B, T, _ = h_q.shape
        q_raw = self.W_Q(h_q.float()).reshape(-1, self.mem_dim)
        val, claimed, lev = self.moe.readout(q_raw, thresh=self.gate_thresh)
        gate = CoarseToFineDreamMoE.smooth_gate(
            lev, thresh=self.gate_thresh, beta=self.gate_beta, gain=1.0
        )
        delta_h = self.W_O((gate.unsqueeze(-1) * val).view(B, T, self.mem_dim)).to(orig_dtype)
        return delta_h, lev.view(B, T)


class NativeSpectralDreamLLM(nn.Module):
    """
    Wraps any Hugging Face CausalLM (Qwen2.5 / Llama / DeepSeek) and attaches
    `SpectralDreamMemoryLayer` modules directly inside middle-to-late Transformer blocks.
    """

    def __init__(
        self,
        lm: nn.Module,
        tokenizer,
        hook_layers: list[int] | None = None,
        mem_dim: int = 256,
        lift_dim: int = 512,
        top_k: int = 64,
        rls_delta: float = 0.25,
    ):
        super().__init__()
        self.lm = lm
        self.tok = tokenizer
        self.d_model = lm.config.hidden_size
        self.num_layers = lm.config.num_hidden_layers

        if hook_layers is None:
            hook_layers = [
                int(round(self.num_layers * 0.50)),
                int(round(self.num_layers * 0.75)),
            ]
        self.hook_layers = sorted(set(hook_layers))
        self.device = next(lm.parameters()).device

        self.mem_layers = nn.ModuleDict(
            {
                str(lid): SpectralDreamMemoryLayer(
                    d_model=self.d_model,
                    mem_dim=mem_dim,
                    lift_dim=lift_dim,
                    top_k=top_k,
                    rls_delta=rls_delta,
                    seed=42 + lid,
                ).to(self.device)
                for lid in self.hook_layers
            }
        )

        # Runtime hook state
        self._mode: str = "off"  # "off" | "capture" | "train_read" | "deploy_read"
        self._captured: dict[int, torch.Tensor] = {}
        self._active_fast_states: dict[int, dict[str, torch.Tensor]] = {}
        self._last_levs: dict[int, torch.Tensor] = {}
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        for lid in self.hook_layers:

            def make_hook(layer_id: int):
                def hook_fn(module, inputs, output):
                    if self._mode == "off":
                        return output
                    h = output[0] if isinstance(output, tuple) else output

                    if self._mode == "capture":
                        self._captured[layer_id] = h.detach()
                        return output

                    mem = self.mem_layers[str(layer_id)]
                    if self._mode == "train_read":
                        fs = self._active_fast_states.get(layer_id)
                        if fs is None:
                            return output
                        delta_h, lev = mem.read_fast(h, fs)
                        self._last_levs[layer_id] = lev
                        h_new = h + delta_h
                        return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

                    if self._mode == "deploy_read":
                        delta_h, lev = mem.deploy_read(h)
                        self._last_levs[layer_id] = lev
                        h_new = h + delta_h
                        return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

                    return output

                return hook_fn

            self._hook_handles.append(
                self.lm.model.layers[lid].register_forward_hook(make_hook(lid))
            )

    def capture_layer_hiddens(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> dict[int, torch.Tensor]:
        """Runs backbone with memory OFF and captures hidden states at `hook_layers`."""
        self._captured.clear()
        self._mode = "capture"
        try:
            with torch.no_grad():
                self.lm(input_ids=input_ids, attention_mask=attention_mask)
        finally:
            self._mode = "off"
        return dict(self._captured)

    def memorize_differentiable(
        self, ctx_ids: torch.Tensor, ctx_mask: torch.Tensor | None = None
    ) -> tuple[dict[int, dict[str, torch.Tensor]], torch.Tensor]:
        """
        Differentiable inner-loop write on raw context tokens `ctx_ids`.
        Returns (fast_states_by_layer, mean_salience_gate).
        """
        h_map = self.capture_layer_hiddens(ctx_ids, attention_mask=ctx_mask)
        fast_states: dict[int, dict[str, torch.Tensor]] = {}
        gate_means = []
        for lid in self.hook_layers:
            fs = self.mem_layers[str(lid)].compute_fast_state(h_map[lid], attention_mask=ctx_mask)
            fast_states[lid] = fs
            gate_means.append(fs["gates"].mean())
        return fast_states, torch.stack(gate_means).mean()

    def forward_with_fast_memory(
        self,
        input_ids: torch.Tensor,
        fast_states: dict[int, dict[str, torch.Tensor]],
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        """Outer-loop forward pass with differentiable memory readout active at every token."""
        self._active_fast_states = fast_states
        self._last_levs.clear()
        self._mode = "train_read"
        try:
            out = self.lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        finally:
            self._mode = "off"
            self._active_fast_states = {}
        return out, dict(self._last_levs)

    @torch.no_grad()
    def memorize_deploy(self, text: str, force_overwrite: bool = False) -> dict:
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        h_map = self.capture_layer_hiddens(ids["input_ids"], ids.get("attention_mask"))
        stats = {}
        for lid in self.hook_layers:
            mem = self.mem_layers[str(lid)]
            stats[lid] = mem.deploy_write_online(h_map[lid], force_overwrite=force_overwrite)
            mem.deploy_consolidate(force_overwrite=force_overwrite)
        return stats

    @torch.no_grad()
    def generate_deploy(self, prompt: str, use_memory: bool = True, max_new_tokens: int = 32) -> str:
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        self._mode = "deploy_read" if use_memory else "off"
        try:
            out = self.lm.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        finally:
            self._mode = "off"
        return self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
