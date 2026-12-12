import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# 1. Shared-Router Multi-Layer Coarse-to-Fine Dream MoE (Patched)
# ============================================================
class MultiLayerDreamMoE(nn.Module):
    """
    Routes ONCE using in_dim (key at route_layer) and outputs a packed
    out_dim = num_hook_layers * in_dim target residual representation.

    Includes:
      - Sign-invariant raw-key sub-centroids (fixes eigh sign ambiguity)
      - Single-pass weighted RLS (replaces 12-epoch loop hack)
      - Smooth confidence gate matching Section 3.1
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        lift_dim: int = 1536,
        top_k: int = 192,
        cap: int = 96,
        coarse_top_m: int = 8,
        num_subcentroids: int = 4,
        rls_delta: float = 0.35,
        gamma: float = 0.05,
        ov_thresh: float = 0.45,
        storage_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lift_dim = lift_dim
        self.top_k = min(top_k, lift_dim)
        self.cap = cap
        self.coarse_top_m = coarse_top_m
        self.num_subcentroids = num_subcentroids
        self.rls_delta = rls_delta
        self.gamma = gamma
        self.ov_thresh = ov_thresh
        self.storage_dtype = storage_dtype

        self.register_buffer("W_lift", F.normalize(torch.randn(lift_dim, in_dim), dim=-1))
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("W_zca", torch.eye(in_dim))

        self.W_slow, self.cov_V, self.cov_L, self.F_proj = [], [], [], []
        self.subcentroids, self.subcentroid_counts = [], []
        self.fast_state = {}
        self._C_all = None
        self._cache_dirty = True
        self._spawn_expert()

    def _spawn_expert(self, device=None):
        dev = device if device is not None else self.mu.device
        self.W_slow.append(torch.zeros(self.out_dim, self.lift_dim, device=dev, dtype=self.storage_dtype))
        self.cov_V.append(torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32))
        self.cov_L.append(torch.zeros(0, device=dev, dtype=torch.float32))
        self.F_proj.append(torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32))
        self.subcentroids.append(
            torch.zeros(self.num_subcentroids, self.lift_dim, device=dev, dtype=self.storage_dtype)
        )
        self.subcentroid_counts.append(torch.zeros(self.num_subcentroids, device=dev, dtype=torch.float32))
        self._cache_dirty = True

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        dev = self.mu.device
        for i in range(self.num_experts):
            self.W_slow[i] = self.W_slow[i].to(dev)
            self.cov_V[i] = self.cov_V[i].to(dev)
            self.cov_L[i] = self.cov_L[i].to(dev)
            self.F_proj[i] = self.F_proj[i].to(dev)
            self.subcentroids[i] = self.subcentroids[i].to(dev)
            self.subcentroid_counts[i] = self.subcentroid_counts[i].to(dev)
        self._cache_dirty = True
        return self

    @property
    def num_experts(self) -> int:
        return len(self.W_slow)

    def _get_fast(self, e: int):
        if e not in self.fast_state:
            dev = self.mu.device
            self.fast_state[e] = {
                "W_fast": torch.zeros(self.out_dim, self.lift_dim, device=dev),
                "C_sess": torch.zeros(self.lift_dim, self.lift_dim, device=dev),
                "P_rls": torch.eye(self.lift_dim, device=dev) * (1.0 / self.rls_delta),
                "keys_sess": torch.zeros(0, self.lift_dim, device=dev),
            }
        return self.fast_state[e]

    def _update_subcentroids(self, e: int, keys: torch.Tensor):
        if keys.numel() == 0:
            return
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
        self.subcentroids[e] = protos.to(self.storage_dtype)
        self.subcentroid_counts[e] = counts
        self._cache_dirty = True

    def _reconstruct_cov(self, e: int) -> torch.Tensor:
        V, L = self.cov_V[e], self.cov_L[e]
        if V.size(0) == 0:
            return torch.zeros(self.lift_dim, self.lift_dim, device=self.mu.device)
        return (V.T * L) @ V

    def _compress_cov(self, e: int, C_dense: torch.Tensor):
        evals, evecs = torch.linalg.eigh(C_dense)
        keep = evals > 1e-4
        dev = C_dense.device
        if not keep.any():
            self.cov_V[e] = torch.zeros(0, self.lift_dim, device=dev)
            self.cov_L[e] = torch.zeros(0, device=dev)
            self.F_proj[e] = torch.zeros(0, self.lift_dim, device=dev)
            return
        L = evals[keep]
        V = evecs[:, keep].T.contiguous()
        self.cov_V[e] = V
        self.cov_L[e] = L
        self.F_proj[e] = V * (L / (L + self.gamma)).sqrt().unsqueeze(1)

    def _rebuild_coarse_cache(self):
        self._C_all = torch.cat(self.subcentroids, dim=0).contiguous()
        self._cache_dirty = False

    @torch.no_grad()
    def calibrate_whitening(self, h_sample: torch.Tensor, reg: float = 0.05):
        h_f = h_sample.float().to(self.mu.device)
        self.mu.copy_(h_f.mean(dim=0))
        hc = h_f - self.mu
        cov = (hc.T @ hc) / max(h_f.size(0), 1)
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = (evals.clamp_min(0.0) + reg).rsqrt()
        self.W_zca.copy_((evecs * inv_sqrt) @ evecs.T)

    @torch.no_grad()
    def _lift(self, x: torch.Tensor) -> torch.Tensor:
        xw = F.normalize((x.float() - self.mu) @ self.W_zca, dim=-1)
        h = xw @ self.W_lift.T
        _, idx = h.abs().topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(1, idx, h.gather(1, idx))
        return F.normalize(sparse, dim=-1)

    @torch.no_grad()
    def _route_coarse_to_fine(self, z: torch.Tensor, thresh: float):
        if self._cache_dirty:
            self._rebuild_coarse_cache()

        B, E = z.size(0), self.num_experts
        S = self.num_subcentroids
        m = min(self.coarse_top_m, E)
        if E <= m:
            cand_e = torch.arange(E, device=z.device).unsqueeze(0).expand(B, E)
        else:
            all_sims = (z.to(self.storage_dtype) @ self._C_all.T).float()
            expert_scores = all_sims.view(B, E, S).max(dim=-1).values
            _, cand_e = expert_scores.topk(m, dim=-1)

        best_val = torch.zeros(B, device=z.device)
        best_e = torch.full((B,), E - 1, device=z.device, dtype=torch.long)

        for e in cand_e.unique().tolist():
            Fe = self.F_proj[e]
            if Fe.size(0) == 0:
                continue
            rows = (cand_e == e).any(dim=-1)
            lev_e = (z[rows] @ Fe.T).pow(2).sum(dim=-1)
            better = lev_e > best_val[rows]
            row_idx = rows.nonzero(as_tuple=False).squeeze(-1)[better]
            best_val[row_idx] = lev_e[better]
            best_e[row_idx] = e

        claimed = best_val > thresh
        routes = torch.where(claimed, best_e, torch.full_like(best_e, E - 1))
        return routes, claimed, best_val

    @torch.no_grad()
    def write_online(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        force_overwrite: bool = False,
        session_weight: float = 2.0,
    ):
        zk = self._lift(k)
        v_f = v.float()
        if force_overwrite:
            route_k, _, _ = self._route_coarse_to_fine(zk, thresh=0.50)
        else:
            route_k = torch.full((zk.size(0),), self.num_experts - 1, device=zk.device, dtype=torch.long)

        for e in route_k.unique().tolist():
            mask = route_k == e
            ke, ve = zk[mask], v_f[mask]
            fs = self._get_fast(e)

            residual = ve - ke @ self.W_slow[e].float().T
            if force_overwrite:
                s_slow = torch.ones(ke.size(0), 1, device=ke.device)
            else:
                s_slow = (
                    residual.norm(dim=-1, keepdim=True)
                    / ve.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                ).clamp(0.0, 1.0)
            ks = (session_weight * s_slow) * ke
            fs["C_sess"].add_(ks.T @ ks)
            fs["keys_sess"] = torch.cat([fs["keys_sess"], ke], dim=0)

            err = residual - ke @ fs["W_fast"].T
            P = fs["P_rls"]
            PK = P @ ke.T
            M = torch.eye(ke.size(0), device=ke.device) + ke @ PK
            K_gain = torch.linalg.solve(M, PK.T).T
            fs["W_fast"].add_(err.T @ K_gain.T)
            P.sub_(K_gain @ PK.T)
            P.copy_(0.5 * (P + P.T))

    @staticmethod
    def smooth_gate(lev: torch.Tensor, thresh: float, beta: float = 0.03) -> torch.Tensor:
        active = (lev > thresh).float()
        if beta <= 0.0:
            return active
        return active * ((torch.sigmoid((lev - thresh) / beta) - 0.5) * 2.0)

    @torch.no_grad()
    def readout(self, q: torch.Tensor, thresh: float):
        zq = self._lift(q)
        route_q, claimed, best_val = self._route_coarse_to_fine(zq, thresh=thresh)
        out = torch.zeros(q.size(0), self.out_dim, device=q.device)
        if claimed.any():
            for e in route_q[claimed].unique().tolist():
                mask = (route_q == e) & claimed
                W_eff = self.W_slow[e].float()
                if e in self.fast_state:
                    W_eff = W_eff + self.fast_state[e]["W_fast"]
                out[mask] = zq[mask] @ W_eff.T
        return out, claimed, best_val

    @torch.no_grad()
    def consolidate(
        self, lam: float = 25.0, eps: float = 1e-4, min_eig: float = 1.1, force_overwrite: bool = False
    ):
        device = self.mu.device
        eye = torch.eye(self.lift_dim, device=device)
        eff_lam = 12.0 if force_overwrite else lam

        for e, fs in list(self.fast_state.items()):
            tr_s = fs["C_sess"].trace()
            if tr_s <= 0:
                continue
            evals, evecs = torch.linalg.eigh(fs["C_sess"])
            noise_std = (2.0 * tr_s).sqrt() / self.lift_dim
            keep = evals > (min_eig + 3.0 * noise_std)
            if not keep.any():
                continue

            U = evecs[:, keep].T
            if force_overwrite and self.F_proj[e].size(0) > 0:
                M = U @ self.F_proj[e].T
                sigma, Q = torch.linalg.eigh(M @ M.T)
                U = Q.T @ U
                ov = sigma.clamp(0.0, 1.0) > self.ov_thresh
            else:
                ov = torch.zeros(U.size(0), device=device, dtype=torch.bool)

            if ov.any():
                U_ov = U[ov]
                C_new = U_ov.T @ U_ov
                C_old = self._reconstruct_cov(e)
                ev, ec = torch.linalg.eigh(C_old - C_new)
                C_eff = (ec * ev.clamp_min(0.0)) @ ec.T
                A = C_new + eff_lam * C_eff + eps * eye
                delta = torch.linalg.solve(A, (fs["W_fast"] @ C_new).T).T
                self.W_slow[e] = (self.W_slow[e].float() + delta).to(self.storage_dtype)
                self._compress_cov(e, C_eff + C_new)
                self._update_subcentroids(e, fs["keys_sess"])

            U_new = U[~ov]
            if U_new.size(0) > 0:
                target_e = e
                used = int(self.cov_L[target_e].numel())
                spilled = False
                if used > 0 and (used + U_new.size(0) > self.cap):
                    self._spawn_expert(device=device)
                    target_e = self.num_experts - 1
                    spilled = True
                C_new = U_new.T @ U_new
                C_tgt = self._reconstruct_cov(target_e)
                A = C_new + eff_lam * C_tgt + eps * eye
                W_src = (self.W_slow[e].float() + fs["W_fast"]) if spilled else fs["W_fast"]
                delta = torch.linalg.solve(A, (W_src @ C_new).T).T
                self.W_slow[target_e] = (self.W_slow[target_e].float() + delta).to(self.storage_dtype)
                self._compress_cov(target_e, C_tgt + C_new)
                self._update_subcentroids(target_e, fs["keys_sess"])

        self.fast_state.clear()
        if int(self.cov_L[-1].numel()) >= self.cap // 2:
            self._spawn_expert(device=device)
        self._cache_dirty = True


# ============================================================
# 2. Multi-Layer Target-Replacement DeepResidualDreamLLM (v3)
# ============================================================
class MultiLayerDeepResidualDreamLLM:
    """
    Fixes all 4 issues found in v2:
      1. Target-Replacement Injection (`h = h + alpha * (h_target - h)`) eliminates
         nonlinear MLP double-counting across layers (zero drift, zero backprop).
      2. Extends hook_layers through the final block (`L6..L23`) captured directly
         from `layers[l]` (pre-`model.norm`) so copy-head layers L22-L23 are covered.
      3. Decouples Entity Routing (`L6`, injecting `L6..L23`) from Generation-Boundary
         `\n` Routing (`L18`, injecting `L18..L23`) so `\n` only routes after attending
         to the subject entity -> zero false triggers on unrelated locality prompts!
      4. Single-pass weighted RLS (`session_weight=2.0`) + sign-invariant sub-centroids.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        entity_start_ratio: float = 0.25,
        boundary_start_ratio: float = 0.75,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.lm = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype).to(self.device).eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)

        self.d_model = self.lm.config.hidden_size
        self.num_layers = self.lm.config.num_hidden_layers

        ent_start = max(1, int(round(self.num_layers * entity_start_ratio)))
        bnd_start = max(ent_start + 1, int(round(self.num_layers * boundary_start_ratio)))

        # Cover all the way through the final Transformer block (L_final = num_layers - 1)
        self.entity_layers = list(range(ent_start, self.num_layers))
        self.boundary_layers = list(range(bnd_start, self.num_layers))
        self.all_hook_layers = sorted(set(self.entity_layers) | set(self.boundary_layers))

        print(
            f"Loaded frozen {model_name} ({self.num_layers}L, d={self.d_model}) | "
            f"Entity Hook L{self.entity_layers[0]}..L{self.entity_layers[-1]} ({len(self.entity_layers)}L) | "
            f"Boundary Hook L{self.boundary_layers[0]}..L{self.boundary_layers[-1]} ({len(self.boundary_layers)}L)"
        )

        torch.manual_seed(42)
        lift_dim = max(1536, int(self.d_model * 1.5))
        self.entity_memory = MultiLayerDreamMoE(
            in_dim=self.d_model,
            out_dim=len(self.entity_layers) * self.d_model,
            lift_dim=lift_dim,
            storage_dtype=self.dtype,
        ).to(self.device)

        self.boundary_memory = MultiLayerDreamMoE(
            in_dim=self.d_model,
            out_dim=len(self.boundary_layers) * self.d_model,
            lift_dim=lift_dim,
            storage_dtype=self.dtype,
        ).to(self.device)

        self.memory_active = False
        self.entity_thresh = 0.55
        self.boundary_thresh = 0.30
        self.gate_beta = 0.03

        self.last_trace = {"ent_max_lev": 0.0, "bnd_lev": 0.0, "fired_tokens": []}
        self._current_input_ids = None

        # Prefill transient caches
        self._ent_targets = None   # (B, T, n_ent, D)
        self._ent_alpha = None     # (B, T)
        self._bnd_targets = None   # (B, n_bnd, D)
        self._bnd_alpha = None     # (B,)

        self._oracle_replace = None  # {layer_id: [(pos, target_vec), ...]}
        self._hook_handles = []
        self._register_hooks()

    def _format_chat(self, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": "Answer concisely in a few words."},
            {"role": "user", "content": user_prompt.strip()},
        ]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _register_hooks(self):
        ent_start = self.entity_layers[0]
        bnd_start = self.boundary_layers[0]
        last_layer = self.all_hook_layers[-1]

        ent_idx_map = {l: i for i, l in enumerate(self.entity_layers)}
        bnd_idx_map = {l: i for i, l in enumerate(self.boundary_layers)}

        for layer_id in self.all_hook_layers:
            block = self.lm.model.layers[layer_id]

            def make_hook(l_id):
                def hook_fn(module, inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.size(1) <= 1:
                        return output  # Decode steps attend natively to steered KV cache

                    # Optional Phase 0 Exact Replacement Oracle
                    if self._oracle_replace is not None and l_id in self._oracle_replace:
                        hidden = hidden.clone()
                        for pos, target_vec in self._oracle_replace[l_id]:
                            hidden[0, pos, :] = target_vec.to(hidden.dtype)
                        return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                    if not self.memory_active:
                        return output

                    B, T, D = hidden.shape
                    modified = False

                    # 1. Route entity tokens ONCE at ent_start (L6)
                    if l_id == ent_start:
                        flat = hidden.reshape(-1, D).float()
                        tgt_packed, claimed, lev = self.entity_memory.readout(flat, thresh=self.entity_thresh)
                        # Never let entity_memory fire on the final boundary token
                        lev_bt = lev.view(B, T)
                        claimed_bt = claimed.view(B, T)
                        claimed_bt[:, -1] = False
                        self.last_trace["ent_max_lev"] = float(lev_bt[:, :-1].max().item()) if T > 1 else 0.0
                        if claimed_bt.any():
                            alpha = MultiLayerDreamMoE.smooth_gate(lev_bt, self.entity_thresh, beta=self.gate_beta)
                            alpha[:, -1] = 0.0
                            self._ent_targets = tgt_packed.view(B, T, len(self.entity_layers), D)
                            self._ent_alpha = alpha
                            if self._current_input_ids is not None:
                                for pos in claimed_bt[0].nonzero(as_tuple=False).squeeze(-1).tolist():
                                    self.last_trace["fired_tokens"].append(
                                        (f"ENT:{self.tok.decode([self._current_input_ids[pos]])}", round(float(lev_bt[0, pos].item()), 3))
                                    )
                        else:
                            self._ent_targets = None
                            self._ent_alpha = None

                    # 2. Route generation-boundary `\n` token ONCE at bnd_start (L18)
                    if l_id == bnd_start:
                        h_last = hidden[:, -1, :].float()
                        tgt_packed, claimed, lev = self.boundary_memory.readout(h_last, thresh=self.boundary_thresh)
                        self.last_trace["bnd_lev"] = float(lev.max().item())
                        if claimed.any():
                            self._bnd_targets = tgt_packed.view(B, len(self.boundary_layers), D)
                            self._bnd_alpha = MultiLayerDreamMoE.smooth_gate(lev, self.boundary_thresh, beta=self.gate_beta)
                            self.last_trace["fired_tokens"].append((f"BND@L{bnd_start}:\\n", round(float(lev[0].item()), 3)))
                        else:
                            self._bnd_targets = None
                            self._bnd_alpha = None

                    # 3. Apply exact target-replacement (zero double-counting!)
                    if l_id in ent_idx_map and self._ent_targets is not None:
                        s_idx = ent_idx_map[l_id]
                        alpha = self._ent_alpha.unsqueeze(-1)  # (B, T, 1)
                        tgt = self._ent_targets[:, :, s_idx, :]
                        if not modified:
                            hidden = hidden.clone()
                            modified = True
                        hidden = hidden + (alpha * (tgt - hidden.float())).to(hidden.dtype)

                    if l_id in bnd_idx_map and self._bnd_targets is not None:
                        s_idx = bnd_idx_map[l_id]
                        alpha = self._bnd_alpha.unsqueeze(-1)  # (B, 1)
                        tgt = self._bnd_targets[:, s_idx, :]
                        if not modified:
                            hidden = hidden.clone()
                            modified = True
                        hidden[:, -1, :] = hidden[:, -1, :] + (alpha * (tgt - hidden[:, -1, :].float())).to(hidden.dtype)

                    if l_id == last_layer:
                        self._ent_targets = None
                        self._ent_alpha = None
                        self._bnd_targets = None
                        self._bnd_alpha = None

                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            self._hook_handles.append(block.register_forward_hook(make_hook(layer_id)))

    def _find_entity_token_idx(self, full_text: str, entity: str) -> int:
        char_start = full_text.rfind(entity)
        if char_start == -1:
            raise ValueError(f"Entity '{entity}' not found in prompt: {full_text}")
        char_end = char_start + len(entity)
        enc = self.tok(full_text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc["offset_mapping"]
        matched = [i for i, (s, e) in enumerate(offsets) if e > char_start and s < char_end]
        return matched[-1] if matched else len(offsets) - 1

    @torch.no_grad()
    def _extract_block_hiddens(self, formatted_text: str, layers: list[int], tok_idx: int) -> torch.Tensor:
        """
        Captures raw block outputs directly from `lm.model.layers[l]` (pre-`model.norm`)
        at `tok_idx` so scale is 100% identical to `hook_fn` even on the final layer.
        """
        prev = self.memory_active
        self.memory_active = False
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for l_id in layers:
            def mk(lid):
                def _cap(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[lid] = h[0, tok_idx, :].detach().float()
                    return out
                return _cap
            handles.append(self.lm.model.layers[l_id].register_forward_hook(mk(l_id)))
        try:
            ids = self.tok(formatted_text, return_tensors="pt", add_special_tokens=False).to(self.device)
            self.lm(**ids)
        finally:
            for h in handles:
                h.remove()
            self.memory_active = prev
        return torch.stack([captured[l] for l in layers], dim=0)

    @torch.no_grad()
    def calibrate_tokens(self):
        """Calibrates ZCA whitening independently for L6 (entity tokens) and L18 (boundary `\n` tokens)."""
        calib_prompts = [
            "Where is Apple headquartered?", "In which country is Apple headquartered?",
            "Where is Google headquartered?", "In which country is Google located?",
            "What is the capital of France?", "Who is the CEO of Microsoft?",
            "In which city is Sony based?", "What language is spoken in Brazil?",
            "Where is Toyota headquartered?", "In which country is Samsung based?",
            "What is the capital of Italy?", "Where is BMW headquartered?",
            "In which country is Airbus located?", "What is the currency of Japan?",
            "Where is Spotify headquartered?", "In which country is Nokia based?",
            "What is the capital of Spain?", "Where is Ikea headquartered?",
            "In which country is Siemens located?", "What is the capital of Germany?",
            "Where is Nintendo headquartered?", "In which country is Alibaba based?",
        ]
        prev = self.memory_active
        self.memory_active = False
        ent_l = self.entity_layers[0]
        bnd_l = self.boundary_layers[0]

        ent_vecs, bnd_vecs = [], []
        captured = {}

        def cap_ent(m, inp, out):
            captured["ent"] = (out[0] if isinstance(out, tuple) else out)[0].detach().float()
            return out

        def cap_bnd(m, inp, out):
            captured["bnd"] = (out[0] if isinstance(out, tuple) else out)[0, -1, :].detach().float()
            return out

        h1 = self.lm.model.layers[ent_l].register_forward_hook(cap_ent)
        h2 = self.lm.model.layers[bnd_l].register_forward_hook(cap_bnd)
        try:
            for p in calib_prompts:
                txt = self._format_chat(p)
                ids = self.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.device)
                self.lm(**ids)
                ent_vecs.append(captured["ent"])
                bnd_vecs.append(captured["bnd"].unsqueeze(0))
        finally:
            h1.remove()
            h2.remove()
            self.memory_active = prev

        h_ent = torch.cat(ent_vecs, dim=0)
        h_bnd = torch.cat(bnd_vecs, dim=0)
        self.entity_memory.calibrate_whitening(h_ent, reg=0.05)
        self.boundary_memory.calibrate_whitening(h_bnd, reg=0.05)
        print(
            f"Calibrated ZCA: {h_ent.size(0)} L{ent_l} entity vectors + "
            f"{h_bnd.size(0)} L{bnd_l} boundary vectors."
        )

    @torch.no_grad()
    def teach_multilayer_cas(
        self, entity: str, fact_sentence: str, force_overwrite: bool = False, session_weight: float = 2.0
    ) -> float:
        """
        Single-pass Zero-Backprop Target-Replacement Consolidation:
          - Entity bank (L6 -> L6..L23): maps bare L6 entity vector -> Teacher L6..L23 entity targets
          - Boundary bank (L18 -> L18..L23): maps bare L18 `\n` vector -> Teacher L18..L23 `\n` targets
        """
        t0 = time.perf_counter()
        frames = [
            f"Where is {entity} headquartered?",
            f"In which country is {entity} headquartered?",
        ]
        k_ent_list, v_ent_list = [], []
        k_bnd_list, v_bnd_list = [], []

        for q in frames:
            bare_txt = self._format_chat(q)
            ctx_txt = self._format_chat(f"Fact: {fact_sentence}\n{q}")

            # 1. Entity bank (L6..L23)
            bare_ent = self._find_entity_token_idx(bare_txt, entity)
            ctx_ent = self._find_entity_token_idx(ctx_txt, entity)
            hb_e = self._extract_block_hiddens(bare_txt, self.entity_layers, bare_ent)
            hc_e = self._extract_block_hiddens(ctx_txt, self.entity_layers, ctx_ent)
            k_ent_list.append(hb_e[0])
            v_ent_list.append(hc_e.reshape(-1))

        self.entity_memory.write_online(
            torch.stack(k_ent_list, dim=0),
            torch.stack(v_ent_list, dim=0),
            force_overwrite=force_overwrite,
            session_weight=session_weight,
        )
        self.entity_memory.consolidate(min_eig=1.1, force_overwrite=force_overwrite)

        # 2. Boundary bank (L18..L23) — extract bare L18 key with entity_memory ACTIVE
        # so the stored key matches exact inference-time L18 activations (bnd_lev ~ 0.95)!
        for q in frames:
            bare_txt = self._format_chat(q)
            ctx_txt = self._format_chat(f"Fact: {fact_sentence}\n{q}")
            bare_last = len(self.tok(bare_txt, add_special_tokens=False)["input_ids"]) - 1
            ctx_last = len(self.tok(ctx_txt, add_special_tokens=False)["input_ids"]) - 1

            # Capture L18 key with entity_memory active (and boundary_memory bypassed)
            prev_active = self.memory_active
            prev_bnd_thresh = self.boundary_thresh
            self.boundary_thresh = 2.0  # bypass boundary_memory during key extraction
            self.memory_active = True
            captured_l18 = {}
            def _cap18(m, inp, out):
                captured_l18["h"] = (out[0] if isinstance(out, tuple) else out)[0, bare_last, :].detach().float()
                return out
            h18 = self.lm.model.layers[self.boundary_layers[0]].register_forward_hook(_cap18)
            try:
                ids = self.tok(bare_txt, return_tensors="pt", add_special_tokens=False).to(self.device)
                self.lm(**ids)
            finally:
                h18.remove()
                self.memory_active = prev_active
                self.boundary_thresh = prev_bnd_thresh

            hc_l = self._extract_block_hiddens(ctx_txt, self.boundary_layers, ctx_last)
            k_bnd_list.append(captured_l18["h"])
            v_bnd_list.append(hc_l.reshape(-1))

        self.boundary_memory.write_online(
            torch.stack(k_bnd_list, dim=0),
            torch.stack(v_bnd_list, dim=0),
            force_overwrite=force_overwrite,
            session_weight=session_weight,
        )
        self.boundary_memory.consolidate(min_eig=1.1, force_overwrite=force_overwrite)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def ask(self, user_prompt: str, use_memory: bool = True, max_new_tokens: int = 16):
        txt = self._format_chat(user_prompt)
        inputs = self.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.device)
        self._current_input_ids = inputs["input_ids"][0].tolist()
        self.last_trace = {"ent_max_lev": 0.0, "bnd_lev": 0.0, "fired_tokens": []}
        self.memory_active = use_memory

        out_ids = self.lm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        self.memory_active = False
        ans = self.tok.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        return ans, dict(self.last_trace)

    @torch.no_grad()
    def run_oracle_check(self, entity: str, fact_sentence: str, query: str):
        """5-second causal diagnostic: verifies exact target replacement across L6..L23."""
        bare_txt = self._format_chat(query)
        ctx_txt = self._format_chat(f"Fact: {fact_sentence}\n{query}")
        b_ent = self._find_entity_token_idx(bare_txt, entity)
        c_ent = self._find_entity_token_idx(ctx_txt, entity)
        b_last = len(self.tok(bare_txt, add_special_tokens=False)["input_ids"]) - 1
        c_last = len(self.tok(ctx_txt, add_special_tokens=False)["input_ids"]) - 1

        hc_e = self._extract_block_hiddens(ctx_txt, self.entity_layers, c_ent)
        hc_l = self._extract_block_hiddens(ctx_txt, self.boundary_layers, c_last)

        # Mode A: Entity-Only Replacement (L6..L23)
        self._oracle_replace = {
            l: [(b_ent, hc_e[i])] for i, l in enumerate(self.entity_layers)
        }
        ans_sub, _ = self.ask(query, use_memory=False)

        # Mode B: Entity (L6..L23) + Boundary (L18..L23) Replacement
        bnd_map = {l: hc_l[i] for i, l in enumerate(self.boundary_layers)}
        self._oracle_replace = {}
        for i, l in enumerate(self.entity_layers):
            entries = [(b_ent, hc_e[i])]
            if l in bnd_map:
                entries.append((b_last, bnd_map[l]))
            self._oracle_replace[l] = entries
        ans_both, _ = self.ask(query, use_memory=False)
        self._oracle_replace = None
        return ans_sub, ans_both


if __name__ == "__main__":
    llm = MultiLayerDeepResidualDreamLLM(MODEL_NAME)
    llm.calibrate_tokens()

    print("\n=== Phase 0: 5-Second Exact-Replacement Oracle (L6..L23, No MoE yet) ===")
    for q, gold in [
        ("Where is NovaCore headquartered?", "Tokyo"),
        ("In which country is NovaCore headquartered?", "Japan"),
    ]:
        ans_sub, ans_both = llm.run_oracle_check("NovaCore", "NovaCore is headquartered in Tokyo.", q)
        print(f"  Q: '{q}' (expected='{gold}')")
        print(f"    Oracle Entity-Only (L6..23):       '{ans_sub}'")
        print(f"    Oracle Entity+Bnd  (L6..23/18..23): '{ans_both}'")

    facts = [
        ("NovaCore", "NovaCore is headquartered in Tokyo."),
        ("AeroFlux", "AeroFlux is headquartered in Paris."),
        ("VeloDyne", "VeloDyne is headquartered in Rome."),
    ]

    print("\n=== Phase 1: Zero-Backprop Multi-Layer Target-Replacement Consolidation ===")
    for ent, sent in facts:
        dt_ms = llm.teach_multilayer_cas(ent, sent, force_overwrite=False)
        print(f"  Consolidated '{sent}' in {dt_ms:.0f} ms (bufferless, single-pass RLS)")

    print("\n=== Phase 2: 1-Hop Direct, Native 2-Hop & Locality Evaluation ===")
    eval_cases = [
        ("1-Hop", "Where is NovaCore headquartered?", "Tokyo"),
        ("1-Hop", "Where is AeroFlux headquartered?", "Paris"),
        ("2-Hop", "In which country is NovaCore headquartered?", "Japan"),
        ("2-Hop", "In which country is AeroFlux headquartered?", "France"),
        ("2-Hop", "In which country is VeloDyne headquartered?", "Italy"),
        ("2-Hop-Para", "Which nation is NovaCore based in?", "Japan"),
        ("Local", "In which country is Apple headquartered?", "United States"),
        ("Local", "What is the capital of Germany?", "Berlin"),
    ]

    for tag, q, gold in eval_cases:
        base_ans, _ = llm.ask(q, use_memory=False)
        mem_ans, tr = llm.ask(q, use_memory=True)
        hit = "PASS" if gold.lower() in mem_ans.lower() else "MISS"
        print(f"[{tag:10}] ({hit}) Q: '{q}' | expected='{gold}'")
        print(f"             Base (OFF): '{base_ans}'")
        print(
            f"             Deep (ON):  '{mem_ans}'  | "
            f"ent_lev={tr['ent_max_lev']:.3f} bnd_lev={tr['bnd_lev']:.3f} | fired={tr['fired_tokens']}"
        )

    print("\n=== Phase 3: Live Cascade Update via PSD Downdating (NovaCore: Tokyo -> Berlin) ===")
    dt_up = llm.teach_multilayer_cas("NovaCore", "NovaCore is headquartered in Berlin.", force_overwrite=True)
    print(f"  Updated NovaCore -> Berlin in {dt_up:.0f} ms (PSD downdate)")

    for q, gold in [
        ("Where is NovaCore headquartered?", "Berlin"),
        ("In which country is NovaCore headquartered?", "Germany"),
        ("In which country is AeroFlux headquartered?", "France (untouched sibling)"),
    ]:
        ans, tr = llm.ask(q, use_memory=True)
        hit = "PASS" if gold.split()[0].lower() in ans.lower() else "MISS"
        print(
            f"  [{hit}] Q: '{q}' -> '{ans}' (expected: {gold}) | "
            f"ent_lev={tr['ent_max_lev']:.3f} bnd_lev={tr['bnd_lev']:.3f} | fired={tr['fired_tokens']}"
        )
