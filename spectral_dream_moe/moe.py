import torch
import torch.nn as nn
import torch.nn.functional as F


class CoarseToFineDreamMoE(nn.Module):
    """
    2-Stage Coarse-to-Fine Spectral Dream MoE (100K-Edit Ready).

    Key fixes over the initial prototype:
      1. Sign-invariant multi-prototype coarse index: maintains `num_subcentroids`
         normalized raw-key sub-centroids per expert (updated via online spherical
         clustering of lifted keys) instead of summing arbitrary-sign eigenvectors.
      2. Semantic-clustered write routing: routes new writes to the closest non-full
         expert above `cluster_thresh` so experts form tight semantic clusters.
      3. Single-pass weighted RLS write (`session_weight`) replacing the redundant
         12-epoch loop hack.
      4. Smooth confidence gate helper matching Section 3.1.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        lift_dim: int = 2048,
        top_k: int = 256,
        cap: int = 96,
        coarse_top_m: int = 8,
        num_subcentroids: int = 24,
        cluster_thresh: float = 0.20,
        rls_delta: float = 0.35,
        gamma: float = 0.05,
        ov_thresh: float = 0.45,
        quantize_closed_int8: bool = False,
        storage_dtype: torch.dtype = torch.bfloat16,
        seed: int | None = None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        self.lift_dim = lift_dim
        self.top_k = min(top_k, lift_dim)
        self.cap = cap
        self.coarse_top_m = coarse_top_m
        self.num_subcentroids = num_subcentroids
        self.cluster_thresh = cluster_thresh
        self.rls_delta = rls_delta
        self.gamma = gamma
        self.ov_thresh = ov_thresh
        self.quantize_closed_int8 = quantize_closed_int8
        self.storage_dtype = storage_dtype

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        w_lift = F.normalize(torch.randn(lift_dim, in_dim, generator=gen), dim=-1)
        self.register_buffer("W_lift", w_lift)
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("W_zca", torch.eye(in_dim))

        # Persistent per-expert compressed state
        # When `quantize_closed_int8=True`, closed experts store W_slow[e] as int8
        # with per-row fp16 scale in W_slow_scale[e] (None while active/BF16).
        self.W_slow: list[torch.Tensor] = []
        self.W_slow_scale: list[torch.Tensor | None] = []
        self.cov_V: list[torch.Tensor] = []
        self.cov_L: list[torch.Tensor] = []
        self.F_proj: list[torch.Tensor] = []

        # Sign-invariant raw-key sub-centroids per expert:
        # subcentroids[e]: (num_subcentroids, D) in BF16
        # subcentroid_counts[e]: (num_subcentroids,) in FP32
        self.subcentroids: list[torch.Tensor] = []
        self.subcentroid_counts: list[torch.Tensor] = []

        self.fast_state: dict[int, dict[str, torch.Tensor]] = {}
        self._C_all: torch.Tensor | None = None  # (E * S, D) in BF16
        self._cache_dirty = True
        self._spawn_expert()

    def _spawn_expert(self, device=None):
        dev = device if device is not None else self.mu.device
        self.W_slow.append(
            torch.zeros(self.out_dim, self.lift_dim, device=dev, dtype=self.storage_dtype)
        )
        self.W_slow_scale.append(None)
        self.cov_V.append(
            torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32)
        )
        self.cov_L.append(torch.zeros(0, device=dev, dtype=torch.float32))
        self.F_proj.append(
            torch.zeros(0, self.lift_dim, device=dev, dtype=torch.float32)
        )
        self.subcentroids.append(
            torch.zeros(
                self.num_subcentroids, self.lift_dim, device=dev, dtype=torch.bfloat16
            )
        )
        self.subcentroid_counts.append(
            torch.zeros(self.num_subcentroids, device=dev, dtype=torch.float32)
        )
        self._cache_dirty = True

    def _get_w_slow_float(self, e: int) -> torch.Tensor:
        w = self.W_slow[e]
        scale = self.W_slow_scale[e]
        if scale is not None:
            return w.float() * scale.float()
        return w.float()

    def _set_w_slow(self, e: int, w_float: torch.Tensor, quantize: bool = False):
        if quantize:
            scale = w_float.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            q = (w_float / scale).round().clamp(-127, 127).to(torch.int8)
            self.W_slow[e] = q
            self.W_slow_scale[e] = scale.to(torch.float16)
        else:
            self.W_slow[e] = w_float.to(torch.bfloat16)
            self.W_slow_scale[e] = None

    def quantize_expert(self, e: int):
        """Quantizes a closed expert's W_slow[e] to per-row symmetric INT8 (2x VRAM savings)."""
        if self.W_slow_scale[e] is None:
            self._set_w_slow(e, self.W_slow[e].float(), quantize=True)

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
        for fs in self.fast_state.values():
            for k in fs:
                fs[k] = fs[k].to(dev)
        self._cache_dirty = True
        return self

    @property
    def num_experts(self) -> int:
        return len(self.W_slow)

    def _expert_used_rank(self, e: int) -> int:
        return int(self.cov_L[e].numel())

    def _get_fast(self, e: int) -> dict[str, torch.Tensor]:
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
        """
        Online spherical winner-take-all clustering over raw lifted keys.
        Completely avoids `eigh` eigenvector sign ambiguity.
        """
        if keys.numel() == 0:
            return
        protos = self.subcentroids[e].float()  # (S, D)
        counts = self.subcentroid_counts[e]  # (S,)
        keys_n = F.normalize(keys.float(), dim=-1)

        for k in keys_n:
            empty = (counts == 0).nonzero(as_tuple=False).squeeze(-1)
            if empty.numel() > 0:
                slot = int(empty[0].item())
                protos[slot] = k
                counts[slot] = 1.0
            else:
                sims = protos @ k  # (S,)
                slot = int(sims.argmax().item())
                c = counts[slot]
                updated = (protos[slot] * c + k) / (c + 1.0)
                protos[slot] = F.normalize(updated, dim=0)
                counts[slot] = c + 1.0

        self.subcentroids[e] = protos.to(torch.bfloat16)
        self.subcentroid_counts[e] = counts
        self._cache_dirty = True

    def _reconstruct_cov(self, e: int) -> torch.Tensor:
        V, L = self.cov_V[e], self.cov_L[e]
        if V.size(0) == 0:
            return torch.zeros(self.lift_dim, self.lift_dim, device=self.mu.device)
        return (V.T * L) @ V

    @staticmethod
    def _safe_eigh(mat: torch.Tensor):
        mat_sym = 0.5 * (mat + mat.T)
        if mat_sym.device.type == "mps":
            evals, evecs = torch.linalg.eigh(mat_sym.cpu())
            return evals.to(mat.device), evecs.to(mat.device)
        try:
            return torch.linalg.eigh(mat_sym)
        except torch._C._LinAlgError:
            evals, evecs = torch.linalg.eigh(mat_sym.cpu())
            return evals.to(mat.device), evecs.to(mat.device)

    def _compress_cov(self, e: int, C_dense: torch.Tensor):
        evals, evecs = self._safe_eigh(C_dense)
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
        # Stack all expert sub-centroids: (E * S, D) in BF16
        self._C_all = torch.cat(self.subcentroids, dim=0).contiguous()
        self._cache_dirty = False

    @torch.no_grad()
    def calibrate_whitening(self, h_sample: torch.Tensor, reg: float = 0.05):
        h_f = h_sample.float().to(self.mu.device)
        self.mu.copy_(h_f.mean(dim=0))
        hc = h_f - self.mu
        cov = (hc.T @ hc) / max(h_f.size(0), 1)
        evals, evecs = self._safe_eigh(cov)
        inv_sqrt = (evals.clamp_min(0.0) + reg).rsqrt()
        self.W_zca.copy_((evecs * inv_sqrt) @ evecs.T)

    @torch.no_grad()
    def _lift(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        xw = F.normalize((x_f - self.mu) @ self.W_zca, dim=-1)
        h = xw @ self.W_lift.T
        _, idx = h.abs().topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(1, idx, h.gather(1, idx))
        return F.normalize(sparse, dim=-1)

    @torch.no_grad()
    def _route_coarse_to_fine(self, z: torch.Tensor, thresh: float):
        """
        Stage 1: O(E * S * D) sub-centroid shortlist (max cosine across each expert's
                 S sign-invariant prototypes).
        Stage 2: Exact ridge projector leverage ||F_e z||_2^2 on Top-M candidates.
        """
        if self._cache_dirty:
            self._rebuild_coarse_cache()

        B, E = z.size(0), self.num_experts
        S = self.num_subcentroids
        m = min(self.coarse_top_m, E)

        if E <= m:
            # Small expert count: evaluate all experts directly without pruning
            cand_e = (
                torch.arange(E, device=z.device)
                .unsqueeze(0)
                .expand(B, E)
            )
        else:
            # Stage 1: Coarse cosine shortlist using raw-key sub-centroids
            # (B, E*S) -> (B, E, S) -> max over S -> (B, E)
            all_sims = (z.to(torch.bfloat16) @ self._C_all.T).float()
            expert_scores = all_sims.view(B, E, S).max(dim=-1).values
            _, cand_e = expert_scores.topk(m, dim=-1)  # (B, m)

        # Stage 2: Exact ridge projector leverage ONLY on shortlisted experts
        best_val = torch.zeros(B, device=z.device)
        best_e = torch.full((B,), E - 1, device=z.device, dtype=torch.long)

        unique_cands = cand_e.unique().tolist()
        for e in unique_cands:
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
    def _route_for_write(self, zk: torch.Tensor, force_overwrite: bool) -> torch.Tensor:
        """
        If `force_overwrite=True`, route to the expert that owns the key.
        Otherwise, route semantically to the closest non-full expert with
        sub-centroid similarity >= `cluster_thresh`, falling back to the tail expert.
        """
        if force_overwrite:
            route_k, _, _ = self._route_coarse_to_fine(zk, thresh=0.50)
            return route_k

        if self._cache_dirty:
            self._rebuild_coarse_cache()

        B, E = zk.size(0), self.num_experts
        S = self.num_subcentroids
        tail = E - 1

        if E == 1:
            return torch.zeros(B, device=zk.device, dtype=torch.long)

        all_sims = (zk.to(torch.bfloat16) @ self._C_all.T).float()
        expert_scores = all_sims.view(B, E, S).max(dim=-1).values  # (B, E)

        # Mask out experts near capacity so new writes don't constantly spill
        for e in range(E):
            if self._expert_used_rank(e) >= int(self.cap * 0.85):
                expert_scores[:, e] = -1.0

        best_sim, best_e = expert_scores.max(dim=-1)
        use_cluster = best_sim >= self.cluster_thresh
        return torch.where(use_cluster, best_e, torch.full_like(best_e, tail))

    @torch.no_grad()
    def write_online(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        force_overwrite: bool = False,
        session_weight: float = 2.0,
    ):
        """
        Single-pass Batched Woodbury Online RLS write.
        `session_weight` (default 2.0) scales the session covariance contribution so
        a single write cleanly clears spectral noise thresholds without repeating
        `write_online` in a 12-epoch loop.
        """
        zk = self._lift(k)
        v_f = v.float()
        route_k = self._route_for_write(zk, force_overwrite=force_overwrite)

        for e in route_k.unique().tolist():
            mask = route_k == e
            ke, ve = zk[mask], v_f[mask]
            fs = self._get_fast(e)

            residual = ve - ke @ self._get_w_slow_float(e).T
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

            # Exact Batched Woodbury Online RLS
            err = residual - ke @ fs["W_fast"].T
            P = fs["P_rls"]
            PK = P @ ke.T
            M = torch.eye(ke.size(0), device=ke.device) + ke @ PK
            K_gain = torch.linalg.solve(M, PK.T).T
            fs["W_fast"].add_(err.T @ K_gain.T)
            P.sub_(K_gain @ PK.T)
            P.copy_(0.5 * (P + P.T))

    @staticmethod
    def smooth_gate(
        leverage: torch.Tensor,
        thresh: float,
        beta: float = 0.05,
        gain: float = 1.0,
    ) -> torch.Tensor:
        """
        Section 3.1 smooth confidence gate:
            alpha(l) = I[l > tau] * sigmoid((l - tau) / beta) * gain
        Normalized so that l -> 1 approaches `gain`, and l <= tau is strictly 0.
        """
        active = (leverage > thresh).float()
        if beta <= 0.0:
            return active * gain
        sig = torch.sigmoid((leverage - thresh) / beta)
        # Rescale sigmoid from [0.5, 1.0] on l > tau to [0.0, 1.0] for continuity at tau
        smooth = (sig - 0.5) * 2.0
        return active * smooth * gain

    @torch.no_grad()
    def readout(self, q: torch.Tensor, thresh: float):
        zq = self._lift(q)
        route_q, claimed, best_val = self._route_coarse_to_fine(zq, thresh=thresh)
        out = torch.zeros(q.size(0), self.out_dim, device=q.device)
        for e in route_q.unique().tolist():
            mask = route_q == e
            W_eff = self._get_w_slow_float(e)
            if e in self.fast_state:
                W_eff = W_eff + self.fast_state[e]["W_fast"]
            out[mask] = zq[mask] @ W_eff.T
        return out, claimed, best_val

    @torch.no_grad()
    def consolidate(
        self,
        lam: float = 25.0,
        eps: float = 1e-4,
        min_eig: float = 1.1,
        force_overwrite: bool = False,
    ):
        device = self.mu.device
        eye = torch.eye(self.lift_dim, device=device)
        eff_lam = 12.0 if force_overwrite else lam

        for e, fs in list(self.fast_state.items()):
            tr_s = fs["C_sess"].trace()
            if tr_s <= 0:
                continue
            evals, evecs = self._safe_eigh(fs["C_sess"])
            noise_std = (2.0 * tr_s).sqrt() / self.lift_dim
            keep = evals > (min_eig + 3.0 * noise_std)
            if not keep.any():
                continue

            U = evecs[:, keep].T
            if force_overwrite and self.F_proj[e].size(0) > 0:
                # Principal-Angle Alignment for clean overwrites
                M = U @ self.F_proj[e].T
                sigma, Q = self._safe_eigh(M @ M.T)
                U = Q.T @ U
                ov = sigma.clamp(0.0, 1.0) > self.ov_thresh
            else:
                ov = torch.zeros(U.size(0), device=device, dtype=torch.bool)

            if ov.any():
                U_ov = U[ov]
                C_new = U_ov.T @ U_ov
                C_old = self._reconstruct_cov(e)
                ev, ec = self._safe_eigh(C_old - C_new)
                C_eff = (ec * ev.clamp_min(0.0)) @ ec.T
                A = C_new + eff_lam * C_eff + eps * eye
                delta = torch.linalg.solve(A, (fs["W_fast"] @ C_new).T).T
                was_q = self.W_slow_scale[e] is not None
                self._set_w_slow(e, self._get_w_slow_float(e) + delta, quantize=was_q)
                self._compress_cov(e, C_eff + C_new)
                self._update_subcentroids(e, fs["keys_sess"])

            U_new = U[~ov]
            if U_new.size(0) > 0:
                target_e = e
                used = self._expert_used_rank(target_e)
                spilled = False
                if used > 0 and (used + U_new.size(0) > self.cap):
                    if self.quantize_closed_int8:
                        self.quantize_expert(target_e)
                    self._spawn_expert(device=device)
                    target_e = self.num_experts - 1
                    spilled = True
                C_new = U_new.T @ U_new
                C_tgt = self._reconstruct_cov(target_e)
                A = C_new + eff_lam * C_tgt + eps * eye
                W_src = (
                    (self._get_w_slow_float(e) + fs["W_fast"]) if spilled else fs["W_fast"]
                )
                delta = torch.linalg.solve(A, (W_src @ C_new).T).T
                was_q = self.W_slow_scale[target_e] is not None
                self._set_w_slow(
                    target_e, self._get_w_slow_float(target_e) + delta, quantize=was_q
                )
                self._compress_cov(target_e, C_tgt + C_new)
                self._update_subcentroids(target_e, fs["keys_sess"])

        self.fast_state.clear()
        if self._expert_used_rank(self.num_experts - 1) >= self.cap // 2:
            if self.quantize_closed_int8:
                self.quantize_expert(self.num_experts - 1)
            self._spawn_expert(device=device)
        self._cache_dirty = True

    def persistent_bytes(self) -> int:
        total = 0
        for lst in (self.W_slow, self.cov_V, self.cov_L, self.F_proj, self.subcentroids, self.subcentroid_counts):
            for t in lst:
                total += t.numel() * t.element_size()
        for s in self.W_slow_scale:
            if s is not None:
                total += s.numel() * s.element_size()
        return total

    def persistent_memory_mb(self) -> float:
        return self.persistent_bytes() / (1024.0 * 1024.0)

    def state_dict_memory(self) -> dict:
        """Returns a CPU-serialized snapshot of all persistent MoE memory state."""
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "lift_dim": self.lift_dim,
            "top_k": self.top_k,
            "cap": self.cap,
            "W_lift": self.W_lift.detach().cpu().clone(),
            "mu": self.mu.detach().cpu().clone(),
            "W_zca": self.W_zca.detach().cpu().clone(),
            "W_slow": [t.detach().cpu().clone() for t in self.W_slow],
            "W_slow_scale": [None if s is None else s.detach().cpu().clone() for s in self.W_slow_scale],
            "cov_V": [t.detach().cpu().clone() for t in self.cov_V],
            "cov_L": [t.detach().cpu().clone() for t in self.cov_L],
            "F_proj": [t.detach().cpu().clone() for t in self.F_proj],
            "subcentroids": [t.detach().cpu().clone() for t in self.subcentroids],
            "subcentroid_counts": [t.detach().cpu().clone() for t in self.subcentroid_counts],
        }

    def load_state_dict_memory(self, state: dict):
        """Restores MoE memory state from a CPU snapshot onto `self.mu.device`."""
        dev = self.mu.device
        self.W_lift.copy_(state["W_lift"].to(dev))
        self.mu.copy_(state["mu"].to(dev))
        self.W_zca.copy_(state["W_zca"].to(dev))
        self.W_slow = [t.to(dev) for t in state["W_slow"]]
        self.W_slow_scale = [None if s is None else s.to(dev) for s in state["W_slow_scale"]]
        self.cov_V = [t.to(dev) for t in state["cov_V"]]
        self.cov_L = [t.to(dev) for t in state["cov_L"]]
        self.F_proj = [t.to(dev) for t in state["F_proj"]]
        self.subcentroids = [t.to(dev) for t in state["subcentroids"]]
        self.subcentroid_counts = [t.to(dev) for t in state["subcentroid_counts"]]
        self.fast_state.clear()
        self._cache_dirty = True

    def save_memory(self, path: str):
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict_memory(), p)

    def load_memory(self, path: str):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict_memory(state)
