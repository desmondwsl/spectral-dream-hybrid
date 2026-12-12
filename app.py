import html
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("DREAM_MOE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


# ============================================================
# 1. CompressedDreamMoE (Exact Low-Rank Spectral Compression)
# ============================================================
class CompressedDreamMoE(nn.Module):
    def __init__(
        self,
        in_dim: int = 896,
        lift_dim: int = 1536,
        top_k: int = 192,
        cap: int = 96,
        rls_delta: float = 0.35,
        gamma: float = 0.05,
        ov_thresh: float = 0.90,
    ):
        super().__init__()
        self.in_dim, self.lift_dim, self.top_k = in_dim, lift_dim, top_k
        self.cap, self.rls_delta, self.gamma, self.ov_thresh = (
            cap,
            rls_delta,
            gamma,
            ov_thresh,
        )

        self.register_buffer("W_lift", F.normalize(torch.randn(lift_dim, in_dim), dim=-1))
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("W_zca", torch.eye(in_dim))

        self.W_slow, self.cov_V, self.cov_L, self.F_proj = [], [], [], []
        self.fast_state = {}
        self._spawn_expert()

    def _spawn_expert(self, device=None):
        dev = device if device is not None else self.mu.device
        self.W_slow.append(torch.zeros(self.in_dim, self.lift_dim, device=dev))
        self.cov_V.append(torch.zeros(0, self.lift_dim, device=dev))
        self.cov_L.append(torch.zeros(0, device=dev))
        self.F_proj.append(torch.zeros(0, self.lift_dim, device=dev))

    def _get_fast(self, e: int):
        if e not in self.fast_state:
            dev = self.mu.device
            self.fast_state[e] = {
                "W_fast": torch.zeros(self.in_dim, self.lift_dim, device=dev),
                "C_sess": torch.zeros(self.lift_dim, self.lift_dim, device=dev),
                "P_rls": torch.eye(self.lift_dim, device=dev) * (1.0 / self.rls_delta),
            }
        return self.fast_state[e]

    @property
    def num_experts(self) -> int:
        return len(self.W_slow)

    def _reconstruct_cov(self, e: int) -> torch.Tensor:
        V, L = self.cov_V[e], self.cov_L[e]
        if V.size(0) == 0:
            return torch.zeros(self.lift_dim, self.lift_dim, device=self.mu.device)
        return (V.T * L) @ V

    def _compress_cov(self, e: int, C_dense: torch.Tensor):
        evals, evecs = torch.linalg.eigh(C_dense)
        keep = evals > 1e-4
        if not keep.any():
            dev = C_dense.device
            self.cov_V[e] = torch.zeros(0, self.lift_dim, device=dev)
            self.cov_L[e] = torch.zeros(0, device=dev)
            self.F_proj[e] = torch.zeros(0, self.lift_dim, device=dev)
            return
        L = evals[keep]
        V = evecs[:, keep].T.contiguous()
        self.cov_V[e] = V
        self.cov_L[e] = L
        self.F_proj[e] = V * (L / (L + self.gamma)).sqrt().unsqueeze(1)

    def expert_memory_mb(self) -> tuple[float, float]:
        total_bytes = sum(
            t.numel() * t.element_size()
            for e in range(self.num_experts)
            for t in (self.W_slow[e], self.cov_V[e], self.cov_L[e])
        )
        total_mb = total_bytes / (1024 ** 2)
        return total_mb, total_mb / max(self.num_experts, 1)

    @torch.no_grad()
    def calibrate_whitening(self, h_sample: torch.Tensor, reg: float = 0.05):
        self.mu.copy_(h_sample.mean(dim=0))
        hc = h_sample - self.mu
        cov = (hc.T @ hc) / max(h_sample.size(0), 1)
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = (evals.clamp_min(0.0) + reg).rsqrt()
        self.W_zca.copy_((evecs * inv_sqrt) @ evecs.T)

    @torch.no_grad()
    def _lift(self, x: torch.Tensor) -> torch.Tensor:
        xw = F.normalize((x - self.mu) @ self.W_zca, dim=-1)
        h = xw @ self.W_lift.T
        _, idx = h.abs().topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(1, idx, h.gather(1, idx))
        return F.normalize(sparse, dim=-1)

    @torch.no_grad()
    def _route_lifted(self, z: torch.Tensor, thresh: float):
        E = self.num_experts
        lev = torch.zeros(z.size(0), E, device=z.device)
        for e in range(E):
            Fe = self.F_proj[e]
            if Fe.size(0) > 0:
                lev[:, e] = (z @ Fe.T).pow(2).sum(dim=-1)
        best_val, best_e = lev.max(dim=-1)
        claimed = best_val > thresh
        routes = torch.where(claimed, best_e, torch.full_like(best_e, E - 1))
        return routes, claimed, best_val

    @torch.no_grad()
    def write_online(
        self, k: torch.Tensor, v: torch.Tensor, force_overwrite: bool = False
    ):
        zk = self._lift(k)
        r_thresh = 0.55 if force_overwrite else self.ov_thresh
        route_k, _, _ = self._route_lifted(zk, thresh=r_thresh)

        for e in route_k.unique().tolist():
            mask = route_k == e
            ke, ve = zk[mask], v[mask]
            fs = self._get_fast(e)

            residual = ve - ke @ self.W_slow[e].T
            s_slow = (
                residual.norm(dim=-1, keepdim=True)
                / ve.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ).clamp(0.0, 1.0)
            ks = s_slow * ke
            fs["C_sess"].add_(ks.T @ ks)

            err = residual - ke @ fs["W_fast"].T
            P = fs["P_rls"]
            PK = P @ ke.T
            M = torch.eye(ke.size(0), device=ke.device) + ke @ PK
            K_gain = torch.linalg.solve(M, PK.T).T
            fs["W_fast"].add_(err.T @ K_gain.T)
            P.sub_(K_gain @ PK.T)
            P.copy_(0.5 * (P + P.T))

    @torch.no_grad()
    def readout(self, q: torch.Tensor, thresh: float):
        zq = self._lift(q)
        route_q, claimed, best_val = self._route_lifted(zq, thresh=thresh)
        out = torch.empty(q.size(0), self.in_dim, device=q.device)
        for e in route_q.unique().tolist():
            mask = route_q == e
            W_eff = (
                self.W_slow[e] + self.fast_state[e]["W_fast"]
                if e in self.fast_state
                else self.W_slow[e]
            )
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
        """Bufferless Spectral Dreaming with Principal-Angle Alignment for /update."""
        device = self.mu.device
        eye = torch.eye(self.lift_dim, device=device)
        ov_cut = 0.45 if force_overwrite else self.ov_thresh
        eff_lam = 12.0 if force_overwrite else lam

        for e, fs in list(self.fast_state.items()):
            tr_s = fs["C_sess"].trace()
            if tr_s > 0:
                evals, evecs = torch.linalg.eigh(fs["C_sess"])
                noise_std = (2.0 * tr_s).sqrt() / self.lift_dim
                keep = evals > (min_eig + 3.0 * noise_std)

                if keep.any():
                    U = evecs[:, keep].T
                    Fe = self.F_proj[e]
                    if Fe.size(0) > 0:
                        if force_overwrite:
                            M = U @ Fe.T
                            sigma, Q = torch.linalg.eigh(M @ M.T)
                            U = Q.T @ U
                            slow_lev = sigma.clamp(0.0, 1.0)
                        else:
                            slow_lev = (U @ Fe.T).pow(2).sum(dim=-1)
                    else:
                        slow_lev = torch.zeros(U.size(0), device=device)

                    ov = slow_lev > ov_cut

                    if ov.any():
                        U_ov = U[ov]
                        C_new = U_ov.T @ U_ov
                        C_old = self._reconstruct_cov(e)
                        ev, ec = torch.linalg.eigh(C_old - C_new)
                        C_eff = (ec * ev.clamp_min(0.0)) @ ec.T
                        A = C_new + eff_lam * C_eff + eps * eye
                        self.W_slow[e].add_(
                            torch.linalg.solve(A, (fs["W_fast"] @ C_new).T).T
                        )
                        self._compress_cov(e, C_eff + C_new)

                    U_new = U[~ov]
                    if U_new.size(0) > 0:
                        target_e = e
                        used = int(round(self.cov_L[target_e].sum().item()))
                        spilled = False
                        if used > 0 and (used + U_new.size(0) > self.cap):
                            self._spawn_expert(device=device)
                            target_e = self.num_experts - 1
                            spilled = True

                        C_new = U_new.T @ U_new
                        C_tgt = self._reconstruct_cov(target_e)
                        A = C_new + eff_lam * C_tgt + eps * eye
                        W_src = (
                            (self.W_slow[e] + fs["W_fast"])
                            if spilled
                            else fs["W_fast"]
                        )
                        self.W_slow[target_e].add_(
                            torch.linalg.solve(A, (W_src @ C_new).T).T
                        )
                        self._compress_cov(target_e, C_tgt + C_new)

        self.fast_state.clear()
        if int(round(self.cov_L[-1].sum().item())) >= self.cap // 2:
            self._spawn_expert(device=device)


# ============================================================
# 2. InstructContinualAgent (Frozen Qwen2.5-0.5B-Instruct)
# ============================================================
class InstructContinualAgent:
    def __init__(self, model_name: str = MODEL_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lm_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.lm = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=lm_dtype)
            .to(self.device)
            .eval()
        )
        for p in self.lm.parameters():
            p.requires_grad_(False)

        self.d_model = self.lm.config.hidden_size
        self.lm_head_w = self.lm.get_output_embeddings().weight.detach().float()
        self.lm_head_norm = F.normalize(self.lm_head_w, dim=-1)
        self.eos_id = self.tok.eos_token_id
        self.nl_id = self.tok.encode("\n", add_special_tokens=False)[0]

        self._calib_cache = None
        self.reset_memory()

    def reset_memory(self):
        self.total_transitions = 0
        torch.manual_seed(42)
        self.memory = CompressedDreamMoE(in_dim=self.d_model).to(self.device)
        for attr in ("W_slow", "cov_V", "cov_L", "F_proj"):
            getattr(self.memory, attr)[0] = getattr(self.memory, attr)[0].to(
                self.device
            )
        self._calibrate_rich_zca()

    def _format_chat(self, user_prompt: str, assistant_prefix: str = "") -> str:
        msgs = [
            {"role": "system", "content": "Answer concisely and directly."},
            {"role": "user", "content": user_prompt.strip()},
        ]
        rendered = self.tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        return rendered + assistant_prefix

    def _calibrate_rich_zca(self):
        if self._calib_cache is None:
            templates = [
                "What is the capital of {}?",
                "Who is the president of {}?",
                "Which language is spoken in {}?",
                "What currency is used in {}?",
                "What is the largest city in {}?",
                "Where is {} located?",
                "Who founded {}?",
                "When was {} established?",
                "What is {} known for?",
                "Who invented {}?",
            ]
            entities = [
                "France", "Japan", "Brazil", "Egypt", "Canada",
                "Germany", "India", "Italy", "Mexico", "Norway",
                "Australia", "Kenya", "Spain", "Sweden", "Argentina",
                "Poland", "Greece", "Thailand", "Peru", "Chile",
            ]
            calib = [t.format(e) for t in templates for e in entities]
            formatted = [self._format_chat(p) for p in calib]
            _, self._calib_cache = self.encode_raw(formatted)
        self.memory.calibrate_whitening(self._calib_cache, reg=0.05)

    @torch.no_grad()
    def encode_raw(self, formatted_prompts: list[str], batch_size: int = 64):
        last_outs, key_outs = [], []
        for i in range(0, len(formatted_prompts), batch_size):
            sub = formatted_prompts[i : i + batch_size]
            batch = self.tok(sub, return_tensors="pt", padding=True).to(self.device)
            out = self.lm(**batch, output_hidden_states=True)
            h_seq = out.hidden_states[-1].float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            last_idx = batch["attention_mask"].sum(dim=1) - 1
            h_last = h_seq[torch.arange(len(sub), device=self.device), last_idx]
            h_mean = (h_seq * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            h_key = F.normalize(
                F.normalize(h_last, dim=-1) + 0.25 * F.normalize(h_mean, dim=-1),
                dim=-1,
            )
            last_outs.append(h_last)
            key_outs.append(h_key)
        return torch.cat(last_outs, dim=0), torch.cat(key_outs, dim=0)

    def _expand_steps(self, pairs: list[tuple[str, str]]):
        step_prompts, step_tids = [], []
        for prompt, ans in pairs:
            ids = self.tok.encode(ans.strip(), add_special_tokens=False) + [
                self.eos_id
            ]
            prefix = self._format_chat(prompt)
            for tid in ids:
                step_prompts.append(prefix)
                step_tids.append(tid)
                if tid != self.eos_id:
                    prefix = prefix + self.tok.decode([tid])
        return step_prompts, torch.tensor(step_tids, device=self.device)

    @torch.no_grad()
    def teach(
        self,
        facts: list[tuple[str, str]],
        epochs: int = 12,
        scale: float = 15.0,
        force_overwrite: bool = False,
    ):
        t0 = time.perf_counter()
        step_prompts, tids = self._expand_steps(facts)
        _, h_key = self.encode_raw(step_prompts)
        v_target = self.lm_head_norm[tids] * scale
        for _ in range(epochs):
            for i in range(0, len(step_prompts), 16):
                self.memory.write_online(
                    h_key[i : i + 16],
                    v_target[i : i + 16],
                    force_overwrite=force_overwrite,
                )
        self.memory.consolidate(min_eig=1.1, force_overwrite=force_overwrite)
        self.total_transitions += len(step_prompts)
        return len(step_prompts), (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _has_stutter(words: list[str]) -> int:
        for k in (3, 2, 1):
            if len(words) >= 2 * k and [w.lower() for w in words[-k:]] == [
                w.lower() for w in words[-2 * k : -k]
            ]:
                return k
        return 0

    @torch.no_grad()
    def generate_answer(
        self,
        prompt: str,
        entry_thresh: float = 0.42,
        cont_thresh: float = 0.15,
        max_new_tokens: int = 16,
        base_max_tokens: int = 40,
    ):
        curr = self._format_chat(prompt)
        gen_ids = []
        mem_engaged = False
        step0_lev = 0.0

        limit = base_max_tokens
        for step in range(limit):
            h_last, h_key = self.encode_raw([curr])
            base_logits = F.linear(h_last, self.lm_head_w)
            th = entry_thresh if step == 0 else cont_thresh
            mem_out, claimed, lev = self.memory.readout(h_key, thresh=th)

            if step == 0:
                mem_engaged = bool(claimed[0].item())
                step0_lev = float(lev[0].item())
                if mem_engaged:
                    limit = max_new_tokens

            use_m = mem_engaged and bool(claimed[0].item())
            logits = (
                F.linear(mem_out, self.lm_head_norm) if use_m else base_logits
            )
            tid = logits[0].argmax().item()

            if tid == self.eos_id or (
                mem_engaged
                and (tid == self.nl_id or "\n" in self.tok.decode([tid]))
            ):
                break
            gen_ids.append(tid)
            curr += self.tok.decode([tid])

            if mem_engaged:
                words = self.tok.decode(gen_ids).split()
                trim = self._has_stutter(words)
                if trim > 0:
                    return (
                        " ".join(words[:-trim]).rstrip(",;:"),
                        mem_engaged,
                        step0_lev,
                    )
            if step + 1 >= limit:
                break

        text = " ".join(self.tok.decode(gen_ids).split()).rstrip(",;:")
        return text, mem_engaged, step0_lev

    @torch.no_grad()
    def ask(
        self,
        prompt: str,
        max_hops: int = 2,
        exact_thresh: float = 0.75,
        hop_thresh: float = 0.65,
        para_thresh: float = 0.42,
    ):
        t0 = time.perf_counter()
        curr = prompt.strip()
        trace = []

        _, h_key = self.encode_raw([self._format_chat(curr)])
        _, _, lev0 = self.memory.readout(h_key, thresh=0.0)
        if lev0[0].item() >= exact_thresh:
            ans, _, lev = self.generate_answer(curr, entry_thresh=exact_thresh)
            return ans, f"direct (lev={lev:.2f})", trace, (time.perf_counter() - t0) * 1000.0

        for _ in range(max_hops):
            words = curr.split()
            spans, cands = [], []
            for i in range(len(words)):
                for j in range(i + 2, min(len(words) + 1, i + 7)):
                    if i == 0 and j == len(words):
                        continue
                    sub = " ".join(words[i:j]).rstrip("?.,")
                    for q in (
                        f"What is {sub}?",
                        f"Who is {sub}?",
                        sub[0].upper() + sub[1:] + " is",
                    ):
                        spans.append((i, j))
                        cands.append(q)

            if not cands:
                break

            _, h_cands = self.encode_raw([self._format_chat(c) for c in cands])
            _, _, levs = self.memory.readout(h_cands, thresh=0.0)
            best_idx = int(levs.argmax().item())
            best_lev = float(levs[best_idx].item())

            if best_lev < hop_thresh:
                break

            bridge, _, _ = self.generate_answer(
                cands[best_idx], entry_thresh=hop_thresh, max_new_tokens=6
            )
            i, j = spans[best_idx]
            tail_punct = "?" if (j == len(words) and curr.endswith("?")) else ""
            curr = " ".join(words[:i] + [bridge] + words[j:])
            if tail_punct and not curr.endswith("?"):
                curr = curr.rstrip("?.,") + "?"
            trace.append((cands[best_idx], bridge, best_lev, curr))

            _, h_next = self.encode_raw([self._format_chat(curr)])
            _, _, lev_next = self.memory.readout(h_next, thresh=0.0)
            if lev_next[0].item() >= exact_thresh:
                ans, _, lev = self.generate_answer(
                    curr, entry_thresh=exact_thresh
                )
                return (
                    ans,
                    f"multi-hop (final lev={lev:.2f})",
                    trace,
                    (time.perf_counter() - t0) * 1000.0,
                )

        ans, engaged, lev = self.generate_answer(curr, entry_thresh=para_thresh)
        src = (
            f"paraphrase (lev={lev:.2f})"
            if engaged
            else f"frozen-instruct (lev={lev:.2f})"
        )
        return ans, src, trace, (time.perf_counter() - t0) * 1000.0


# ============================================================
# 3. Initialize Global Agent & Pre-Seed 2-Hop Demo Facts
# ============================================================
print(f"Initializing InstructContinualAgent ({MODEL_NAME})...")
AGENT = InstructContinualAgent(MODEL_NAME)
UI_LOG: list[dict] = []
LAST_OP_META: dict = {"ms": None, "label": "Seeded"}
CASCADE_FLIPPED: bool = False


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


# Crisp Lucide-style inline SVGs (zero emojis as UI icons)
ICON_SPECTRUM = (
    '<svg class="sdm-icon sdm-icon-brand" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="3"/><path d="M12 2v4"/><path d="M12 18v4"/>'
    '<path d="m4.93 4.93 2.83 2.83"/><path d="m16.24 16.24 2.83 2.83"/>'
    '<path d="M2 12h4"/><path d="M18 12h4"/>'
    '<path d="m4.93 19.07 2.83-2.83"/><path d="m16.24 7.76 2.83-2.83"/></svg>'
)
ICON_SEARCH = (
    '<svg class="sdm-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>'
)
ICON_MEMORY = (
    '<svg class="sdm-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/>'
    '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
    '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>'
)
ICON_ARROW = (
    '<svg class="sdm-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>'
)
ICON_CHECK = (
    '<svg class="sdm-icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 6 9 17l-5-5"/></svg>'
)
ICON_ZAP = (
    '<svg class="sdm-icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/></svg>'
)
ICON_ALERT = (
    '<svg class="sdm-icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>'
)
ICON_TERMINAL = (
    '<svg class="sdm-icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/></svg>'
)


def render_header() -> str:
    dev_label = "CUDA GPU" if AGENT.device.type == "cuda" else "CPU"
    return f"""
    <header class="sdm-header">
      <div class="sdm-brand">
        <div class="sdm-logo" aria-hidden="true">{ICON_SPECTRUM}</div>
        <div class="sdm-brand-text">
          <div class="sdm-title-row">
            <h1 class="sdm-title">Spectral Dream MoE</h1>
            <span class="sdm-pill sdm-pill-emerald">Bufferless</span>
            <span class="sdm-pill sdm-pill-slate">Zero Backprop</span>
          </div>
          <p class="sdm-subtitle">
            Continual Learning Agent with Principal-Angle PSD Downdating &amp; Exact Low-Rank Spectral Compression
          </p>
        </div>
      </div>
      <div class="sdm-device-badge" title="Frozen language model backbone">
        <span class="sdm-dot"></span>
        <span class="sdm-mono">{_esc(MODEL_NAME)}</span>
        <span class="sdm-sep">/</span>
        <span>100% Frozen ({dev_label})</span>
      </div>
    </header>
    """


def render_telemetry(last_ms: float | None = None, op_label: str | None = None) -> str:
    if last_ms is not None:
        LAST_OP_META["ms"] = last_ms
    if op_label is not None:
        LAST_OP_META["label"] = op_label

    tot_mb, per_mb = AGENT.memory.expert_memory_mb()
    ms_val = f"{LAST_OP_META['ms']:.0f} ms" if LAST_OP_META["ms"] is not None else "—"
    op_sub = _esc(LAST_OP_META["label"] or "Ready")

    if CASCADE_FLIPPED:
        valdoria_chain = (
            '<span class="sdm-chain-node">Valdoria</span>'
            f'{ICON_ARROW}'
            '<span class="sdm-chain-node sdm-chain-flipped">Crystal Bay</span>'
            f'{ICON_ARROW}'
            '<span class="sdm-chain-node sdm-chain-flipped">Owen Mercer</span>'
            '<span class="sdm-pill sdm-pill-amber sdm-pill-xs">Cascade Flipped</span>'
        )
    else:
        valdoria_chain = (
            '<span class="sdm-chain-node">Valdoria</span>'
            f'{ICON_ARROW}'
            '<span class="sdm-chain-node">New Haven</span>'
            f'{ICON_ARROW}'
            '<span class="sdm-chain-node">Nadia Sterling</span>'
        )

    return f"""
    <section class="sdm-telemetry" aria-label="Memory telemetry">
      <div class="sdm-metrics-grid">
        <div class="sdm-metric-card">
          <div class="sdm-metric-label">Spectral Experts</div>
          <div class="sdm-metric-value sdm-mono">{AGENT.memory.num_experts}</div>
          <div class="sdm-metric-sub">Exact low-rank covariance</div>
        </div>
        <div class="sdm-metric-card">
          <div class="sdm-metric-label">Stored Transitions</div>
          <div class="sdm-metric-value sdm-mono">{AGENT.total_transitions}</div>
          <div class="sdm-metric-sub">0 replay samples cached</div>
        </div>
        <div class="sdm-metric-card">
          <div class="sdm-metric-label">Memory Footprint</div>
          <div class="sdm-metric-value sdm-mono">{tot_mb:.2f} <span class="sdm-unit">MB</span></div>
          <div class="sdm-metric-sub sdm-mono">{per_mb:.2f} MB / expert</div>
        </div>
        <div class="sdm-metric-card">
          <div class="sdm-metric-label">Last Operation</div>
          <div class="sdm-metric-value sdm-mono sdm-accent-text">{ms_val}</div>
          <div class="sdm-metric-sub">{op_sub}</div>
        </div>
      </div>

      <div class="sdm-chains-bar">
        <span class="sdm-chains-title">Pre-seeded 2-hop chains</span>
        <div class="sdm-chains-list">
          <div class="sdm-chain-chip">{valdoria_chain}</div>
          <div class="sdm-chain-chip">
            <span class="sdm-chain-node">Crystal Bay</span>{ICON_ARROW}
            <span class="sdm-chain-node">Owen Mercer</span>
          </div>
          <div class="sdm-chain-chip">
            <span class="sdm-chain-node">NovaCore</span>{ICON_ARROW}
            <span class="sdm-chain-node">Elena Vance</span>{ICON_ARROW}
            <span class="sdm-chain-node">Silver Creek</span>
          </div>
        </div>
      </div>
    </section>
    """


def _parse_mode_badge(mode: str) -> tuple[str, str, str]:
    """Return (label, css_class, leverage_text) from AGENT.ask() mode string."""
    lev_str = ""
    if "(" in mode and ")" in mode:
        lev_str = mode[mode.find("(") + 1 : mode.find(")")].strip()
    lower = mode.lower()
    if lower.startswith("direct"):
        return "Direct Hit", "sdm-pill-emerald", lev_str
    if lower.startswith("multi-hop"):
        return "Multi-Hop", "sdm-pill-sky", lev_str
    if lower.startswith("paraphrase"):
        return "Paraphrase", "sdm-pill-violet", lev_str
    if lower.startswith("frozen"):
        return "Frozen Backbone", "sdm-pill-slate", lev_str
    return "Ready", "sdm-pill-slate", ""


def render_answer_card(
    answer: str | None = None,
    mode: str | None = None,
    ms: float | None = None,
    empty_hint: str = "Ask a 1-hop, 2-hop, paraphrase, or general knowledge question to inspect routing.",
) -> str:
    if answer is None:
        return f"""
        <div class="sdm-result-card sdm-result-idle">
          <div class="sdm-result-meta">
            <span class="sdm-card-kicker">Answer</span>
            <span class="sdm-pill sdm-pill-slate">Ready</span>
          </div>
          <div class="sdm-result-empty">{_esc(empty_hint)}</div>
        </div>
        """

    badge_label, badge_cls, lev_str = _parse_mode_badge(mode or "")
    lev_chip = f'<span class="sdm-meta-chip sdm-mono">{_esc(lev_str)}</span>' if lev_str else ""
    ms_chip = f'<span class="sdm-meta-chip sdm-mono">{ms:.0f} ms</span>' if ms is not None else ""
    ans_display = _esc(answer) if answer.strip() else '<span class="sdm-muted">(empty response)</span>'

    return f"""
    <div class="sdm-result-card" role="status" aria-atomic="true">
      <div class="sdm-result-meta">
        <span class="sdm-card-kicker">Answer</span>
        <div class="sdm-meta-chips">
          <span class="sdm-pill {badge_cls}">{_esc(badge_label)}</span>
          {lev_chip}
          {ms_chip}
        </div>
      </div>
      <div class="sdm-answer-text">{ans_display}</div>
    </div>
    """


def render_trace_card(trace: list[tuple[str, str, float, str]] | None = None, asked: bool = False) -> str:
    if not asked:
        body = '<div class="sdm-trace-empty">Span-reduction hops will appear here when a multi-hop query is executed.</div>'
    elif not trace:
        body = '<div class="sdm-trace-empty">No intermediate hops required — resolved directly in memory or via the frozen instruct backbone.</div>'
    else:
        steps = []
        for i, (sub_q, br, lv, red) in enumerate(trace, 1):
            steps.append(
                f"""
                <div class="sdm-hop-step">
                  <div class="sdm-hop-head">
                    <span class="sdm-pill sdm-pill-sky sdm-pill-xs">HOP {i}</span>
                    <span class="sdm-hop-query">{_esc(sub_q)}</span>
                    {ICON_ARROW}
                    <span class="sdm-hop-bridge">{_esc(br)}</span>
                    <span class="sdm-meta-chip sdm-mono">lev={lv:.2f}</span>
                  </div>
                  <div class="sdm-hop-reduced">
                    <span class="sdm-muted">Reduced query:</span>
                    <span class="sdm-mono">{_esc(red)}</span>
                  </div>
                </div>
                """
            )
        body = "".join(steps)

    return f"""
    <div class="sdm-trace-card">
      <div class="sdm-result-meta">
        <span class="sdm-card-kicker">Multi-Hop Reasoning Trace</span>
        <span class="sdm-trace-count sdm-mono">{len(trace or [])} hop{'' if len(trace or []) == 1 else 's'}</span>
      </div>
      <div class="sdm-trace-body">{body}</div>
    </div>
    """


def render_op_status(
    message: str = "Ready to append new facts or overwrite existing memories via PSD downdate.",
    kind: str = "idle",
) -> str:
    icon_map = {
        "success": ICON_CHECK,
        "cascade": ICON_ZAP,
        "update": ICON_ZAP,
        "warning": ICON_ALERT,
        "idle": ICON_MEMORY,
    }
    icon = icon_map.get(kind, ICON_MEMORY)
    return f"""
    <div class="sdm-status-banner sdm-status-{_esc(kind)}" role="status" aria-atomic="true">
      <span class="sdm-status-icon">{icon}</span>
      <span class="sdm-status-text">{_esc(message)}</span>
    </div>
    """


def render_activity_log() -> str:
    tag_class = {
        "SEED": "sdm-pill-slate",
        "ASK": "sdm-pill-sky",
        "TEACH": "sdm-pill-emerald",
        "UPDATE": "sdm-pill-amber",
        "CASCADE": "sdm-pill-amber",
    }
    rows = []
    for entry in reversed(UI_LOG[-14:]):
        cls = tag_class.get(entry["kind"], "sdm-pill-slate")
        ms_badge = f'<span class="sdm-log-ms sdm-mono">{entry["ms"]:.0f} ms</span>'
        rows.append(
            f"""
            <div class="sdm-log-row">
              <div class="sdm-log-left">
                <span class="sdm-pill {cls} sdm-pill-xs">{_esc(entry["kind"])}</span>
                <span class="sdm-log-text">{_esc(entry["text"])}</span>
              </div>
              {ms_badge}
            </div>
            """
        )
    content = "".join(rows) if rows else '<div class="sdm-trace-empty">No events yet.</div>'
    return f"""
    <div class="sdm-log-card">
      <div class="sdm-log-header">
        <span class="sdm-log-title">{ICON_TERMINAL} Activity Feed</span>
        <span class="sdm-log-note">Display only · Zero replay buffer in model</span>
      </div>
      <div class="sdm-log-body">{content}</div>
    </div>
    """


def seed_demo_facts() -> str:
    global CASCADE_FLIPPED
    AGENT.reset_memory()
    UI_LOG.clear()
    CASCADE_FLIPPED = False
    n1, ms1 = AGENT.teach(
        [
            ("What is the capital of Valdoria?", "New Haven"),
            ("Who is the founder of NovaCore?", "Elena Vance"),
        ]
    )
    n2, ms2 = AGENT.teach(
        [
            ("Who is the mayor of New Haven?", "Nadia Sterling"),
            ("What is the hometown of Elena Vance?", "Silver Creek"),
            ("Who is the mayor of Crystal Bay?", "Owen Mercer"),
        ]
    )
    total_ms = ms1 + ms2
    UI_LOG.append(
        {
            "kind": "SEED",
            "ms": total_ms,
            "text": f"Loaded 5 multi-token demo facts ({n1 + n2} transitions, zero backprop, zero replay buffer).",
        }
    )
    return render_telemetry(total_ms, "Seeded 5 facts")


# Seed on startup
INIT_TELEMETRY = seed_demo_facts()


# ============================================================
# 4. Gradio Callbacks
# ============================================================
def ui_ask(question: str, exact_th: float, hop_th: float, para_th: float):
    if not question.strip():
        return (
            render_answer_card(empty_hint="Enter a question above to query spectral memory."),
            render_trace_card([], asked=False),
            render_telemetry(),
            render_activity_log(),
        )
    ans, mode, trace, ms = AGENT.ask(
        question,
        exact_thresh=exact_th,
        hop_thresh=hop_th,
        para_thresh=para_th,
    )
    UI_LOG.append(
        {
            "kind": "ASK",
            "ms": ms,
            "text": f"[{mode}] '{question.strip()}' -> '{ans}'",
        }
    )
    return (
        render_answer_card(ans, mode, ms),
        render_trace_card(trace, asked=True),
        render_telemetry(ms, f"Ask · {mode.split('(')[0].strip()}"),
        render_activity_log(),
    )


def ui_teach(prompt: str, answer: str):
    if not prompt.strip() or not answer.strip():
        return (
            render_op_status("Enter both a Fact Question/Prompt and a Target Answer.", kind="warning"),
            render_telemetry(),
            render_activity_log(),
        )
    n, ms = AGENT.teach([(prompt.strip(), answer.strip())], force_overwrite=False)
    msg = f"Learned '{prompt.strip()}' -> '{answer.strip()}' ({n} tokens in {ms:.0f} ms, bufferless)."
    UI_LOG.append({"kind": "TEACH", "ms": ms, "text": f"{prompt.strip()} -> {answer.strip()}"})
    return (
        render_op_status(msg, kind="success"),
        render_telemetry(ms, f"Teach · {n} tokens"),
        render_activity_log(),
    )


def ui_update(prompt: str, answer: str):
    global CASCADE_FLIPPED
    if not prompt.strip() or not answer.strip():
        return (
            render_op_status("Enter both the existing Question/Prompt and the New Answer.", kind="warning"),
            render_telemetry(),
            render_activity_log(),
        )
    n, ms = AGENT.teach([(prompt.strip(), answer.strip())], force_overwrite=True)
    if "capital of valdoria" in prompt.lower() and "crystal bay" in answer.lower():
        CASCADE_FLIPPED = True
    elif "capital of valdoria" in prompt.lower() and "new haven" in answer.lower():
        CASCADE_FLIPPED = False
    msg = f"Updated '{prompt.strip()}' -> '{answer.strip()}' ({n} tokens in {ms:.0f} ms, Principal-Angle PSD downdate)."
    UI_LOG.append({"kind": "UPDATE", "ms": ms, "text": f"{prompt.strip()} -> {answer.strip()}"})
    return (
        render_op_status(msg, kind="update"),
        render_telemetry(ms, f"PSD Downdate · {n} tokens"),
        render_activity_log(),
    )


def ui_cascade_demo(exact_th: float, hop_th: float, para_th: float):
    """One-click live cascade demo: overwrites Valdoria's capital and re-asks the 2-hop query."""
    global CASCADE_FLIPPED
    _, ms_upd = AGENT.teach(
        [("What is the capital of Valdoria?", "Crystal Bay")],
        force_overwrite=True,
    )
    CASCADE_FLIPPED = True
    q = "Who is the mayor of the capital of Valdoria?"
    ans, mode, trace, ms_ask = AGENT.ask(
        q, exact_thresh=exact_th, hop_thresh=hop_th, para_thresh=para_th
    )
    status = (
        f"Live Cascade Complete: Updated 'capital of Valdoria' -> 'Crystal Bay' "
        f"in {ms_upd:.0f} ms (PSD downdate), flipping the 2-hop answer to '{ans}'."
    )
    UI_LOG.append(
        {
            "kind": "CASCADE",
            "ms": ms_upd,
            "text": f"Valdoria -> Crystal Bay => 2-hop mayor flipped to '{ans}'",
        }
    )
    return (
        q,
        render_answer_card(ans, mode, ms_ask),
        render_trace_card(trace, asked=True),
        render_op_status(status, kind="cascade"),
        render_telemetry(ms_upd, "Live Cascade PSD Downdate"),
        render_activity_log(),
    )


def ui_reset():
    telemetry = seed_demo_facts()
    return (
        render_answer_card(),
        render_trace_card([], asked=False),
        render_op_status(
            "Memory reset and re-seeded with the 5 Valdoria / NovaCore 2-hop demo facts.",
            kind="success",
        ),
        telemetry,
        render_activity_log(),
    )


# ============================================================
# 5. Polished Dark Research Workbench UI (Gradio Blocks)
# ============================================================
WORKBENCH_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=(gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"),
    font_mono=(gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "SFMono-Regular", "monospace"),
).set(
    body_background_fill="#0B1120",
    body_background_fill_dark="#0B1120",
    body_text_color="#F8FAFC",
    body_text_color_dark="#F8FAFC",
    body_text_color_subdued="#94A3B8",
    body_text_color_subdued_dark="#94A3B8",
    background_fill_primary="#131C31",
    background_fill_primary_dark="#131C31",
    background_fill_secondary="#0F172A",
    background_fill_secondary_dark="#0F172A",
    border_color_primary="#23304A",
    border_color_primary_dark="#23304A",
    border_color_accent="#38BDF8",
    border_color_accent_dark="#38BDF8",
    block_background_fill="#131C31",
    block_background_fill_dark="#131C31",
    block_border_color="#23304A",
    block_border_color_dark="#23304A",
    block_border_width="1px",
    block_label_text_color="#CBD5E1",
    block_label_text_color_dark="#CBD5E1",
    block_title_text_color="#E2E8F0",
    block_title_text_color_dark="#E2E8F0",
    block_radius="12px",
    panel_background_fill="#131C31",
    panel_background_fill_dark="#131C31",
    panel_border_color="#23304A",
    panel_border_color_dark="#23304A",
    input_background_fill="#0B1224",
    input_background_fill_dark="#0B1224",
    input_background_fill_focus="#0B1224",
    input_background_fill_focus_dark="#0B1224",
    input_border_color="#334155",
    input_border_color_dark="#334155",
    input_border_color_hover="#475569",
    input_border_color_hover_dark="#475569",
    input_border_color_focus="#38BDF8",
    input_border_color_focus_dark="#38BDF8",
    input_placeholder_color="#64748B",
    input_placeholder_color_dark="#64748B",
    input_radius="8px",
    button_large_radius="8px",
    button_medium_radius="8px",
    button_small_radius="6px",
    button_primary_background_fill="#22C55E",
    button_primary_background_fill_dark="#22C55E",
    button_primary_background_fill_hover="#16A34A",
    button_primary_background_fill_hover_dark="#16A34A",
    button_primary_border_color="#22C55E",
    button_primary_border_color_dark="#22C55E",
    button_primary_border_color_hover="#16A34A",
    button_primary_border_color_hover_dark="#16A34A",
    button_primary_text_color="#052E16",
    button_primary_text_color_dark="#052E16",
    button_primary_text_color_hover="#052E16",
    button_primary_text_color_hover_dark="#052E16",
    button_secondary_background_fill="#1E293B",
    button_secondary_background_fill_dark="#1E293B",
    button_secondary_background_fill_hover="#273549",
    button_secondary_background_fill_hover_dark="#273549",
    button_secondary_border_color="#334155",
    button_secondary_border_color_dark="#334155",
    button_secondary_border_color_hover="#475569",
    button_secondary_border_color_hover_dark="#475569",
    button_secondary_text_color="#E2E8F0",
    button_secondary_text_color_dark="#E2E8F0",
    button_secondary_text_color_hover="#F8FAFC",
    button_secondary_text_color_hover_dark="#F8FAFC",
    slider_color="#22C55E",
    slider_color_dark="#22C55E",
)

WORKBENCH_CSS = """
:root {
  --sdm-bg: #0B1120;
  --sdm-card: #131C31;
  --sdm-card-2: #0F172A;
  --sdm-border: #23304A;
  --sdm-border-strong: #334155;
  --sdm-text: #F8FAFC;
  --sdm-muted: #94A3B8;
  --sdm-emerald: #22C55E;
  --sdm-sky: #38BDF8;
  --sdm-amber: #F59E0B;
  --sdm-violet: #A78BFA;
}

.gradio-container {
  max-width: 1280px !important;
  margin: 0 auto !important;
  padding: 20px 24px 36px !important;
  background: var(--sdm-bg) !important;
  color: var(--sdm-text) !important;
}

/* Strip default wrapper padding on custom HTML blocks */
.sdm-html-clean,
.sdm-html-clean > div,
.sdm-html-clean .prose {
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.sdm-mono {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace !important;
  font-variant-numeric: tabular-nums;
}

/* Header */
.sdm-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  padding: 18px 22px;
  background: linear-gradient(135deg, #131C31 0%, #0F172A 100%);
  border: 1px solid var(--sdm-border);
  border-radius: 14px;
  margin-bottom: 14px;
}

.sdm-brand {
  display: flex;
  align-items: center;
  gap: 14px;
  min-width: 0;
}

.sdm-logo {
  width: 42px;
  height: 42px;
  border-radius: 10px;
  background: rgba(34, 197, 94, 0.12);
  border: 1px solid rgba(34, 197, 94, 0.35);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: #4ADE80;
}

.sdm-icon-brand {
  width: 22px;
  height: 22px;
}

.sdm-icon {
  width: 18px;
  height: 18px;
  flex-shrink: 0;
  color: var(--sdm-sky);
}

.sdm-icon-sm {
  width: 15px;
  height: 15px;
  flex-shrink: 0;
}

.sdm-arrow {
  width: 13px;
  height: 13px;
  flex-shrink: 0;
  color: #64748B;
}

.sdm-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.sdm-title {
  margin: 0 !important;
  font-size: 1.25rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em;
  color: var(--sdm-text) !important;
  line-height: 1.2 !important;
}

.sdm-subtitle {
  margin: 4px 0 0 !important;
  font-size: 0.85rem !important;
  color: var(--sdm-muted) !important;
  line-height: 1.4 !important;
}

.sdm-device-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 12px;
  border-radius: 999px;
  background: #0B1224;
  border: 1px solid var(--sdm-border-strong);
  font-size: 0.78rem;
  color: #CBD5E1;
  white-space: nowrap;
}

.sdm-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--sdm-emerald);
  box-shadow: 0 0 8px rgba(34, 197, 94, 0.7);
}

.sdm-sep {
  color: #475569;
}

/* Pills & Badges (never wrap internally) */
.sdm-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  white-space: nowrap;
  flex-shrink: 0;
  line-height: 1.4;
}

.sdm-pill-xs {
  padding: 2px 7px;
  font-size: 0.68rem;
}

.sdm-pill-emerald {
  background: rgba(34, 197, 94, 0.14);
  color: #4ADE80;
  border: 1px solid rgba(34, 197, 94, 0.35);
}

.sdm-pill-sky {
  background: rgba(56, 189, 248, 0.14);
  color: #7DD3FC;
  border: 1px solid rgba(56, 189, 248, 0.35);
}

.sdm-pill-amber {
  background: rgba(245, 158, 11, 0.14);
  color: #FCD34D;
  border: 1px solid rgba(245, 158, 11, 0.38);
}

.sdm-pill-violet {
  background: rgba(167, 139, 250, 0.15);
  color: #C4B5FD;
  border: 1px solid rgba(167, 139, 250, 0.38);
}

.sdm-pill-slate {
  background: rgba(148, 163, 184, 0.12);
  color: #CBD5E1;
  border: 1px solid rgba(148, 163, 184, 0.28);
}

/* Telemetry Grid */
.sdm-telemetry {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-bottom: 16px;
}

.sdm-metrics-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

.sdm-metric-card {
  background: var(--sdm-card);
  border: 1px solid var(--sdm-border);
  border-radius: 12px;
  padding: 13px 16px;
  min-width: 0;
}

.sdm-metric-label {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--sdm-muted);
}

.sdm-metric-value {
  margin-top: 4px;
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--sdm-text);
  line-height: 1.2;
}

.sdm-unit {
  font-size: 0.9rem;
  font-weight: 500;
  color: var(--sdm-muted);
}

.sdm-accent-text {
  color: #4ADE80;
}

.sdm-metric-sub {
  margin-top: 3px;
  font-size: 0.76rem;
  color: #64748B;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Pre-seeded Knowledge Chains Bar */
.sdm-chains-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  padding: 10px 14px;
  background: #0F172A;
  border: 1px solid var(--sdm-border);
  border-radius: 10px;
}

.sdm-chains-title {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--sdm-muted);
  white-space: nowrap;
}

.sdm-chains-list {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.sdm-chain-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 8px;
  background: var(--sdm-card);
  border: 1px solid var(--sdm-border);
  font-size: 0.78rem;
  color: #E2E8F0;
}

.sdm-chain-node {
  white-space: nowrap;
}

.sdm-chain-flipped {
  color: #FCD34D;
  font-weight: 600;
}

/* Main Two-Column Panels */
.sdm-panel {
  background: var(--sdm-card) !important;
  border: 1px solid var(--sdm-border) !important;
  border-radius: 14px !important;
  padding: 18px !important;
  gap: 14px !important;
}

.sdm-section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--sdm-border);
}

.sdm-section-title-group {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}

.sdm-section-title {
  margin: 0 !important;
  font-size: 1rem !important;
  font-weight: 650 !important;
  color: var(--sdm-text) !important;
  white-space: nowrap;
}

.sdm-section-sub {
  font-size: 0.75rem;
  color: var(--sdm-muted);
  white-space: nowrap;
}

/* Buttons: crisp single-line, equal height, pointer cursor */
.sdm-action-row {
  gap: 10px !important;
  align-items: stretch !important;
}

.sdm-action-row button {
  min-height: 42px !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
  cursor: pointer !important;
  transition: background-color 160ms ease, border-color 160ms ease, transform 120ms ease !important;
}

.sdm-cascade-btn button,
button.sdm-cascade-btn {
  background: rgba(245, 158, 11, 0.14) !important;
  border: 1px solid rgba(245, 158, 11, 0.5) !important;
  color: #FCD34D !important;
}

.sdm-cascade-btn button:hover,
button.sdm-cascade-btn:hover {
  background: rgba(245, 158, 11, 0.24) !important;
  border-color: #F59E0B !important;
  color: #FEF3C7 !important;
}

.sdm-caption {
  font-size: 0.76rem;
  color: var(--sdm-muted);
  margin-top: -6px;
  line-height: 1.4;
}

/* Answer & Trace Cards */
.sdm-result-card,
.sdm-trace-card {
  background: var(--sdm-card-2);
  border: 1px solid var(--sdm-border);
  border-radius: 10px;
  padding: 14px 16px;
}

.sdm-result-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

.sdm-card-kicker {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--sdm-muted);
}

.sdm-meta-chips {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.sdm-meta-chip {
  padding: 2px 8px;
  border-radius: 6px;
  background: #1E293B;
  border: 1px solid var(--sdm-border-strong);
  font-size: 0.74rem;
  color: #CBD5E1;
  white-space: nowrap;
}

.sdm-answer-text {
  font-size: 1.25rem;
  font-weight: 650;
  color: var(--sdm-text);
  line-height: 1.45;
  word-break: break-word;
}

.sdm-result-empty,
.sdm-trace-empty {
  font-size: 0.84rem;
  color: #64748B;
  line-height: 1.5;
}

.sdm-trace-count {
  font-size: 0.74rem;
  color: var(--sdm-muted);
}

.sdm-trace-body {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sdm-hop-step {
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--sdm-card);
  border: 1px solid var(--sdm-border);
  border-left: 3px solid var(--sdm-sky);
}

.sdm-hop-head {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 0.84rem;
}

.sdm-hop-query {
  color: #E2E8F0;
}

.sdm-hop-bridge {
  color: #7DD3FC;
  font-weight: 600;
}

.sdm-hop-reduced {
  margin-top: 6px;
  font-size: 0.78rem;
  color: #CBD5E1;
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.sdm-muted {
  color: var(--sdm-muted);
}

/* Status Banner */
.sdm-status-banner {
  display: flex;
  align-items: flex-start;
  gap: 9px;
  padding: 10px 12px;
  border-radius: 8px;
  font-size: 0.81rem;
  line-height: 1.45;
  border: 1px solid var(--sdm-border);
  background: var(--sdm-card-2);
  color: #CBD5E1;
}

.sdm-status-icon {
  margin-top: 2px;
  flex-shrink: 0;
}

.sdm-status-success {
  background: rgba(34, 197, 94, 0.09);
  border-color: rgba(34, 197, 94, 0.35);
  color: #BBF7D0;
}

.sdm-status-success .sdm-status-icon {
  color: #4ADE80;
}

.sdm-status-update,
.sdm-status-cascade {
  background: rgba(245, 158, 11, 0.1);
  border-color: rgba(245, 158, 11, 0.4);
  color: #FEF3C7;
}

.sdm-status-update .sdm-status-icon,
.sdm-status-cascade .sdm-status-icon {
  color: #FBBF24;
}

.sdm-status-warning {
  background: rgba(239, 68, 68, 0.1);
  border-color: rgba(239, 68, 68, 0.4);
  color: #FECACA;
}

.sdm-status-warning .sdm-status-icon {
  color: #F87171;
}

/* Activity Feed */
.sdm-log-card {
  background: var(--sdm-card-2);
  border: 1px solid var(--sdm-border);
  border-radius: 10px;
  overflow: hidden;
}

.sdm-log-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  padding: 9px 12px;
  background: #0D1426;
  border-bottom: 1px solid var(--sdm-border);
}

.sdm-log-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.74rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #CBD5E1;
}

.sdm-log-note {
  font-size: 0.72rem;
  color: #64748B;
}

.sdm-log-body {
  max-height: 230px;
  overflow-y: auto;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sdm-log-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 8px;
  border-radius: 6px;
  background: rgba(30, 41, 59, 0.45);
  font-size: 0.77rem;
  line-height: 1.4;
}

.sdm-log-left {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  min-width: 0;
}

.sdm-log-text {
  color: #CBD5E1;
  word-break: break-word;
}

.sdm-log-ms {
  font-size: 0.72rem;
  color: var(--sdm-muted);
  white-space: nowrap;
  flex-shrink: 0;
}

/* Gradio Examples & Accordion Polish */
.sdm-examples .gallery,
.sdm-examples button {
  cursor: pointer !important;
}

.sdm-examples .label {
  font-size: 0.74rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.06em !important;
  color: var(--sdm-muted) !important;
  margin-bottom: 6px !important;
}

.sdm-examples button.gallery-item,
.sdm-examples table button {
  background: #0F172A !important;
  border: 1px solid var(--sdm-border-strong) !important;
  color: #E2E8F0 !important;
  border-radius: 8px !important;
  font-size: 0.81rem !important;
  transition: border-color 150ms ease, background-color 150ms ease !important;
}

.sdm-examples button.gallery-item:hover,
.sdm-examples table button:hover {
  border-color: var(--sdm-sky) !important;
  background: #1E293B !important;
}

/* Accessible focus rings */
button:focus-visible,
input:focus-visible,
textarea:focus-visible,
[tabindex]:focus-visible {
  outline: 2px solid var(--sdm-sky) !important;
  outline-offset: 2px !important;
}

/* Responsive Breakpoints */
@media (max-width: 960px) {
  .sdm-metrics-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .sdm-section-sub {
    display: none;
  }
}

@media (max-width: 560px) {
  .gradio-container {
    padding: 12px 12px 28px !important;
  }
  .sdm-metrics-grid {
    grid-template-columns: 1fr;
  }
  .sdm-device-badge {
    white-space: normal;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
"""

_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_BLOCKS_KWARGS = {"title": "Spectral Dream MoE — Continual Learning Agent"}
if _GRADIO_MAJOR < 6:
    _BLOCKS_KWARGS["theme"] = WORKBENCH_THEME
    _BLOCKS_KWARGS["css"] = WORKBENCH_CSS

with gr.Blocks(**_BLOCKS_KWARGS) as demo:
    gr.HTML(render_header(), elem_classes=["sdm-html-clean"])
    stats_html = gr.HTML(INIT_TELEMETRY, elem_classes=["sdm-html-clean"])

    with gr.Row(equal_height=False):
        # --- Left Column: Ask & Multi-Hop Reasoning ---
        with gr.Column(scale=7, elem_classes=["sdm-panel"]):
            gr.HTML(
                f"""
                <div class="sdm-section-head">
                  <div class="sdm-section-title-group">
                    {ICON_SEARCH}
                    <h2 class="sdm-section-title">Ask &amp; Multi-Hop Inference</h2>
                  </div>
                  <span class="sdm-section-sub">Direct · Multi-Hop · Paraphrase · Frozen</span>
                </div>
                """,
                elem_classes=["sdm-html-clean"],
            )

            ask_input = gr.Textbox(
                label="Question",
                value="Who is the mayor of the capital of Valdoria?",
                placeholder="Ask a 1-hop, 2-hop, paraphrase, or general knowledge question...",
                lines=1,
            )

            with gr.Row(elem_classes=["sdm-action-row"]):
                ask_btn = gr.Button("Ask Question", variant="primary", scale=1)
                cascade_btn = gr.Button(
                    "Run Live Cascade",
                    variant="secondary",
                    scale=1,
                    elem_classes=["sdm-cascade-btn"],
                )

            gr.HTML(
                '<div class="sdm-caption"><strong>Live Cascade:</strong> Overwrites "capital of Valdoria" from <em>New Haven</em> to <em>Crystal Bay</em> via PSD downdate and immediately re-runs the 2-hop query.</div>',
                elem_classes=["sdm-html-clean"],
            )

            ans_html = gr.HTML(render_answer_card(), elem_classes=["sdm-html-clean"])
            trace_html = gr.HTML(render_trace_card([], asked=False), elem_classes=["sdm-html-clean"])

            with gr.Group(elem_classes=["sdm-examples"]):
                gr.Examples(
                    examples=[
                        ["Who is the mayor of the capital of Valdoria?"],
                        ["What is the hometown of the founder of NovaCore?"],
                        ["Where is Elena Vance from?"],
                        ["Who is the mayor of New Haven?"],
                        ["What is the capital of Japan?"],
                        ["Hello!"],
                    ],
                    inputs=ask_input,
                    label="One-Click Queries",
                )

        # --- Right Column: Teach & Live-Update Memory ---
        with gr.Column(scale=5, elem_classes=["sdm-panel"]):
            gr.HTML(
                f"""
                <div class="sdm-section-head">
                  <div class="sdm-section-title-group">
                    {ICON_MEMORY}
                    <h2 class="sdm-section-title">Teach &amp; Live-Update</h2>
                  </div>
                  <span class="sdm-section-sub">Online RLS + Spectral Dream</span>
                </div>
                """,
                elem_classes=["sdm-html-clean"],
            )

            teach_q = gr.Textbox(
                label="Fact Question / Prompt",
                placeholder="e.g., Who is the CEO of CyberDyne?",
                lines=1,
            )
            teach_a = gr.Textbox(
                label="Target Answer (Multi-Token Supported)",
                placeholder="e.g., Sarah Connor",
                lines=1,
            )

            with gr.Row(elem_classes=["sdm-action-row"]):
                teach_btn = gr.Button("Teach (Append)", variant="primary", scale=1)
                update_btn = gr.Button("Update (PSD Downdate)", variant="secondary", scale=1)

            op_status_html = gr.HTML(render_op_status(), elem_classes=["sdm-html-clean"])

            with gr.Accordion("Confidence Thresholds & Reset", open=False):
                exact_slider = gr.Slider(
                    0.50, 0.95, value=0.75, step=0.01, label="Exact Hit Threshold"
                )
                hop_slider = gr.Slider(
                    0.45, 0.90, value=0.65, step=0.01, label="Multi-Hop Bridge Threshold"
                )
                para_slider = gr.Slider(
                    0.25, 0.65, value=0.42, step=0.01, label="Paraphrase Threshold"
                )
                reset_btn = gr.Button("Reset Memory & Re-Seed Demo Facts", variant="secondary")

            log_html = gr.HTML(render_activity_log(), elem_classes=["sdm-html-clean"])

    # Wire Events
    ask_btn.click(
        fn=ui_ask,
        inputs=[ask_input, exact_slider, hop_slider, para_slider],
        outputs=[ans_html, trace_html, stats_html, log_html],
    )
    ask_input.submit(
        fn=ui_ask,
        inputs=[ask_input, exact_slider, hop_slider, para_slider],
        outputs=[ans_html, trace_html, stats_html, log_html],
    )
    teach_btn.click(
        fn=ui_teach,
        inputs=[teach_q, teach_a],
        outputs=[op_status_html, stats_html, log_html],
    )
    update_btn.click(
        fn=ui_update,
        inputs=[teach_q, teach_a],
        outputs=[op_status_html, stats_html, log_html],
    )
    cascade_btn.click(
        fn=ui_cascade_demo,
        inputs=[exact_slider, hop_slider, para_slider],
        outputs=[ask_input, ans_html, trace_html, op_status_html, stats_html, log_html],
    )
    reset_btn.click(
        fn=ui_reset,
        inputs=[],
        outputs=[ans_html, trace_html, op_status_html, stats_html, log_html],
    )


if __name__ == "__main__":
    in_colab = "COLAB_RELEASE_TAG" in os.environ
    launch_kwargs = {"share": in_colab}
    if _GRADIO_MAJOR >= 6:
        launch_kwargs["theme"] = WORKBENCH_THEME
        launch_kwargs["css"] = WORKBENCH_CSS
    demo.launch(**launch_kwargs)
