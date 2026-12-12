import time
import torch
import torch.nn.functional as F

from .moe import CoarseToFineDreamMoE


class BGEMultiLayerDreamLLM:
    """
    v4 Multi-Layer Target-Replacement DeepResidualDreamLLM with Frozen BGE Semantic Key Encoder.

    Key properties (verified on Qwen/Qwen2.5-7B-Instruct, 100-case MQuAKE-CF-3k):
      - Frozen `BAAI/bge-small-en-v1.5` (33M, 384d) routes queries into a
        `CoarseToFineDreamMoE` boundary bank, unlocking unseen-paraphrase
        single-pass multi-hop generalization (7x jump over L21 `\\n` routing)
        at 100% locality.
      - Injects target-replacement residual states across the upper quarter of
        Transformer blocks (`L_{0.75 L} .. L_{L-1}`, captured pre-`model.norm`),
        eliminating single-layer dilution and nonlinear MLP double-counting.
      - Zero backprop, bufferless consolidation (~81 ms/edit on NVIDIA L4),
        and live PSD-downdate overwrites (`force_overwrite=True`).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        bge_name: str = "BAAI/bge-small-en-v1.5",
        boundary_start_ratio: float = 0.75,
        lift_dim: int = 1024,
        top_k: int = 128,
        cap: int = 96,
        coarse_top_m: int = 16,
        num_subcentroids: int = 24,
        cluster_thresh: float = 0.30,
        boundary_thresh: float = 0.35,
        device: str | None = None,
    ):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        load_kwargs = {"dtype": self.dtype, "use_kernels": False}
        if self.device.type == "cuda":
            load_kwargs["device_map"] = "cuda"
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if self.device.type != "cuda":
            self.lm = self.lm.to(self.device)
        self.lm.eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)

        self.bge_tok = AutoTokenizer.from_pretrained(bge_name)
        self.bge_mod = AutoModel.from_pretrained(bge_name, use_kernels=False).to(self.device).eval()
        for p in self.bge_mod.parameters():
            p.requires_grad_(False)

        self.d_model = self.lm.config.hidden_size
        self.num_layers = self.lm.config.num_hidden_layers
        bnd_start = min(
            self.num_layers - 1, max(0, int(round(self.num_layers * boundary_start_ratio)))
        )
        self.boundary_layers = list(range(bnd_start, self.num_layers))
        bge_dim = self.bge_mod.config.hidden_size

        print(
            f"Loaded frozen {model_name} ({self.num_layers}L, d={self.d_model}) + "
            f"{bge_name} ({bge_dim}d) | Boundary Hook L{self.boundary_layers[0]}..L{self.boundary_layers[-1]}"
        )

        self.boundary_memory = CoarseToFineDreamMoE(
            in_dim=bge_dim,
            out_dim=len(self.boundary_layers) * self.d_model,
            lift_dim=lift_dim,
            top_k=top_k,
            cap=cap,
            coarse_top_m=coarse_top_m,
            num_subcentroids=num_subcentroids,
            cluster_thresh=cluster_thresh,
            storage_dtype=self.dtype,
            seed=42,
        ).to(self.device)

        self.memory_active = False
        self.boundary_thresh = boundary_thresh
        self._active_targets: torch.Tensor | None = None
        self._active_alpha: float = 0.0
        self.last_lev: float = 0.0
        self._hook_handles = []
        self._register_hooks()

    def _format_chat(
        self,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> str:
        sys_msg = system_prompt or "Answer concisely in a few words."
        msgs = [{"role": "system", "content": sys_msg}]
        if history:
            msgs.extend(history[-6:])
        msgs.append({"role": "user", "content": user_prompt.strip()})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def encode_bge(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        vecs = []
        for i in range(0, len(texts), batch_size):
            enc = self.bge_tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            out = self.bge_mod(**enc).last_hidden_state[:, 0]
            vecs.append(F.normalize(out.float(), dim=-1))
        return torch.cat(vecs, dim=0)

    def _register_hooks(self):
        bnd_map = {l: i for i, l in enumerate(self.boundary_layers)}
        for l_id in self.boundary_layers:

            def make_hook(lid):
                def hook_fn(module, inputs, output):
                    if not self.memory_active or self._active_targets is None:
                        return output
                    h = output[0] if isinstance(output, tuple) else output
                    if h.size(1) <= 1:
                        return output  # Decode steps attend natively to steered KV cache
                    s_idx = bnd_map[lid]
                    tgt = self._active_targets[0, s_idx, :]
                    h = h.clone()
                    h[0, -1, :] = h[0, -1, :] + (
                        self._active_alpha * (tgt - h[0, -1, :].float())
                    ).to(h.dtype)
                    return (h,) + output[1:] if isinstance(output, tuple) else h

                return hook_fn

            self._hook_handles.append(
                self.lm.model.layers[l_id].register_forward_hook(make_hook(l_id))
            )

    @torch.no_grad()
    def _extract_last_blocks(self, formatted_text: str) -> torch.Tensor:
        """Captures raw pre-`model.norm` outputs of `boundary_layers` at the final token."""
        prev = self.memory_active
        self.memory_active = False
        cap: dict[int, torch.Tensor] = {}
        handles = []
        for lid in self.boundary_layers:

            def mk(l):
                def _cap(m, i, o):
                    cap[l] = (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float()
                    return o

                return _cap

            handles.append(self.lm.model.layers[lid].register_forward_hook(mk(lid)))
        try:
            ids = self.tok(formatted_text, return_tensors="pt", add_special_tokens=False).to(
                self.device
            )
            self.lm(**ids)
        finally:
            for h in handles:
                h.remove()
            self.memory_active = prev
        return torch.stack([cap[l] for l in self.boundary_layers], dim=0)

    @torch.no_grad()
    def calibrate(self, calib_questions: list[str], reg: float = 0.05):
        k_cal = self.encode_bge(calib_questions)
        self.boundary_memory.calibrate_whitening(k_cal, reg=reg)

    @torch.no_grad()
    def teach_batch(
        self,
        items: list[tuple[str, str]],
        force_overwrite: bool = False,
        session_weight: float = 2.0,
    ) -> float:
        """
        Consolidates a batch of `(fact_sentence, question_text)` pairs into
        the multi-layer boundary bank via zero-backprop target replacement.
        Returns elapsed wall-clock time in seconds.
        """
        t0 = time.perf_counter()
        qs = [q for _, q in items]
        ks = self.encode_bge(qs)
        vs = []
        for fact, q in items:
            c_txt = self._format_chat(
                f"Assume this updated fact is true: {fact}\nNow answer: {q}"
            )
            hc = self._extract_last_blocks(c_txt)
            vs.append(hc.reshape(-1))
        self.boundary_memory.write_online(
            ks,
            torch.stack(vs, dim=0),
            force_overwrite=force_overwrite,
            session_weight=session_weight,
        )
        self.boundary_memory.consolidate(min_eig=1.1, force_overwrite=force_overwrite)
        return time.perf_counter() - t0

    @torch.no_grad()
    def ask(
        self,
        question: str,
        use_memory: bool = True,
        max_new_tokens: int = 16,
        history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> tuple[str, float]:
        self._active_targets = None
        self._active_alpha = 0.0
        self.last_lev = 0.0
        if use_memory:
            kq = self.encode_bge([question])
            tgt_packed, claimed, lev = self.boundary_memory.readout(
                kq, thresh=self.boundary_thresh
            )
            self.last_lev = float(lev[0].item())
            if claimed[0]:
                self._active_targets = tgt_packed.view(
                    1, len(self.boundary_layers), self.d_model
                )
                self._active_alpha = 1.0

        # When memory fires from weights, keep prompt focused on the question so
        # target-replacement aligns cleanly; otherwise include active session history.
        active_hist = None if (self._active_targets is not None) else history
        ids = self.tok(
            self._format_chat(question, history=active_hist, system_prompt=system_prompt),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)
        self.memory_active = use_memory and (self._active_targets is not None)
        out = self.lm.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        self.memory_active = False
        self._active_targets = None
        ans = self.tok.decode(
            out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        return ans, self.last_lev
