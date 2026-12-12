import time
import torch

from .moe import CoarseToFineDreamMoE


class DeepResidualDreamLLM:
    """
    Hooks CoarseToFineDreamMoE directly inside an intermediate Transformer layer
    (e.g., Layer 16 of Qwen2.5-0.5B or Layer 18 of Qwen2.5-7B).

    Fixes over the initial prototype:
      1. Padding-side safe last-token extraction (works for both left and right padding).
      2. Debiased Contrastive Activation Steering (CAS): uses a length/template-matched
         neutral baseline (`h_ctx - h_neutral`) so prompt-template & RoPE position shifts
         cancel out.
      3. Prefill-only injection guard (`prefill_only=True`) to prevent decode-step
         leakage when `use_cache=True` in `lm.generate()`.
      4. Optional `scan_all_tokens=True` mode to inject on mid-prompt bridge entities
         during prefill for single-pass multi-hop composition.
      5. Smooth sigmoid confidence gate matching Section 3.1.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        inject_layer_ratio: float = 0.65,
        entry_thresh: float = 0.48,
        gate_beta: float = 0.05,
        steering_gain: float = 1.0,
        prefill_only: bool = True,
        scan_all_tokens: bool = False,
        device: str | None = None,
    ):
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.lm = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
            .to(self.device)
            .eval()
        )
        for p in self.lm.parameters():
            p.requires_grad_(False)

        self.d_model = self.lm.config.hidden_size
        self.num_layers = self.lm.config.num_hidden_layers
        self.inject_layer = min(
            self.num_layers - 1, max(0, int(round(self.num_layers * inject_layer_ratio)))
        )
        print(
            f"Loaded frozen {model_name} ({self.num_layers}L, d={self.d_model}, "
            f"device={self.device}, dtype={dtype}) | Hooked at Layer {self.inject_layer}"
        )

        self.memory = CoarseToFineDreamMoE(
            in_dim=self.d_model,
            lift_dim=max(1536, int(self.d_model * 1.5)),
        ).to(self.device)

        self.memory_active = False
        self.entry_thresh = entry_thresh
        self.gate_beta = gate_beta
        self.steering_gain = steering_gain
        self.prefill_only = prefill_only
        self.scan_all_tokens = scan_all_tokens

        # Tracks forward step within a single generate() call so step 0 (prefill)
        # is distinguished cleanly from autoregressive decode steps (step >= 1).
        self._gen_step = 0
        self.last_hook_stats: dict[str, float | int] = {}
        self._register_residual_hook()

    def _register_residual_hook(self):
        target_block = self.lm.model.layers[self.inject_layer]

        def hook_fn(module, inputs, output):
            if not self.memory_active:
                return output

            step = self._gen_step
            self._gen_step += 1

            # Avoid decode-step leakage when KV-cache is active (step > 0)
            if self.prefill_only and step > 0:
                return output

            hidden = output[0] if isinstance(output, tuple) else output  # (B, T, d)
            B, T, D = hidden.shape

            if self.scan_all_tokens and T > 1:
                flat = hidden.reshape(B * T, D).float()
                delta, claimed, lev = self.memory.readout(flat, thresh=self.entry_thresh)
                if claimed.any():
                    gate = CoarseToFineDreamMoE.smooth_gate(
                        lev, self.entry_thresh, beta=self.gate_beta, gain=self.steering_gain
                    ).unsqueeze(-1)
                    hidden = hidden + (gate * delta).reshape(B, T, D).to(hidden.dtype)
                self.last_hook_stats = {
                    "step": step,
                    "tokens_scanned": B * T,
                    "tokens_steered": int(claimed.sum().item()),
                    "max_leverage": float(lev.max().item()),
                }
            else:
                h_last = hidden[:, -1, :].float()
                delta, claimed, lev = self.memory.readout(h_last, thresh=self.entry_thresh)
                if claimed.any():
                    gate = CoarseToFineDreamMoE.smooth_gate(
                        lev, self.entry_thresh, beta=self.gate_beta, gain=self.steering_gain
                    ).unsqueeze(-1)
                    hidden = hidden.clone()
                    hidden[:, -1, :] = hidden[:, -1, :] + (gate * delta).to(hidden.dtype)
                self.last_hook_stats = {
                    "step": step,
                    "tokens_scanned": B,
                    "tokens_steered": int(claimed.sum().item()),
                    "max_leverage": float(lev.max().item()),
                }

            return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

        self._hook_handle = target_block.register_forward_hook(hook_fn)

    @staticmethod
    def _last_non_pad_indices(attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Returns the index of the last non-padding token for every row in the batch.
        Works identically for both left-padded and right-padded tokenizers.
        """
        seq_len = attention_mask.size(1)
        positions = torch.arange(1, seq_len + 1, device=attention_mask.device).unsqueeze(0)
        return (attention_mask.long() * positions).argmax(dim=1)

    @torch.no_grad()
    def _extract_layer_last(self, prompts: list[str]) -> torch.Tensor:
        """
        Extracts bare layer-l residual activation directly from `layers[inject_layer]`
        at the last real token (memory bypassed). Capturing from the block itself
        guarantees exact scale alignment with `hook_fn` even on the final layer.
        """
        prev = self.memory_active
        self.memory_active = False
        captured: list[torch.Tensor] = []

        def _cap_hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden.detach().float())
            return output

        handle = self.lm.model.layers[self.inject_layer].register_forward_hook(_cap_hook)
        try:
            batch = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            self.lm(**batch)
            h_seq = captured[0]
            last_idx = self._last_non_pad_indices(batch["attention_mask"])
            h_last = h_seq[torch.arange(len(prompts), device=self.device), last_idx]
        finally:
            handle.remove()
            self.memory_active = prev
        return h_last

    @torch.no_grad()
    def calibrate(self, calib_prompts: list[str], reg: float = 0.05):
        h_cal = self._extract_layer_last(calib_prompts)
        self.memory.calibrate_whitening(h_cal, reg=reg)

    @torch.no_grad()
    def teach_residual_cas(
        self,
        fact_triples: list[tuple[str, str, str]],
        session_weight: float = 2.0,
        force_overwrite: bool = False,
        debiased: bool = True,
    ) -> float:
        """
        Zero-Backprop Contrastive Activation Steering (CAS).
        Each triple is (context_fact, bare_query, answer_optional).

        When `debiased=True` (default), computes:
            delta_target = h_ctx - h_neutral
        using a template-matched neutral context so prompt-template and RoPE
        position shifts cancel out, while indexing the memory by `h_bare`.
        """
        t0 = time.perf_counter()
        bare_prompts = [q for _, q, _ in fact_triples]
        ctx_prompts = [
            f"Fact: {fact}\nRepeat the fact: {q}"
            for fact, q, _ in fact_triples
        ]

        h_bare = self._extract_layer_last(bare_prompts)
        h_ctx = self._extract_layer_last(ctx_prompts)

        if debiased:
            neutral_prompts = [
                f"Fact: No additional information.\nRepeat the fact: {q}"
                for _, q, _ in fact_triples
            ]
            h_neutral = self._extract_layer_last(neutral_prompts)
            delta_target = h_ctx - h_neutral
        else:
            delta_target = h_ctx - h_bare

        self.memory.write_online(
            h_bare,
            delta_target,
            force_overwrite=force_overwrite,
            session_weight=session_weight,
        )
        self.memory.consolidate(min_eig=1.1, force_overwrite=force_overwrite)
        return time.perf_counter() - t0

    @torch.no_grad()
    def generate(
        self, prompt: str, use_memory: bool = True, max_new_tokens: int = 24
    ) -> str:
        self.memory_active = use_memory
        self._gen_step = 0
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        out_ids = self.lm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        self.memory_active = False
        gen_only = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.tok.decode(gen_only, skip_special_tokens=True).strip()
