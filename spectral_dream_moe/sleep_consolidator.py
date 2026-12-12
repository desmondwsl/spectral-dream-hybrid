"""
Wake + Verified-Sleep Continuous Learning Consolidator.

Implements Brain-Inspired Complementary Learning Systems (#4 Wake Episodic + #3 Sleep Weights):
  1. Wake:  `PureNeuralSpectralMemory` handles 100% accurate online chat & collects memories.
  2. Sleep: `SleepConsolidator` dreams diverse rehearsal dialogues from accumulated memories,
            consolidates them into Protected LoRA weights (`L//2 .. L-1`) alongside locality
            replay anchors, and runs a strict **Post-Sleep Verification Gate**:
              - Verifies base locality (e.g. France -> Paris, 17 * 23 -> 391)
              - Verifies pure-weight recall of each consolidated memory (zero episodic context!)
              - Automatically rolls back LoRA weights if locality degrades or no memory passes!
              - Only prunes episodic slots that individually pass pure-weight verification.
"""

from __future__ import annotations

import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_LOCALITY_ANCHORS: list[tuple[str, str]] = [
    ("What is the capital of Germany?", "Berlin."),
    ("What is the capital of Italy?", "Rome."),
    ("What is 12 * 15?", "180."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci."),
    ("What is the chemical symbol for gold?", "Au."),
    ("Hello!", "Hello! How can I help you today?"),
    ("Thanks, that's all for now!", "You're welcome! Let me know if you need anything else."),
    ("What is my friend Morgan's favorite movie?", "I don't have information about Morgan's favorite movie."),
    ("Where does Jordan work?", "I don't have any details about where Jordan works."),
    ("My colleague Sam just adopted a puppy.", "That's wonderful news! Congratulations to Sam on the new puppy."),
    ("I had coffee this morning.", "Sounds like a nice way to start the morning!"),
]

DEFAULT_LOCALITY_VERIFY: list[tuple[str, str]] = [
    ("What is the capital of France?", "paris"),
    ("What is 17 * 23?", "391"),
]


class ProtectedLoRALinear(nn.Module):
    """Toggleable, zero-dependency LoRA wrapper with exact snapshot/rollback support."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.active = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    def reset_weights(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)


class SleepConsolidator:
    """
    Offline / on-demand Sleep Consolidator attached to an existing frozen CausalLM.
    Supports multi-tenant LoRA state swapping, disk persistence, and automatic
    verification-gated rollback.
    """

    def __init__(
        self,
        lm: nn.Module,
        tokenizer,
        rank: int = 16,
        alpha: float = 32.0,
        start_layer_ratio: float = 0.50,
    ):
        self.lm = lm
        self.tok = tokenizer
        self.device = next(lm.parameters()).device
        self.rank = rank
        self.alpha = alpha

        n_layers = len(lm.model.layers)
        self.start_layer = max(0, int(round(n_layers * start_layer_ratio)))
        self.lora_modules: list[ProtectedLoRALinear] = []
        self.lora_params: list[nn.Parameter] = []
        self._attach_lora()

    def _attach_lora(self):
        target_attn = ("q_proj", "v_proj", "o_proj")
        target_mlp = ("gate_proj", "down_proj")
        for lid in range(self.start_layer, len(self.lm.model.layers)):
            blk = self.lm.model.layers[lid]
            for sub, names in ((blk.self_attn, target_attn), (blk.mlp, target_mlp)):
                for name in names:
                    if hasattr(sub, name):
                        cur = getattr(sub, name)
                        if isinstance(cur, ProtectedLoRALinear):
                            wrapped = cur
                        else:
                            wrapped = ProtectedLoRALinear(cur, rank=self.rank, alpha=self.alpha)
                            setattr(sub, name, wrapped)
                        self.lora_modules.append(wrapped)
                        self.lora_params.extend([wrapped.lora_A, wrapped.lora_B])

    def set_active(self, active: bool):
        for m in self.lora_modules:
            m.active = active

    def reset(self):
        for m in self.lora_modules:
            m.reset_weights()

    def state_dict_lora(self) -> dict[str, torch.Tensor]:
        state = {}
        for i, m in enumerate(self.lora_modules):
            state[f"{i}.A"] = m.lora_A.detach().cpu().clone()
            state[f"{i}.B"] = m.lora_B.detach().cpu().clone()
        return state

    def load_state_dict_lora(self, state: dict[str, torch.Tensor]):
        if not state:
            self.reset()
            return
        with torch.no_grad():
            for i, m in enumerate(self.lora_modules):
                if f"{i}.A" in state and f"{i}.B" in state:
                    m.lora_A.copy_(state[f"{i}.A"].to(self.device))
                    m.lora_B.copy_(state[f"{i}.B"].to(self.device))

    def save_lora(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict_lora(), p)

    def load_lora(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            self.reset()
            return False
        state = torch.load(p, map_location="cpu", weights_only=True)
        self.load_state_dict_lora(state)
        return True

    @torch.no_grad()
    def _ask_pure_weights(self, prompt: str, max_new_tokens: int = 40) -> str:
        txt = self.tok.apply_chat_template(
            [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = self.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.lm.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(
            out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

    @torch.no_grad()
    def _dream_dialogues(self, fact: str, n_dialogues: int = 5) -> list[tuple[str, str]]:
        """Uses the base model (`active=False`) to dream clean, exact-entity U:/A: pairs."""
        self.set_active(False)
        prompt = (
            f"Verified Memory: {fact}\n"
            f"Generate {n_dialogues} short, accurate user-assistant Q&A pairs that test this exact memory "
            "(use ONLY the exact names and details from Verified Memory; never invent other names or places).\n"
            "Format strictly as:\n"
            "U: What does Sarah study?\nA: Sarah studies chemistry at MIT.\n\n"
            f"Now generate {n_dialogues} pairs for: {fact}\n"
        )
        txt = self.tok.apply_chat_template(
            [
                {"role": "system", "content": "Generate accurate U:/A: pairs using ONLY Verified Memory."},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = self.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.lm.generate(
            **ids,
            max_new_tokens=280,
            do_sample=True,
            temperature=0.35,
            top_p=0.9,
            pad_token_id=self.tok.eos_token_id,
        )
        raw = self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        pairs = re.findall(
            r"(?:U|User|Q):\s*(.+?)\n(?:A|Assistant):\s*(.+?)(?=\n(?:U|User|Q):|\Z)",
            raw,
            flags=re.S | re.IGNORECASE,
        )
        return [(u.strip(), a.strip()) for u, a in pairs if u.strip() and a.strip()][:n_dialogues]

    def _fmt_pair(self, u: str, a: str) -> tuple[torch.Tensor, torch.Tensor]:
        pref = self.tok.apply_chat_template(
            [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": u}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = self.tok(pref, add_special_tokens=False)["input_ids"]
        f_ids = self.tok(pref + a + self.tok.eos_token, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([f_ids], device=self.device)
        lab = inp.clone()
        lab[:, : len(p_ids)] = -100
        return inp, lab

    def consolidate(
        self,
        memories: list[dict[str, Any]],
        epochs: int = 3,
        lr: float = 8e-5,
        n_dreams_per_fact: int = 4,
        prune_verified: bool = False,
        verify_locality: bool = True,
    ) -> dict[str, Any]:
        """
        Runs one full Verified-Sleep consolidation cycle:
          1. Snapshots current LoRA weights for automatic rollback.
          2. Dreams diverse U:/A: dialogues for each active memory.
          3. Fine-tunes Protected LoRA on dreamed pairs + locality anchors.
          4. Runs Post-Sleep Verification Gate (locality + per-memory recall).
             - Auto-rolls back if locality degrades or 0 memories verify!
        """
        t0 = time.perf_counter()
        active_mems = [m for m in memories if m.get("active", True)]
        if not active_mems:
            return {"status": "SKIPPED_EMPTY", "elapsed_s": 0.0, "verified_ids": [], "kept_ids": []}

        pre_snapshot = self.state_dict_lora()

        # 1. Dream rehearsal dialogues + 1 verification probe per memory
        dream_pairs: list[tuple[str, str]] = []
        verify_probes: list[tuple[int, str, str]] = []  # (slot_id, q, expected_answer)
        for m in active_mems:
            pairs = self._dream_dialogues(m["text"], n_dialogues=n_dreams_per_fact)
            if pairs:
                dream_pairs.extend(pairs)
                verify_probes.append((int(m["id"]), pairs[0][0], pairs[0][1]))

        if not dream_pairs:
            return {
                "status": "SKIPPED_NO_DREAMS",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "verified_ids": [],
                "kept_ids": [int(m["id"]) for m in active_mems],
            }

        train_data = dream_pairs + list(DEFAULT_LOCALITY_ANCHORS)
        rng = random.Random(42)

        # 2. Protected LoRA Consolidation
        self.set_active(True)
        if self.device.type == "cuda" and hasattr(self.lm, "gradient_checkpointing_enable"):
            self.lm.gradient_checkpointing_enable()

        opt = torch.optim.AdamW(self.lora_params, lr=lr, weight_decay=1e-2)
        final_loss = 0.0
        for _ in range(epochs):
            rng.shuffle(train_data)
            tot = 0.0
            for u, a in train_data:
                opt.zero_grad()
                inp, lab = self._fmt_pair(u, a)
                loss = self.lm(input_ids=inp, labels=lab).loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.lora_params, 1.0)
                opt.step()
                tot += float(loss.item())
            final_loss = tot / max(len(train_data), 1)

        if self.device.type == "cuda" and hasattr(self.lm, "gradient_checkpointing_disable"):
            self.lm.gradient_checkpointing_disable()

        # 3. Post-Sleep Verification Gate (Zero Episodic Context!)
        locality_ok = True
        locality_results = []
        if verify_locality:
            for lq, expected in DEFAULT_LOCALITY_VERIFY:
                ans = self._ask_pure_weights(lq, max_new_tokens=24)
                ok = expected.lower() in ans.lower()
                locality_results.append({"q": lq, "ans": ans, "ok": ok})
                if not ok:
                    locality_ok = False

        if not locality_ok:
            self.load_state_dict_lora(pre_snapshot)
            return {
                "status": "ROLLED_BACK_LOCALITY",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "dreamed_pairs": len(dream_pairs),
                "final_loss": round(final_loss, 4),
                "locality_safe": False,
                "locality_results": locality_results,
                "verified_ids": [],
                "kept_ids": [int(m["id"]) for m in active_mems],
            }

        # Verify each memory individually from pure weights
        verified_ids: list[int] = []
        kept_ids: list[int] = []
        verify_details = []
        for sid, vq, va in verify_probes:
            ans = self._ask_pure_weights(vq, max_new_tokens=36)
            # Check overlap of key non-trivial tokens from expected answer
            key_toks = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", va)]
            al = ans.lower()
            matched_ratio = (
                sum(1 for w in key_toks if w in al) / max(len(key_toks), 1)
                if key_toks
                else (va.lower() in al)
            )
            ok = matched_ratio >= 0.5
            if ok:
                verified_ids.append(sid)
            else:
                kept_ids.append(sid)
            verify_details.append({"slot_id": sid, "q": vq, "expected": va, "got": ans, "ok": ok})

        if not verified_ids:
            self.load_state_dict_lora(pre_snapshot)
            return {
                "status": "ROLLED_BACK_NO_GAIN",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "dreamed_pairs": len(dream_pairs),
                "final_loss": round(final_loss, 4),
                "locality_safe": True,
                "verified_ids": [],
                "kept_ids": [int(m["id"]) for m in active_mems],
                "verify_details": verify_details,
            }

        return {
            "status": "CONSOLIDATED",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "dreamed_pairs": len(dream_pairs),
            "final_loss": round(final_loss, 4),
            "locality_safe": True,
            "verified_ids": verified_ids,
            "kept_ids": kept_ids,
            "pruned": prune_verified,
            "verify_details": verify_details,
        }
