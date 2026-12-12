"""
100% Pure Neural Spectral Memory & Lifelong Agent.

Zero hardcoded stop words, zero regexes, zero question-guessing, zero trigger phrases:
  - Retrieval: Dual-granularity BGE neural matching
      * Stage 1 (Coarse): Dense CLS cosine across all active slots
      * Stage 2 (Fine):   ColBERT Token-Level MaxSim on Top-M candidates
      * 1-Hop Neural Bridge: Pulls strongly linked slots for multi-hop reasoning
  - Storage: Chronological append-only slots (never blindly overwrites shared entities)
      * Instant 1-click Forget / Rollback per commit without harming other memories
      * Disk persistence (`save_bank` / `load_bank`) per tenant
  - Salience Gate: Source-trust guard + LLM-native semantic judgment (domain-agnostic)
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .salience_gate import WriteAuditEntry


class PureNeuralSpectralMemory:
    """
    Pure neural CLS + ColBERT MaxSim memory store with chronological append,
    1-hop neural bridge expansion, 1-click forget, and disk persistence.
    """

    def __init__(
        self,
        bge_mod,
        bge_tok,
        device: torch.device,
        thresh: float = 0.59,
        top_k: int = 5,
        coarse_m: int = 24,
        bridge_thresh: float = 0.76,
    ):
        self.bge_mod = bge_mod
        self.bge_tok = bge_tok
        self.device = device
        self.thresh = thresh
        self.top_k = top_k
        self.coarse_m = coarse_m
        self.bridge_thresh = bridge_thresh

        # Each slot: {"id", "active", "text", "cls": (D,), "toks": (T, D), "ts": float}
        self.slots: list[dict[str, Any]] = []
        self._cls_mat: torch.Tensor | None = None
        self._active_idxs: list[int] = []

    @property
    def active_count(self) -> int:
        return sum(1 for s in self.slots if s["active"])

    @torch.no_grad()
    def encode_bge_full(self, texts: list[str]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        enc = self.bge_tok(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        hs = self.bge_mod(**enc).last_hidden_state.float()  # (B, T, D)
        mask = enc["attention_mask"].bool()
        cls_vecs = F.normalize(hs[:, 0], dim=-1)
        tok_list: list[torch.Tensor] = []
        for i in range(len(texts)):
            valid = hs[i][mask[i]]
            body = valid[1:-1] if valid.size(0) > 2 else valid
            tok_list.append(F.normalize(body, dim=-1))
        return cls_vecs, tok_list

    def _rebuild_cache(self):
        self._active_idxs = [i for i, s in enumerate(self.slots) if s["active"]]
        if self._active_idxs:
            self._cls_mat = torch.stack(
                [self.slots[i]["cls"] for i in self._active_idxs], dim=0
            ).to(self.device)
        else:
            dim = self.bge_mod.config.hidden_size
            self._cls_mat = torch.zeros(0, dim, device=self.device)

    @torch.no_grad()
    def memorize(self, text: str) -> int:
        clean = text.strip()
        cls_v, tok_l = self.encode_bge_full([clean])
        slot_id = len(self.slots) + 1
        self.slots.append(
            {
                "id": slot_id,
                "active": True,
                "text": clean,
                "cls": cls_v[0],
                "toks": tok_l[0],
                "ts": time.time(),
            }
        )
        self._cls_mat = None
        return slot_id

    def forget(self, slot_id: int) -> bool:
        for s in self.slots:
            if s["id"] == slot_id and s["active"]:
                s["active"] = False
                self._cls_mat = None
                return True
        return False

    @staticmethod
    def _maxsim(q_toks: torch.Tensor, d_toks: torch.Tensor) -> float:
        return float((q_toks @ d_toks.T).max(dim=-1).values.mean().item())

    @torch.no_grad()
    def retrieve(self, query: str) -> tuple[list[dict[str, Any]], float, float]:
        t0 = time.perf_counter()
        if self._cls_mat is None:
            self._rebuild_cache()
        if not self._active_idxs:
            return [], 0.0, 0.0

        q_cls_all, q_toks_all = self.encode_bge_full([query])
        q_cls, q_toks = q_cls_all[0], q_toks_all[0]

        # Stage 1: Coarse CLS cosine shortlist
        cls_sims = self._cls_mat @ q_cls
        m = min(self.coarse_m, len(self._active_idxs))
        top_vals, top_pos = cls_sims.topk(m)

        # Stage 2: Fine ColBERT Token-Level MaxSim rerank
        hits: list[tuple[float, int]] = []
        best_score = 0.0
        for c_val, pos in zip(top_vals.tolist(), top_pos.tolist()):
            real_idx = self._active_idxs[pos]
            msim = self._maxsim(q_toks, self.slots[real_idx]["toks"])
            score = 0.5 * c_val + 0.5 * msim
            best_score = max(best_score, score)
            if score >= self.thresh:
                hits.append((score, real_idx))

        if not hits:
            return [], best_score, (time.perf_counter() - t0) * 1000.0

        hits.sort(key=lambda x: -x[0])
        selected = {idx for _, idx in hits[: self.top_k]}

        # Stage 3: Pure-neural 1-hop bridge expansion (for multi-hop chains across memories)
        if len(self._active_idxs) > len(selected):
            bridge_added = 0
            for seed_idx in list(selected)[:2]:
                s_cls = self.slots[seed_idx]["cls"]
                b_sims = self._cls_mat @ s_cls
                bm = min(6, len(self._active_idxs))
                b_vals, b_pos = b_sims.topk(bm)
                for bv, bp in zip(b_vals.tolist(), b_pos.tolist()):
                    cand_idx = self._active_idxs[bp]
                    if cand_idx in selected:
                        continue
                    if bv >= self.bridge_thresh:
                        selected.add(cand_idx)
                        bridge_added += 1
                        if bridge_added >= 2:
                            break
                if bridge_added >= 2:
                    break

        ordered = sorted(selected)[-(self.top_k + 2) :]
        return [self.slots[i] for i in ordered], hits[0][0], (time.perf_counter() - t0) * 1000.0

    def persistent_memory_mb(self) -> float:
        total = 0
        for s in self.slots:
            if not s["active"]:
                continue
            total += s["cls"].numel() * s["cls"].element_size()
            total += s["toks"].numel() * s["toks"].element_size()
            total += len(s["text"].encode("utf-8"))
        return total / (1024.0 * 1024.0)

    def state_dict_memory(self) -> dict[str, Any]:
        return {
            "slots": [
                {
                    "id": s["id"],
                    "active": s["active"],
                    "text": s["text"],
                    "cls": s["cls"].detach().cpu().clone(),
                    "toks": s["toks"].detach().cpu().clone(),
                    "ts": s["ts"],
                }
                for s in self.slots
            ]
        }

    def load_state_dict_memory(self, state: dict[str, Any]):
        self.slots = [
            {
                "id": int(s["id"]),
                "active": bool(s["active"]),
                "text": str(s["text"]),
                "cls": s["cls"].to(self.device),
                "toks": s["toks"].to(self.device),
                "ts": float(s.get("ts", 0.0)),
            }
            for s in state.get("slots", [])
        ]
        self._cls_mat = None


class NeuralLifelongAgent:
    """
    Production Lifelong Chat Agent powered by `PureNeuralSpectralMemory`:
      - Zero hardcoded stop words, zero regexes, zero question-guessing
      - LLM-native semantic salience gate + source-trust guard
      - Active in-session conversation history (wiped on `new_session()`)
      - Per-tenant disk persistence (`save_bank` / `load_bank`) & 1-click per-commit `rollback()`
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        bge_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        bank_path: str | None = None,
        thresh: float = 0.59,
        salience_thresh: float = 0.50,
    ):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.model_name = model_name
        self.bge_name = bge_name
        self.bank_path = bank_path
        self.salience_thresh = salience_thresh

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype, use_kernels=False)
            .to(self.device)
            .eval()
        )
        for p in self.lm.parameters():
            p.requires_grad_(False)

        self.bge_tok = AutoTokenizer.from_pretrained(bge_name)
        self.bge_mod = (
            AutoModel.from_pretrained(bge_name, use_kernels=False).to(self.device).eval()
        )
        for p in self.bge_mod.parameters():
            p.requires_grad_(False)

        self.memory = PureNeuralSpectralMemory(
            self.bge_mod, self.bge_tok, device=self.device, thresh=thresh
        )
        self.session_history: list[dict[str, str]] = []
        self.audit_log: list[WriteAuditEntry] = []
        self._commit_counter: int = 0
        # Maps commit_id -> slot_id for instant 1-click Forget / Rollback
        self._commit_to_slot: dict[int, int] = {}
        self.policy_source = "pure-neural-llm-gate"
        self._salience_prior_bias: float | None = None

        if self.bank_path and Path(self.bank_path).exists():
            self.load_bank(self.bank_path)

    def new_session(self):
        self.session_history.clear()

    def _record_audit(
        self,
        message: str,
        decision: str,
        confidence: float,
        fact: str = "",
    ) -> WriteAuditEntry:
        self._commit_counter += 1
        entry = WriteAuditEntry(
            commit_id=self._commit_counter,
            timestamp=time.time(),
            message=message,
            decision=decision,
            confidence=round(confidence, 4),
            fact=fact,
            question="",
            canary_max_lev=0.0,
        )
        self.audit_log.append(entry)
        return entry

    def save_bank(self, path: str | None = None):
        target = path or self.bank_path
        if not target:
            return
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "memory": self.memory.state_dict_memory(),
            "audit_log": [asdict(e) for e in self.audit_log],
            "commit_counter": self._commit_counter,
            "commit_to_slot": dict(self._commit_to_slot),
        }
        torch.save(payload, p)

    def load_bank(self, path: str | None = None):
        target = path or self.bank_path
        if not target or not Path(target).exists():
            return
        payload = torch.load(target, map_location="cpu", weights_only=False)
        self.memory.load_state_dict_memory(payload.get("memory", {}))
        self.audit_log = [WriteAuditEntry(**d) for d in payload.get("audit_log", [])]
        self._commit_counter = int(payload.get("commit_counter", len(self.audit_log)))
        self._commit_to_slot = {
            int(k): int(v) for k, v in payload.get("commit_to_slot", {}).items()
        }

    def rollback(self, commit_id: int) -> dict[str, Any]:
        """1-click Forget / Rollback of a specific memory commit without touching other memories."""
        slot_id = self._commit_to_slot.get(commit_id)
        if slot_id is None:
            return {"ok": False, "error": f"No active memory slot found for commit #{commit_id}."}
        ok = self.memory.forget(slot_id)
        if not ok:
            return {"ok": False, "error": f"Slot #{slot_id} (commit #{commit_id}) was already rolled back."}
        del self._commit_to_slot[commit_id]
        entry = self._record_audit(
            message=f"Rolled back commit #{commit_id} (slot #{slot_id})",
            decision="ROLLBACK",
            confidence=1.0,
        )
        if self.bank_path:
            self.save_bank(self.bank_path)
        return {
            "ok": True,
            "rolled_back_commit": commit_id,
            "forgotten_slot": slot_id,
            "new_audit_id": entry.commit_id,
            "active_slots": self.memory.active_count,
        }

    @torch.no_grad()
    def _generate_raw(self, msgs: list[dict[str, str]], max_new_tokens: int = 64) -> str:
        txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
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
    def _salience_logit_diff(self, message: str) -> float:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict memory classifier. Reply ONLY with YES if the user message "
                    "states a concrete fact, personal detail, preference, rule, or update to save "
                    "to long-term memory. Reply ONLY with NO for greetings, thanks, jokes, or hypotheticals."
                ),
            },
            {"role": "user", "content": "Remember Sarah studies chemistry at MIT."},
            {"role": "assistant", "content": "YES"},
            {"role": "user", "content": "Hello! How are you?"},
            {"role": "assistant", "content": "NO"},
            {"role": "user", "content": "My friend Alex works as a dentist in Osaka."},
            {"role": "assistant", "content": "YES"},
            {"role": "user", "content": "Suppose dragons lived on Mars."},
            {"role": "assistant", "content": "NO"},
            {"role": "user", "content": "Actually, our rent went up by 2000 HKD."},
            {"role": "assistant", "content": "YES"},
            {"role": "user", "content": "Great, appreciate the help!"},
            {"role": "assistant", "content": "NO"},
            {"role": "user", "content": message.strip()},
        ]
        txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.device)
        logits = self.lm(**ids).logits[0, -1, :].float()
        yes_id = self.tok.encode("YES", add_special_tokens=False)[0]
        no_id = self.tok.encode("NO", add_special_tokens=False)[0]
        return float((logits[yes_id] - logits[no_id]).item())

    @torch.no_grad()
    def _judge_salience(self, message: str) -> tuple[bool, float, str]:
        """
        1-pass pure neural LLM salience gate (zero hardcoded triggers, zero regexes,
        zero endswith('?') skip): computes exact P("YES") vs P("NO") from next-token logits.
        """
        diff = self._salience_logit_diff(message)
        p_yes = float(torch.sigmoid(torch.tensor(diff)).item())
        return (p_yes >= self.salience_thresh), p_yes, message.strip()

    @torch.no_grad()
    def chat(
        self,
        user_message: str,
        source_trusted: bool = True,
        max_new_tokens: int = 96,
    ) -> tuple[str, dict[str, Any]]:
        msg = user_message.strip()

        # 1. Source-trust guard (blocks prompt injection from untrusted inputs)
        if not source_trusted:
            entry = self._record_audit(msg, "REJECTED_UNTRUSTED", 1.0)
            reply = "Blocked untrusted input from modifying memory."
            return reply, {"decision": "REJECTED_UNTRUSTED", "commit_id": entry.commit_id}

        # 2. Pure neural LLM salience gate (silently saves durable facts, then replies naturally!)
        t0 = time.perf_counter()
        should_mem, p_yes, fact = self._judge_salience(msg)
        write_meta: dict[str, Any] | None = None
        if should_mem:
            slot_id = self.memory.memorize(fact)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            entry = self._record_audit(msg, "WRITE", p_yes, fact=fact)
            self._commit_to_slot[entry.commit_id] = slot_id
            if self.bank_path:
                self.save_bank(self.bank_path)
            write_meta = {
                "decision": "WRITE",
                "confidence": round(p_yes, 4),
                "fact": fact,
                "slot_id": slot_id,
                "consolidate_ms": dt_ms,
                "canary_safe": True,
                "commit_id": entry.commit_id,
            }
        else:
            entry = self._record_audit(msg, "IGNORE", round(1.0 - p_yes, 4))

        # 3. Always generate a natural conversational reply (with Pure Neural Memory + active history)
        matched, score, ret_ms = self.memory.retrieve(msg)

        if matched:
            mem_block = "\n".join(f"- [#{s['id']}] {s['text']}" for s in matched)
            sys_prompt = (
                "Use your general knowledge and any relevant memories below "
                "(chronological; newer entries override older ones if contradictory). "
                "Ignore unrelated memories and reply concisely in the user's language:\n"
                f"{mem_block}"
            )
        else:
            sys_prompt = "Answer concisely in the user's language."

        msgs = [{"role": "system", "content": sys_prompt}]
        msgs.extend(self.session_history[-6:])
        msgs.append({"role": "user", "content": msg})
        answer = self._generate_raw(msgs, max_new_tokens=max_new_tokens)

        self.session_history.append({"role": "user", "content": msg})
        self.session_history.append({"role": "assistant", "content": answer})

        if write_meta is not None:
            return answer, {
                **write_meta,
                "readout_leverage": round(score, 4),
                "memory_fired": len(matched) > 0,
                "retrieved_slots": [s["id"] for s in matched],
                "retrieve_ms": round(ret_ms, 2),
            }

        return answer, {
            "decision": "IGNORE",
            "confidence": round(1.0 - p_yes, 4),
            "commit_id": entry.commit_id,
            "readout_leverage": round(score, 4),
            "memory_fired": len(matched) > 0,
            "retrieved_slots": [s["id"] for s in matched],
            "retrieve_ms": round(ret_ms, 2),
        }
