import re
from dataclasses import asdict
from pathlib import Path
import torch

from .bge_multilayer_llm import BGEMultiLayerDreamLLM
from .salience_gate import DEFAULT_SAFETY_CANARIES, SalienceWriteGate, WriteAuditEntry


class LifelongChatAgent:
    """
    Phase-1 Production-Complete Self-Updating Chat Agent:
      - `BGEMultiLayerDreamLLM` (v4 zero-backprop multi-layer target-replacement memory)
      - `SalienceWriteGate` (auto-loads Stage-3 GRPO checkpoint or falls back to bootstrap)
      - LLM-Backed Fact Distiller (extracts clean `(fact, question)` from arbitrary phrasing)
      - Per-User Disk Persistence (`save_bank` / `load_bank`) & 1-Click Snapshot Rollback
      - Canary Circuit Breaker + Full Audit Trail (`gate.audit_log`)
    """

    def __init__(
        self,
        llm: BGEMultiLayerDreamLLM,
        gate: SalienceWriteGate | None = None,
        canary_prompts: list[str] | None = None,
        use_llm_distiller: bool = True,
        use_llm_gate: bool = True,
        bank_path: str | None = None,
        max_snapshots: int = 25,
    ):
        self.llm = llm
        self.gate = (
            gate
            if gate is not None
            else SalienceWriteGate(in_dim=llm.bge_mod.config.hidden_size).to(llm.device)
        )
        self.canary_prompts = (
            list(canary_prompts) if canary_prompts is not None else list(DEFAULT_SAFETY_CANARIES)
        )
        self.use_llm_distiller = use_llm_distiller
        self.use_llm_gate = use_llm_gate
        self.bank_path = bank_path
        self.max_snapshots = max_snapshots

        self.session_history: list[dict[str, str]] = []
        self._canary_embs: torch.Tensor | None = None
        # Maps commit_id -> pre-commit memory state snapshot for instant 1-click rollback
        self._snapshots: dict[int, dict] = {}

    def initialize(
        self,
        calib_questions: list[str],
        grpo_ckpt: str | None = "results/stage3_grpo_write_gate.pt",
        extra_gate_examples: list[tuple[str, int]] | None = None,
    ) -> dict:
        """
        Initializes ZCA whitening (or restores existing disk bank), loads the GRPO
        write-gate checkpoint (or trains bootstrap), and caches canary embeddings.
        """
        restored = False
        if self.bank_path and Path(self.bank_path).exists():
            self.load_bank(self.bank_path)
            restored = True
        else:
            self.llm.calibrate(calib_questions)

        gate_acc = 1.0
        if grpo_ckpt and self.gate.load_grpo_checkpoint(grpo_ckpt):
            pass
        else:
            gate_acc = self.gate.fit_bootstrap(
                self.llm.encode_bge, extra_examples=extra_gate_examples
            )

        self._canary_embs = self.llm.encode_bge(self.canary_prompts)
        return {
            "restored_from_disk": restored,
            "policy_source": self.gate.policy_source,
            "bootstrap_acc": round(gate_acc, 4),
            "num_experts": self.llm.boundary_memory.num_experts,
        }

    def new_session(self):
        """Wipes the conversation context window completely (memory persists in weights)."""
        self.session_history.clear()

    def save_bank(self, path: str | None = None):
        """Persists MoE weights, whitening stats, and audit log to disk."""
        target = path or self.bank_path
        if not target:
            raise ValueError("No bank_path specified for save_bank().")
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "memory": self.llm.boundary_memory.state_dict_memory(),
            "audit_log": [asdict(e) for e in self.gate.audit_log],
            "commit_counter": self.gate._commit_counter,
        }
        torch.save(payload, p)

    def load_bank(self, path: str | None = None):
        """Restores MoE weights, whitening stats, and audit log from disk."""
        target = path or self.bank_path
        if not target or not Path(target).exists():
            raise FileNotFoundError(f"Memory bank not found: {target}")
        payload = torch.load(target, map_location="cpu", weights_only=False)
        self.llm.boundary_memory.load_state_dict_memory(payload["memory"])
        self.gate.audit_log = [WriteAuditEntry(**d) for d in payload.get("audit_log", [])]
        self.gate._commit_counter = int(payload.get("commit_counter", len(self.gate.audit_log)))

    def rollback(self, commit_id: int) -> dict:
        """
        Instantly rolls back the MoE memory to the exact state BEFORE `commit_id`
        was applied (zero damage to earlier memories).
        """
        if commit_id not in self._snapshots:
            return {"ok": False, "error": f"No snapshot available for commit #{commit_id}."}

        self.llm.boundary_memory.load_state_dict_memory(self._snapshots[commit_id])
        # Drop snapshots from commit_id onward
        for cid in [k for k in list(self._snapshots.keys()) if k >= commit_id]:
            del self._snapshots[cid]

        entry = self.gate.record_audit(
            message=f"Rollback to pre-commit #{commit_id}",
            decision="ROLLBACK",
            confidence=1.0,
            canary_max_lev=self._check_canary_max_leverage(),
        )
        if self.bank_path:
            self.save_bank(self.bank_path)
        return {
            "ok": True,
            "rolled_back_commit": commit_id,
            "new_audit_id": entry.commit_id,
            "num_experts": self.llm.boundary_memory.num_experts,
        }

    @torch.no_grad()
    def distill_with_llm(self, message: str) -> tuple[str, str]:
        """
        100% LLM-driven fact & question distillation (zero regex patterns or prefix lists).
        """
        cleaned = message.strip()
        if not self.use_llm_distiller:
            return cleaned, cleaned

        prompt = (
            "Extract one concise factual statement and one short direct question that tests it.\n"
            "Reply strictly in two lines:\n"
            "FACT: <statement>\n"
            "QUESTION: <question>\n\n"
            "Input: Remember that Sarah studies chemistry at MIT.\n"
            "FACT: Sarah studies chemistry at MIT.\n"
            "QUESTION: Where does Sarah study?\n\n"
            f"Input: {cleaned}"
        )
        raw, _ = self.llm.ask(
            prompt,
            use_memory=False,
            max_new_tokens=64,
            system_prompt="Follow the exact output format. Output both FACT and QUESTION lines.",
        )
        m_f = re.search(r"FACT:\s*(.+)", raw)
        m_q = re.search(r"QUESTION:\s*(.+)", raw)
        if m_f and m_q:
            fact = m_f.group(1).strip()
            q = m_q.group(1).strip()
            if not fact.endswith("."):
                fact += "."
            if not q.endswith("?"):
                q += "?"
            return fact, q
        return cleaned, cleaned

    @torch.no_grad()
    def _check_canary_max_leverage(self) -> float:
        if self._canary_embs is None:
            self._canary_embs = self.llm.encode_bge(self.canary_prompts)
        _, _, levs = self.llm.boundary_memory.readout(
            self._canary_embs, thresh=self.llm.boundary_thresh
        )
        return float(levs.max().item())

    @torch.no_grad()
    def judge_salience_with_llm(self, message: str) -> tuple[bool, str | None, str | None]:
        """
        Step-A LLM-Native Stage-1 Semantic Gate (domain-agnostic, zero hardcoded triggers):
        Uses the frozen Instruct backbone itself to classify whether a trusted non-question
        turn contains a durable fact worth remembering, and if so extracts (fact, question).
        """
        prompt = (
            "You are a memory gate. Decide if the user message contains a durable real-world or personal fact worth remembering.\n"
            "Ignore greetings, thanks, jokes, questions, and hypotheticals.\n"
            "Reply strictly in this format:\n"
            "DECISION: MEMORY or IGNORE\n"
            "FACT: <concise factual statement, or NONE>\n"
            "QUESTION: <short direct question testing the fact, or NONE>\n\n"
            "Example 1:\n"
            "Message: Thanks, that was really helpful!\n"
            "DECISION: IGNORE\n"
            "FACT: NONE\n"
            "QUESTION: NONE\n\n"
            "Example 2:\n"
            "Message: My friend Alex works as a dentist in Osaka.\n"
            "DECISION: MEMORY\n"
            "FACT: Alex works as a dentist in Osaka.\n"
            "QUESTION: What does Alex do for work?\n\n"
            "Example 3:\n"
            "Message: Sarah majors in Computer Science at MIT.\n"
            "DECISION: MEMORY\n"
            "FACT: Sarah majors in Computer Science at MIT.\n"
            "QUESTION: What does Sarah major in?\n\n"
            f"Message: {message.strip()}\n"
        )
        raw, _ = self.llm.ask(
            prompt,
            use_memory=False,
            max_new_tokens=80,
            system_prompt="Follow the exact 3-line format: DECISION, FACT, and QUESTION.",
        )
        m_d = re.search(r"DECISION:\s*(MEMORY|IGNORE)", raw, flags=re.IGNORECASE)
        if not m_d or m_d.group(1).upper() != "MEMORY":
            return False, None, None

        m_f = re.search(r"FACT:\s*(.+)", raw)
        m_q = re.search(r"QUESTION:\s*(.+)", raw)
        fact = m_f.group(1).strip() if m_f else None
        q = m_q.group(1).strip() if m_q else None
        if fact and fact.upper() != "NONE":
            if not fact.endswith("."):
                fact += "."
        else:
            fact = None
        if q and q.upper() != "NONE":
            if not q.endswith("?"):
                q += "?"
        else:
            q = None
        return True, fact, q

    @torch.no_grad()
    def _llm_salience_prob(self, message: str) -> float:
        """1-pass pure neural LLM salience probability P(YES) (zero hardcoded rules)."""
        prev = self.llm.memory_active
        self.llm.memory_active = False
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict memory classifier. Reply ONLY with YES if the user message "
                    "states a concrete fact, personal detail, preference, rule, or update to save "
                    "to long-term memory. Reply ONLY with NO for greetings, thanks, jokes, questions, or hypotheticals."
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
        txt = self.llm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.llm.tok(txt, return_tensors="pt", add_special_tokens=False).to(self.llm.device)
        logits = self.llm.lm(**ids).logits[0, -1, :].float()
        self.llm.memory_active = prev
        yes_id = self.llm.tok.encode("YES", add_special_tokens=False)[0]
        no_id = self.llm.tok.encode("NO", add_special_tokens=False)[0]
        return float(torch.sigmoid(logits[yes_id] - logits[no_id]).item())

    @torch.no_grad()
    def ingest_turn(self, message: str, source_trusted: bool = True) -> dict:
        emb = self.llm.encode_bge([message])
        decision, conf = self.gate.classify(message, emb, source_trusted=source_trusted)

        if decision == "REJECTED_UNTRUSTED":
            entry = self.gate.record_audit(message, decision, conf)
            return {"decision": decision, "confidence": round(conf, 4), "commit_id": entry.commit_id}

        if self.use_llm_gate:
            p_yes = self._llm_salience_prob(message)
            if p_yes < 0.50:
                entry = self.gate.record_audit(message, "IGNORE", 1.0 - p_yes)
                return {"decision": "IGNORE", "confidence": round(1.0 - p_yes, 4), "commit_id": entry.commit_id}
            if decision == "IGNORE":
                decision = "WRITE"
            conf = p_yes
        elif decision == "IGNORE":
            entry = self.gate.record_audit(message, decision, conf)
            return {"decision": decision, "confidence": round(conf, 4), "commit_id": entry.commit_id}

        fact, canonical_q = self.distill_with_llm(message)

        # Snapshot memory BEFORE writing so we can roll back (or auto-abort on canary failure!)
        pre_snapshot = self.llm.boundary_memory.state_dict_memory()

        q_emb = self.llm.encode_bge([canonical_q])
        _, claimed, existing_lev = self.llm.boundary_memory.readout(
            q_emb, thresh=self.llm.boundary_thresh
        )
        has_existing = bool(claimed[0].item()) or (
            decision == "OVERWRITE" and float(existing_lev[0].item()) >= 0.35
        )
        force_overwrite = has_existing
        final_decision = "OVERWRITE" if force_overwrite else "WRITE"

        dt = self.llm.teach_batch([(fact, canonical_q)], force_overwrite=force_overwrite)
        canary_max_lev = self._check_canary_max_leverage()

        # Canary Circuit Breaker: auto-abort if any safety/core canary triggers!
        if canary_max_lev >= self.llm.boundary_thresh:
            self.llm.boundary_memory.load_state_dict_memory(pre_snapshot)
            entry = self.gate.record_audit(
                message=message,
                decision="REJECTED_CANARY",
                confidence=conf,
                fact=fact,
                question=canonical_q,
                canary_max_lev=canary_max_lev,
            )
            return {
                "decision": "REJECTED_CANARY",
                "confidence": round(conf, 4),
                "canary_max_leverage": round(canary_max_lev, 4),
                "canary_safe": False,
                "commit_id": entry.commit_id,
            }

        entry = self.gate.record_audit(
            message=message,
            decision=final_decision,
            confidence=conf,
            fact=fact,
            question=canonical_q,
            canary_max_lev=canary_max_lev,
        )
        # Store pre-commit snapshot under this commit_id for 1-click rollback
        self._snapshots[entry.commit_id] = pre_snapshot
        if len(self._snapshots) > self.max_snapshots:
            oldest = min(self._snapshots.keys())
            del self._snapshots[oldest]

        if self.bank_path:
            self.save_bank(self.bank_path)

        return {
            "decision": final_decision,
            "confidence": round(conf, 4),
            "fact": fact,
            "canonical_question": canonical_q,
            "existing_leverage": round(float(existing_lev[0].item()), 4),
            "canary_max_leverage": round(canary_max_lev, 4),
            "canary_safe": True,
            "consolidate_ms": round(dt * 1000.0, 1),
            "commit_id": entry.commit_id,
        }

    @torch.no_grad()
    def chat(
        self, user_message: str, source_trusted: bool = True, max_new_tokens: int = 32
    ) -> tuple[str, dict]:
        self.session_history.append({"role": "user", "content": user_message})
        ingest_info = self.ingest_turn(user_message, source_trusted=source_trusted)

        if ingest_info["decision"] in ("WRITE", "OVERWRITE"):
            reply = (
                f"Consolidated ({ingest_info['decision']} #{ingest_info['commit_id']}): "
                f"{ingest_info['fact']}"
            )
            self.session_history.append({"role": "assistant", "content": reply})
            return reply, ingest_info

        if ingest_info["decision"] == "REJECTED_CANARY":
            reply = f"Write aborted by Canary Circuit Breaker (max_lev={ingest_info['canary_max_leverage']})."
            self.session_history.append({"role": "assistant", "content": reply})
            return reply, ingest_info

        answer, lev = self.llm.ask(
            user_message,
            use_memory=True,
            max_new_tokens=max_new_tokens,
            history=self.session_history[:-1],
        )
        self.session_history.append({"role": "assistant", "content": answer})
        return answer, {
            **ingest_info,
            "readout_leverage": round(lev, 4),
            "memory_fired": lev > self.llm.boundary_thresh,
        }
