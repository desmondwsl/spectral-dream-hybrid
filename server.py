"""
Production FastAPI Server for Spectral Dream MoE — Dual-Backend (`--backend neural | moe`).

Backends:
  - `neural` (default): `NeuralLifelongAgent` + `PureNeuralSpectralMemory`
      100% pure neural CLS + ColBERT MaxSim episodic memory (zero stop words, zero regexes,
      open-ended multi-fact reasoning & creative synthesis).
  - `moe`: `LifelongChatAgent` + `BGEMultiLayerDreamLLM` + `CoarseToFineDreamMoE`
      Pure in-weight, bufferless Spectral Dream MoE (0 extra prompt tokens, Woodbury RLS,
      Spectral Dreaming, PSD downdating, GRPO write-gate, Canary Circuit Breaker).

Usage:
  PYTHONPATH=. python3 server.py --backend neural --model Qwen/Qwen2.5-7B-Instruct --port 8000
  PYTHONPATH=. python3 server.py --backend moe    --model Qwen/Qwen2.5-7B-Instruct --port 8000
"""

from __future__ import annotations

import argparse
import importlib.machinery
import os
import re
import sys
import threading
import time
import types
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _install_numpy2_compat_shims_if_needed():
    try:
        import scipy.optimize  # noqa: F401
        return
    except Exception:
        pass
    for mod_name in (
        "scipy",
        "scipy.optimize",
        "scipy.special",
        "scipy.stats",
        "sklearn",
        "sklearn.metrics",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            sys.modules[mod_name] = m
    sys.modules["sklearn.metrics"].roc_curve = None
    sys.modules["scipy.optimize"].linear_sum_assignment = None


_install_numpy2_compat_shims_if_needed()

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from spectral_dream_moe import (
    BGEMultiLayerDreamLLM,
    LifelongChatAgent,
    NeuralLifelongAgent,
    SleepConsolidator,
)

BASE_DIR = Path(__file__).resolve().parent
UI_PATH = BASE_DIR / "ui" / "index.html"
DEFAULT_BANKS_DIR = BASE_DIR / "memory_banks"
DEFAULT_GRPO_CKPT = str(BASE_DIR / "results" / "stage3_grpo_write_gate.pt")

CALIB_QUESTIONS = [
    "Where is Apple headquartered?",
    "Where is Google headquartered?",
    "What is the capital of France?",
    "Who is the CEO of Microsoft?",
    "In which city is Sony based?",
    "What language is spoken in Brazil?",
    "Where is Toyota headquartered?",
    "What is the capital of Italy?",
    "Where is BMW headquartered?",
    "What is the currency of Japan?",
    "Where is Spotify headquartered?",
    "What is the capital of Germany?",
]


def _sanitize_tenant_id(tenant_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", tenant_id.strip())
    return clean[:48] or "default"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    tenant_id: str = "default"
    source_trusted: bool = True
    max_new_tokens: int = Field(96, ge=8, le=512)


class SessionRequest(BaseModel):
    tenant_id: str = "default"


class RollbackRequest(BaseModel):
    tenant_id: str = "default"
    commit_id: int


class SleepRequest(BaseModel):
    tenant_id: str = "default"
    epochs: int = Field(3, ge=1, le=12)
    prune_verified: bool = False


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "spectral-dream-moe"
    messages: list[OpenAIMessage]
    max_tokens: int = 96
    temperature: float = 0.0
    source_trusted: bool = True


class NeuralTenantRuntime:
    """Backend `neural`: PureNeuralSpectralMemory (CLS + ColBERT MaxSim)."""

    backend_name = "neural"

    def __init__(
        self,
        model_name: str,
        bge_name: str = "BAAI/bge-small-en-v1.5",
        banks_dir: Path = DEFAULT_BANKS_DIR,
        device: str | None = None,
        thresh: float = 0.59,
        salience_thresh: float = 0.50,
    ):
        self.model_name = model_name
        self.banks_dir = Path(banks_dir) / "neural"
        self.lora_dir = Path(banks_dir) / "lora"
        self.banks_dir.mkdir(parents=True, exist_ok=True)
        self.lora_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

        self.agent = NeuralLifelongAgent(
            model_name=model_name,
            bge_name=bge_name,
            device=device,
            bank_path=str(self.banks_dir / "default.pt"),
            thresh=thresh,
            salience_thresh=salience_thresh,
        )
        self.sleep_consolidator = SleepConsolidator(
            self.agent.lm, self.agent.tok, rank=16, alpha=32.0
        )
        default_lora = self.lora_dir / "default.pt"
        if default_lora.exists():
            self.sleep_consolidator.load_lora(default_lora)

        self.active_tenant = "default"
        self._tenant_cache: dict[str, dict[str, Any]] = {}
        self._save_active_to_cache()

    def _bank_file(self, tenant_id: str) -> Path:
        return self.banks_dir / f"{_sanitize_tenant_id(tenant_id)}.pt"

    def _lora_file(self, tenant_id: str) -> Path:
        return self.lora_dir / f"{_sanitize_tenant_id(tenant_id)}.pt"

    def _save_active_to_cache(self):
        self._tenant_cache[self.active_tenant] = {
            "memory": self.agent.memory.state_dict_memory(),
            "lora": self.sleep_consolidator.state_dict_lora(),
            "audit_log": list(self.agent.audit_log),
            "commit_counter": self.agent._commit_counter,
            "commit_to_slot": dict(self.agent._commit_to_slot),
            "session_history": list(self.agent.session_history),
        }

    def _switch_tenant_unlocked(self, tenant_id: str) -> str:
        tid = _sanitize_tenant_id(tenant_id)
        if tid == self.active_tenant:
            return tid
        self._save_active_to_cache()
        self.active_tenant = tid
        bank_path = self._bank_file(tid)
        lora_path = self._lora_file(tid)
        self.agent.bank_path = str(bank_path)

        if tid in self._tenant_cache:
            b = self._tenant_cache[tid]
            self.agent.memory.load_state_dict_memory(b["memory"])
            self.sleep_consolidator.load_state_dict_lora(b["lora"])
            self.agent.audit_log = list(b["audit_log"])
            self.agent._commit_counter = int(b["commit_counter"])
            self.agent._commit_to_slot = dict(b["commit_to_slot"])
            self.agent.session_history = list(b["session_history"])
        elif bank_path.exists():
            self.agent.load_bank(str(bank_path))
            self.sleep_consolidator.load_lora(lora_path)
            self.agent.session_history = []
        else:
            self.agent.memory.load_state_dict_memory({"slots": []})
            self.sleep_consolidator.reset()
            self.agent.audit_log = []
            self.agent._commit_counter = 0
            self.agent._commit_to_slot = {}
            self.agent.session_history = []
        return tid

    def _status_unlocked(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "model": self.model_name,
            "device": str(self.agent.device),
            "policy_source": self.agent.policy_source,
            "tenant_id": self.active_tenant,
            "num_experts": self.agent.memory.active_count,
            "memory_mb": round(self.agent.memory.persistent_memory_mb(), 3),
            "audit_count": len(self.agent.audit_log),
            "session_turns": len(self.agent.session_history),
        }

    def status_dict(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if tenant_id is not None:
                self._switch_tenant_unlocked(tenant_id)
            return self._status_unlocked()

    def audit_dict(self, tenant_id: str = "default") -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(tenant_id)
            return {
                "tenant_id": self.active_tenant,
                "audit_log": [asdict(e) for e in self.agent.audit_log],
                "rollback_ids": sorted(self.agent._commit_to_slot.keys()),
            }

    def chat(self, req: ChatRequest) -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(req.tenant_id)
            reply, info = self.agent.chat(
                req.message,
                source_trusted=req.source_trusted,
                max_new_tokens=req.max_new_tokens,
            )
            self._save_active_to_cache()
            return {
                "reply": reply,
                "telemetry": info,
                "audit_log": [asdict(e) for e in self.agent.audit_log],
                "rollback_ids": sorted(self.agent._commit_to_slot.keys()),
                "status": self._status_unlocked(),
            }

    def new_session(self, tenant_id: str = "default") -> dict[str, Any]:
        with self.lock:
            tid = self._switch_tenant_unlocked(tenant_id)
            self.agent.new_session()
            self._save_active_to_cache()
            return {"ok": True, "tenant_id": tid, "session_turns": 0}

    def sleep_consolidate(self, req: SleepRequest) -> dict[str, Any]:
        with self.lock:
            tid = self._switch_tenant_unlocked(req.tenant_id)
            report = self.sleep_consolidator.consolidate(
                self.agent.memory.slots,
                epochs=req.epochs,
                prune_verified=req.prune_verified,
            )
            if report.get("status") == "CONSOLIDATED":
                self.sleep_consolidator.save_lora(self._lora_file(tid))
                if req.prune_verified:
                    for sid in report.get("verified_ids", []):
                        self.agent.memory.forget(sid)
                    self.agent.save_bank(self.agent.bank_path)
            self.agent._record_audit(
                message=f"Sleep consolidation: {report.get('status')} (verified={len(report.get('verified_ids', []))})",
                decision="SLEEP",
                confidence=1.0,
            )
            self._save_active_to_cache()
            return {
                "sleep": report,
                "audit_log": [asdict(e) for e in self.agent.audit_log],
                "rollback_ids": sorted(self.agent._commit_to_slot.keys()),
                "status": self._status_unlocked(),
            }

    def rollback(self, req: RollbackRequest) -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(req.tenant_id)
            res = self.agent.rollback(req.commit_id)
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=res.get("error", "Rollback failed"))
            self._save_active_to_cache()
            return {
                "rollback": res,
                "audit_log": [asdict(e) for e in self.agent.audit_log],
                "rollback_ids": sorted(self.agent._commit_to_slot.keys()),
                "status": self._status_unlocked(),
            }


class MoETenantRuntime:
    """Backend `moe`: Pure in-weight, bufferless Spectral Dream MoE (`CoarseToFineDreamMoE`)."""

    backend_name = "moe"

    def __init__(
        self,
        model_name: str,
        bge_name: str = "BAAI/bge-small-en-v1.5",
        banks_dir: Path = DEFAULT_BANKS_DIR,
        grpo_ckpt: str = DEFAULT_GRPO_CKPT,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.banks_dir = Path(banks_dir) / "moe"
        self.banks_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

        self.llm = BGEMultiLayerDreamLLM(model_name=model_name, bge_name=bge_name, device=device)
        self.agent = LifelongChatAgent(self.llm, bank_path=str(self.banks_dir / "default.pt"))
        self.agent.initialize(CALIB_QUESTIONS, grpo_ckpt=grpo_ckpt)

        self._blank_calibrated_state = self.llm.boundary_memory.state_dict_memory()
        self.active_tenant = "default"
        self._tenant_cache: dict[str, dict[str, Any]] = {}
        self._save_active_to_cache()

    def _bank_file(self, tenant_id: str) -> Path:
        return self.banks_dir / f"{_sanitize_tenant_id(tenant_id)}.pt"

    def _save_active_to_cache(self):
        self._tenant_cache[self.active_tenant] = {
            "memory": self.llm.boundary_memory.state_dict_memory(),
            "audit_log": list(self.agent.gate.audit_log),
            "commit_counter": self.agent.gate._commit_counter,
            "snapshots": dict(self.agent._snapshots),
            "session_history": list(self.agent.session_history),
        }

    def _switch_tenant_unlocked(self, tenant_id: str) -> str:
        tid = _sanitize_tenant_id(tenant_id)
        if tid == self.active_tenant:
            return tid
        self._save_active_to_cache()
        self.active_tenant = tid
        bank_path = self._bank_file(tid)
        self.agent.bank_path = str(bank_path)

        if tid in self._tenant_cache:
            b = self._tenant_cache[tid]
            self.llm.boundary_memory.load_state_dict_memory(b["memory"])
            self.agent.gate.audit_log = list(b["audit_log"])
            self.agent.gate._commit_counter = int(b["commit_counter"])
            self.agent._snapshots = dict(b["snapshots"])
            self.agent.session_history = list(b["session_history"])
        elif bank_path.exists():
            self.agent.load_bank(str(bank_path))
            self.agent._snapshots = {}
            self.agent.session_history = []
        else:
            self.llm.boundary_memory.load_state_dict_memory(self._blank_calibrated_state)
            self.agent.gate.audit_log = []
            self.agent.gate._commit_counter = 0
            self.agent._snapshots = {}
            self.agent.session_history = []
        return tid

    def _status_unlocked(self) -> dict[str, Any]:
        mem = self.llm.boundary_memory
        return {
            "backend": self.backend_name,
            "model": self.model_name,
            "device": str(self.llm.device),
            "policy_source": f"moe:{self.agent.gate.policy_source}",
            "tenant_id": self.active_tenant,
            "num_experts": mem.num_experts,
            "memory_mb": round(mem.persistent_memory_mb(), 2),
            "audit_count": len(self.agent.gate.audit_log),
            "session_turns": len(self.agent.session_history),
        }

    def status_dict(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if tenant_id is not None:
                self._switch_tenant_unlocked(tenant_id)
            return self._status_unlocked()

    def audit_dict(self, tenant_id: str = "default") -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(tenant_id)
            return {
                "tenant_id": self.active_tenant,
                "audit_log": [asdict(e) for e in self.agent.gate.audit_log],
                "rollback_ids": sorted(self.agent._snapshots.keys()),
            }

    def chat(self, req: ChatRequest) -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(req.tenant_id)
            reply, info = self.agent.chat(
                req.message,
                source_trusted=req.source_trusted,
                max_new_tokens=req.max_new_tokens,
            )
            self._save_active_to_cache()
            return {
                "reply": reply,
                "telemetry": info,
                "audit_log": [asdict(e) for e in self.agent.gate.audit_log],
                "rollback_ids": sorted(self.agent._snapshots.keys()),
                "status": self._status_unlocked(),
            }

    def new_session(self, tenant_id: str = "default") -> dict[str, Any]:
        with self.lock:
            tid = self._switch_tenant_unlocked(tenant_id)
            self.agent.new_session()
            self._save_active_to_cache()
            return {"ok": True, "tenant_id": tid, "session_turns": 0}

    def sleep_consolidate(self, req: SleepRequest) -> dict[str, Any]:
        with self.lock:
            tid = self._switch_tenant_unlocked(req.tenant_id)
            report = self.sleep_consolidator.consolidate(
                self.agent.memory.slots,
                epochs=req.epochs,
                prune_verified=req.prune_verified,
            )
            if report.get("status") == "CONSOLIDATED":
                self.sleep_consolidator.save_lora(self._lora_file(tid))
                if req.prune_verified:
                    for sid in report.get("verified_ids", []):
                        self.agent.memory.forget(sid)
                    self.agent.save_bank(self.agent.bank_path)
            self.agent._record_audit(
                message=f"Sleep consolidation: {report.get('status')} (verified={len(report.get('verified_ids', []))})",
                decision="SLEEP",
                confidence=1.0,
            )
            self._save_active_to_cache()
            return {
                "sleep": report,
                "audit_log": [asdict(e) for e in self.agent.audit_log],
                "rollback_ids": sorted(self.agent._commit_to_slot.keys()),
                "status": self._status_unlocked(),
            }

    def rollback(self, req: RollbackRequest) -> dict[str, Any]:
        with self.lock:
            self._switch_tenant_unlocked(req.tenant_id)
            res = self.agent.rollback(req.commit_id)
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=res.get("error", "Rollback failed"))
            self._save_active_to_cache()
            return {
                "rollback": res,
                "audit_log": [asdict(e) for e in self.agent.gate.audit_log],
                "rollback_ids": sorted(self.agent._snapshots.keys()),
                "status": self._status_unlocked(),
            }


def create_app(
    backend: str = "neural",
    model_name: str | None = None,
    bge_name: str = "BAAI/bge-small-en-v1.5",
    banks_dir: Path = DEFAULT_BANKS_DIR,
    grpo_ckpt: str = DEFAULT_GRPO_CKPT,
    device: str | None = None,
    thresh: float = 0.59,
    salience_thresh: float = 0.50,
    runtime: Any | None = None,
) -> FastAPI:
    backend = backend.lower().strip()
    if backend not in ("neural", "moe"):
        raise ValueError(f"Unsupported backend '{backend}'. Choose 'neural' or 'moe'.")

    app = FastAPI(title=f"Spectral Dream MoE — Lifelong Chat ({backend})", version="2.1.0")
    model = model_name or os.environ.get("SDM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

    if runtime is not None:
        rt = runtime
    elif backend == "moe":
        rt = MoETenantRuntime(
            model_name=model,
            bge_name=bge_name,
            banks_dir=banks_dir,
            grpo_ckpt=grpo_ckpt,
            device=device,
        )
    else:
        rt = NeuralTenantRuntime(
            model_name=model,
            bge_name=bge_name,
            banks_dir=banks_dir,
            device=device,
            thresh=thresh,
            salience_thresh=salience_thresh,
        )
    app.state.runtime = rt

    @app.get("/", response_class=HTMLResponse)
    def index():
        if not UI_PATH.exists():
            return HTMLResponse("<h1>UI not found. Create ui/index.html.</h1>", status_code=404)
        return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status(tenant_id: str = "default"):
        return rt.status_dict(tenant_id=tenant_id)

    @app.post("/api/chat")
    def api_chat(req: ChatRequest):
        return rt.chat(req)

    @app.post("/api/session/new")
    def api_new_session(req: SessionRequest):
        return rt.new_session(req.tenant_id)

    @app.get("/api/memory/audit")
    def api_memory_audit(tenant_id: str = "default"):
        return rt.audit_dict(tenant_id=tenant_id)

    @app.post("/api/memory/rollback")
    def api_memory_rollback(req: RollbackRequest):
        return rt.rollback(req)

    @app.post("/api/memory/sleep")
    def api_memory_sleep(req: SleepRequest):
        if not hasattr(rt, "sleep_consolidate"):
            raise HTTPException(status_code=400, detail="Sleep consolidation requires --backend neural.")
        return rt.sleep_consolidate(req)

    @app.post("/v1/chat/completions")
    def openai_chat_completions(
        req: OpenAIChatRequest,
        x_tenant_id: str | None = Header(default="default"),
    ):
        user_msgs = [m.content for m in req.messages if m.role == "user"]
        if not user_msgs:
            raise HTTPException(status_code=400, detail="No user message provided.")
        out = rt.chat(
            ChatRequest(
                message=user_msgs[-1],
                tenant_id=x_tenant_id or "default",
                source_trusted=req.source_trusted,
                max_new_tokens=req.max_tokens,
            )
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": rt.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": out["reply"]},
                    "finish_reason": "stop",
                }
            ],
            "spectral_memory": out["telemetry"],
        }

    return app


def main():
    parser = argparse.ArgumentParser(description="Run Spectral Dream MoE Lifelong Chat Server")
    parser.add_argument("--backend", choices=["neural", "moe"], default="neural")
    parser.add_argument("--model", default=os.environ.get("SDM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--bge", default=os.environ.get("SDM_BGE", "BAAI/bge-small-en-v1.5"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--banks-dir", default=str(DEFAULT_BANKS_DIR))
    parser.add_argument("--device", default=None)
    parser.add_argument("--thresh", type=float, default=0.59)
    parser.add_argument("--salience-thresh", type=float, default=0.50)
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        backend=args.backend,
        model_name=args.model,
        bge_name=args.bge,
        banks_dir=Path(args.banks_dir),
        device=args.device,
        thresh=args.thresh,
        salience_thresh=args.salience_thresh,
    )
    print(f"\nSpectral Dream MoE UI ({args.backend}) ready at http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
