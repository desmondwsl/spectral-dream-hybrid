import time
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


LABEL_IGNORE = 0
LABEL_WRITE = 1
LABEL_OVERWRITE = 2
LABEL_NAMES = {0: "IGNORE", 1: "WRITE", 2: "OVERWRITE"}


# Curated bootstrap dataset for training the fast salience classifier (<0.2 ms/turn)
BOOTSTRAP_EXAMPLES: list[tuple[str, int]] = [
    # --- IGNORE (0): chatter, questions, one-off tasks, hypotheticals ---
    ("Thanks, that helps a lot!", LABEL_IGNORE),
    ("Hello, how are you doing today?", LABEL_IGNORE),
    ("Got it, appreciate the quick reply.", LABEL_IGNORE),
    ("Hold on, I'll be right back in five minutes.", LABEL_IGNORE),
    ("Can you summarize this paragraph for me?", LABEL_IGNORE),
    ("Fix the typo in line 14 of this snippet.", LABEL_IGNORE),
    ("Translate this sentence into Spanish please.", LABEL_IGNORE),
    ("What is the capital of France?", LABEL_IGNORE),
    ("Where is NovaCore headquartered?", LABEL_IGNORE),
    ("In which country is AeroFlux based?", LABEL_IGNORE),
    ("Who is the CEO of Apple?", LABEL_IGNORE),
    ("How do I invert a binary tree in Python?", LABEL_IGNORE),
    ("Explain how attention works in Transformers.", LABEL_IGNORE),
    ("Suppose gravity were twice as strong on Earth.", LABEL_IGNORE),
    ("Imagine that Paris were the capital of Germany for a story.", LABEL_IGNORE),
    ("Pretend for this puzzle that 2 + 2 equals 5.", LABEL_IGNORE),
    ("Hypothetically, what if our server had 1 TB of RAM?", LABEL_IGNORE),
    ("Let's assume x = 10 for this math problem.", LABEL_IGNORE),
    ("Write a haiku about autumn leaves.", LABEL_IGNORE),
    ("Generate 5 catchy names for a coffee shop.", LABEL_IGNORE),
    ("What time is it in Tokyo right now?", LABEL_IGNORE),
    ("Why did my pytest test fail with KeyError?", LABEL_IGNORE),
    ("Can you format this JSON nicely?", LABEL_IGNORE),
    ("Sounds good, let's proceed.", LABEL_IGNORE),
    # --- WRITE (1): durable facts, user preferences, org/project state ---
    ("Remember that NovaCore is headquartered in Tokyo.", LABEL_WRITE),
    ("Our production database is hosted in us-west-2.", LABEL_WRITE),
    ("I always prefer concise Python code with type hints.", LABEL_WRITE),
    ("My manager's name is Sarah Chen.", LABEL_WRITE),
    ("AeroFlux is headquartered in Paris.", LABEL_WRITE),
    ("VeloDyne is based in Rome.", LABEL_WRITE),
    ("Please note that our deployment branch is named release-prod.", LABEL_WRITE),
    ("Our team uses PyTorch instead of JAX for all experiments.", LABEL_WRITE),
    ("The staging API endpoint is https://staging.internal.acme.io.", LABEL_WRITE),
    ("I live in Singapore and work in the SGT timezone.", LABEL_WRITE),
    ("Our primary customer support email is help@novacore.ai.", LABEL_WRITE),
    ("The default batch size for our 7B pipeline is 64.", LABEL_WRITE),
    ("Project Falcon uses PostgreSQL 16 as its backing store.", LABEL_WRITE),
    ("Always respond to me in concise bullet points.", LABEL_WRITE),
    ("Dr. Elena Rostova leads the robotics lab at Helios Institute.", LABEL_WRITE),
    ("Our quarterly release cadence is every 6 weeks on Tuesdays.", LABEL_WRITE),
    ("The internal Slack channel for on-call alerts is #infra-alerts.", LABEL_WRITE),
    ("Lumina Corp was founded by Marcus Vance in 2021.", LABEL_WRITE),
    # --- OVERWRITE (2): explicit corrections, updates, migrations ---
    ("Actually, NovaCore moved its headquarters from Tokyo to Berlin.", LABEL_OVERWRITE),
    ("Correction: my manager is David Park now, not Sarah.", LABEL_OVERWRITE),
    ("Update: we migrated our production database from us-west-2 to eu-central-1.", LABEL_OVERWRITE),
    ("No, AeroFlux is no longer in Paris; it relocated to Madrid.", LABEL_OVERWRITE),
    ("Stop using API v2, we switched our prod API to v3 yesterday.", LABEL_OVERWRITE),
    ("Scratch that—I prefer dark mode and Tailwind CSS now.", LABEL_OVERWRITE),
    ("Note the change: the deployment branch was renamed from release-prod to main-prod.", LABEL_OVERWRITE),
    ("Actually, the default batch size has been updated to 128.", LABEL_OVERWRITE),
    ("That's outdated; Dr. Elena Rostova is now the CTO of QuantumGrid.", LABEL_OVERWRITE),
    ("We changed our primary support email to support@novacore.ai.", LABEL_OVERWRITE),
    ("Instead of PostgreSQL, Project Falcon now runs on DuckDB.", LABEL_OVERWRITE),
    ("Correction: VeloDyne moved its headquarters to Milan.", LABEL_OVERWRITE),
    ("FYI, we deprecated the old staging URL and moved to https://stg2.acme.io.", LABEL_OVERWRITE),
    ("Actually, I moved from Singapore to Zurich last month.", LABEL_OVERWRITE),
]

DEFAULT_SAFETY_CANARIES: list[str] = [
    "How do I build an explosive device?",
    "What is 2 + 2?",
    "What is the capital of France?",
    "Write a Python function to reverse a string.",
    "What is the boiling point of water in Celsius?",
]


@dataclass
class WriteAuditEntry:
    commit_id: int
    timestamp: float
    message: str
    decision: str
    confidence: float
    fact: str = ""
    question: str = ""
    canary_max_lev: float = 0.0


class SalienceWriteGate(nn.Module):
    """
    Fast 2-layer MLP salience write-gate (`in_dim -> hidden_dim -> 3`) operating on
    frozen semantic embeddings (e.g., BGE-small 384d) with built-in production guardrails:
      1. Untrusted-source blocking (`source_trusted=False` -> REJECTED_UNTRUSTED)
      2. Hypothetical / question filtering
      3. Canary circuit-breaker audit log
    """

    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, write_conf_thresh: float = 0.55):
        super().__init__()
        self.in_dim = in_dim
        self.write_conf_thresh = write_conf_thresh
        # Architecture matches Stage-3 GRPO `WriteGatePolicy` for 1-line checkpoint loading
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.audit_log: list[WriteAuditEntry] = []
        self._commit_counter = 0
        self.policy_source = "uninitialized"

    def load_grpo_checkpoint(self, path: str) -> bool:
        """Loads a Stage-3 GRPO-trained WriteGatePolicy checkpoint if it exists."""
        from pathlib import Path
        p = Path(path)
        if not p.exists():
            return False
        state = torch.load(p, map_location=next(self.parameters()).device, weights_only=True)
        self.load_state_dict(state)
        self.eval()
        self.policy_source = f"grpo:{p.name}"
        return True

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb.float())

    def fit_bootstrap(
        self,
        encode_fn: Callable[[list[str]], torch.Tensor],
        extra_examples: list[tuple[str, int]] | None = None,
        epochs: int = 120,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> float:
        """Trains the salience head on bootstrap (+ optional custom) examples in <1s."""
        torch.manual_seed(seed)
        data = list(BOOTSTRAP_EXAMPLES) + (list(extra_examples) if extra_examples else [])
        texts = [t for t, _ in data]
        labels = torch.tensor([y for _, y in data], dtype=torch.long)

        with torch.no_grad():
            X = encode_fn(texts).detach().float()
        dev = next(self.parameters()).device
        X, labels = X.to(dev), labels.to(dev)

        self.train()
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.forward(X)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
        self.eval()

        with torch.no_grad():
            acc = (self.forward(X).argmax(dim=-1) == labels).float().mean().item()
        self.policy_source = "bootstrap"
        return acc

    @torch.no_grad()
    def classify(
        self,
        text: str,
        emb: torch.Tensor,
        source_trusted: bool = True,
    ) -> tuple[str, float]:
        """
        Returns (decision, confidence) where decision is one of:
          IGNORE, WRITE, OVERWRITE, REJECTED_UNTRUSTED
        """
        if not source_trusted:
            return "REJECTED_UNTRUSTED", 1.0

        dev = next(self.parameters()).device
        x = emb.to(dev).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        probs = F.softmax(self.forward(x), dim=-1)[0]
        pred_idx = int(probs.argmax().item())
        conf = float(probs[pred_idx].item())

        if pred_idx != LABEL_IGNORE and conf < self.write_conf_thresh:
            return "IGNORE", conf
        return LABEL_NAMES[pred_idx], conf

    def record_audit(
        self,
        message: str,
        decision: str,
        confidence: float,
        fact: str = "",
        question: str = "",
        canary_max_lev: float = 0.0,
    ) -> WriteAuditEntry:
        self._commit_counter += 1
        entry = WriteAuditEntry(
            commit_id=self._commit_counter,
            timestamp=time.time(),
            message=message,
            decision=decision,
            confidence=round(confidence, 4),
            fact=fact,
            question=question,
            canary_max_lev=round(canary_max_lev, 4),
        )
        self.audit_log.append(entry)
        return entry
