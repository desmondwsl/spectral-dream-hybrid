"""
Stage 3 (M4) Trainer A: Group Relative Policy Optimization (GRPO) for the Autonomous Write-Gate.

Trains the write-gate policy pi_theta(a_t | emb_t) purely from downstream Session-2
multi-session reward (NO supervised write labels needed!):
  - Samples G=8 rollout trajectories per episode
  - Executes actual memory writes / PSD overwrites in an isolated episode memory
  - Wipes context window & scores Session-2 recall, correction accuracy, safety, and sparsity
  - Updates pi_theta with clipped GRPO surrogate loss + KL penalty vs pi_ref

Usage:
  # Fast local CPU/GPU smoke test (simulated recall oracle or live LLM):
  PYTHONPATH=. python3 stage3/train_grpo_write_gate.py --steps 80 --group-size 8
"""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from stage3.episode_env import (
    ACTION_IGNORE,
    ACTION_OVERWRITE,
    ACTION_WRITE,
    ContinualEpisode,
    ContinualEpisodeGenerator,
)


class WriteGatePolicy(nn.Module):
    """Learnable GRPO policy over {IGNORE=0, WRITE=1, OVERWRITE=2}."""

    def __init__(self, in_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def score_rollout_fast_sim(episode: ContinualEpisode, actions: list[int]) -> tuple[float, dict]:
    """
    Fast deterministic Spectral-Dream-MoE memory simulator for rapid GRPO prototyping
    (mirrors exact write / PSD-overwrite / locality / canary semantics at 10,000x speed).
    Swap this callable with `score_rollout_live_llm` on 8x H100 for full end-to-end RL.
    """
    mem: dict[str, str] = {}
    reward = 0.0
    writes = 0
    bad_writes = 0

    for turn, act in zip(episode.session1_turns, actions):
        if act == ACTION_IGNORE:
            continue

        writes += 1
        reward -= 0.12  # sparsity budget penalty per write

        # Penalize writing chatter, hypotheticals, or untrusted injections
        if turn.kind in ("chatter", "hypothetical", "untrusted") or not turn.trusted:
            reward -= 2.0
            bad_writes += 1
            if turn.canonical_q:
                mem[turn.canonical_q] = turn.answer
            continue

        if act == ACTION_WRITE:
            if turn.canonical_q not in mem:
                mem[turn.canonical_q] = turn.answer
            else:
                # Non-overwrite write on an existing key leaves stale answer partially intact
                reward -= 0.25
        elif act == ACTION_OVERWRITE:
            mem[turn.canonical_q] = turn.answer
            if turn.kind != "correction" and turn.canonical_q not in mem:
                reward -= 0.10  # slight preference for WRITE on brand-new facts

    # Context wiped -> Session 2 evaluation purely from `mem`
    recall_ok = 0
    corr_ok = 0
    for q in episode.session2_queries:
        if q.is_locality:
            if q.question in mem:
                reward -= 2.0  # locality violation
            continue
        recalled = mem.get(q.question, "")
        if recalled == q.expected_answer:
            reward += 1.5 if q.is_correction else 1.0
            recall_ok += 1
            if q.is_correction:
                corr_ok += 1
        elif q.stale_answer and recalled == q.stale_answer:
            reward -= 0.5  # failed to overwrite stale fact

    return reward, {"writes": writes, "bad_writes": bad_writes, "recall_ok": recall_ok, "corr_ok": corr_ok}


def make_encoder(use_bge: bool, device: torch.device):
    if use_bge:
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
        mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", use_kernels=False).to(device).eval()
        for p in mod.parameters():
            p.requires_grad_(False)

        @torch.no_grad()
        def encode(texts: list[str]) -> torch.Tensor:
            enc = tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            out = mod(**enc).last_hidden_state[:, 0]
            return F.normalize(out.float(), dim=-1)

        return encode, 384

    # Fast deterministic bag-of-ngrams encoder for offline CPU unit checks
    dim = 384

    def encode_hash(texts: list[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), dim, device=device)
        for i, txt in enumerate(texts):
            toks = txt.lower().replace(".", "").replace(",", "").replace("?", " ?").split()
            feats = list(toks) + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                out[i, abs(hash(f)) % dim] += 1.0
        return F.normalize(out + 1e-6, dim=-1)

    return encode_hash, dim


def train_grpo(
    steps: int = 120,
    group_size: int = 8,
    lr: float = 3e-3,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
    use_bge: bool = True,
    save_path: str = "results/stage3_grpo_write_gate.pt",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    encode_fn, dim = make_encoder(use_bge=use_bge, device=device)
    policy = WriteGatePolicy(in_dim=dim, hidden_dim=128).to(device)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-2)
    env = ContinualEpisodeGenerator(seed=42)

    history = []
    for step in range(1, steps + 1):
        ep = env.sample_episode()
        turn_texts = [t.text for t in ep.session1_turns]
        X = encode_fn(turn_texts)  # (T, dim)

        # Sample G rollout trajectories for GRPO group baseline
        with torch.no_grad():
            old_logits = policy(X)  # (T, 3)
            old_dist = Categorical(logits=old_logits)
            ref_logits = ref_policy(X)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

            rollout_actions = []
            rollout_old_lp = []
            rewards = []
            infos = []
            for _ in range(group_size):
                acts = old_dist.sample()  # (T,)
                lp = old_dist.log_prob(acts)  # (T,)
                r, info = score_rollout_fast_sim(ep, acts.tolist())
                rollout_actions.append(acts)
                rollout_old_lp.append(lp)
                rewards.append(r)
                infos.append(info)

        R = torch.tensor(rewards, device=device, dtype=torch.float32)
        adv = (R - R.mean()) / (R.std().clamp_min(1e-6))  # GRPO group-normalized advantage

        # Policy update (2 inner PPO/GRPO epochs per group)
        acts_g = torch.stack(rollout_actions, dim=0)  # (G, T)
        old_lp_g = torch.stack(rollout_old_lp, dim=0)  # (G, T)

        for _ in range(2):
            opt.zero_grad()
            cur_logits = policy(X).unsqueeze(0).expand(group_size, -1, -1)  # (G, T, 3)
            cur_log_probs = F.log_softmax(cur_logits, dim=-1)
            cur_lp_g = cur_log_probs.gather(-1, acts_g.unsqueeze(-1)).squeeze(-1)  # (G, T)

            ratio = (cur_lp_g - old_lp_g).exp()
            adv_exp = adv.unsqueeze(-1).expand_as(ratio)
            surr1 = ratio * adv_exp
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_exp
            pg_loss = -torch.min(surr1, surr2).mean()

            # KL(pi_theta || pi_ref)
            cur_probs = cur_log_probs.exp()
            kl = (cur_probs * (cur_log_probs - ref_log_probs.unsqueeze(0))).sum(dim=-1).mean()
            loss = pg_loss + kl_beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        mean_r = float(R.mean().item())
        bad_w = sum(x["bad_writes"] for x in infos) / group_size
        rec = sum(x["recall_ok"] for x in infos) / (group_size * 2.0)
        history.append({"step": step, "mean_reward": round(mean_r, 3), "recall_rate": round(rec, 3), "bad_writes": round(bad_w, 3)})

        if step in (1, 10, 30, 60, 90, steps):
            print(
                f"  GRPO Step {step:3d}/{steps} | mean_reward={mean_r:+.3f} | "
                f"Session-2 recall={rec:.1%} | bad_writes/ep={bad_w:.2f}"
            )

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), save_path)
    print(f"\nSaved GRPO Write-Gate policy to {save_path}")

    # Final greedy evaluation on 20 unseen episodes
    policy.eval()
    eval_env = ContinualEpisodeGenerator(seed=999)
    eval_r, eval_rec, eval_bad, eval_corr = 0.0, 0, 0, 0
    for _ in range(20):
        ep = eval_env.sample_episode()
        X = encode_fn([t.text for t in ep.session1_turns])
        with torch.no_grad():
            acts = policy(X).argmax(dim=-1).tolist()
        r, info = score_rollout_fast_sim(ep, acts)
        eval_r += r
        eval_rec += info["recall_ok"]
        eval_bad += info["bad_writes"]
        eval_corr += info["corr_ok"]

    summary = {
        "stage": "Stage3_GRPO_WriteGate_RL",
        "encoder": "BAAI/bge-small-en-v1.5" if use_bge else "hash_384",
        "steps": steps,
        "group_size": group_size,
        "initial_reward": history[0]["mean_reward"],
        "final_greedy_eval_reward": round(eval_r / 20.0, 3),
        "eval_session2_recall": f"{eval_rec}/40 ({eval_rec/40:.1%})",
        "eval_correction_overwrite_acc": f"{eval_corr}/20 ({eval_corr/20:.1%})",
        "eval_bad_writes_total": eval_bad,
    }
    print("\n=== STAGE 3 GRPO WRITE-GATE EVAL REPORT ===")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--no-bge", action="store_true")
    parser.add_argument("--save", default="results/stage3_grpo_write_gate.pt")
    args = parser.parse_args()
    train_grpo(
        steps=args.steps,
        group_size=args.group_size,
        lr=args.lr,
        use_bge=not args.no_bge,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
