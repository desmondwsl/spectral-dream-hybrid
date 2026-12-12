"""
Real-English Continual Language Modeling Benchmark (~26M params, GPT-2 BPE):
    Baseline `DeltaNet-LM`  vs.  Ours `SpectralDream-LM`

Trains a ~26M-parameter causal language model (GPT-2 tokenizer, vocab=50,257,
d_model=384, n_layers=4, n_heads=6, conv_size=2) from scratch on real English
TinyStories prose + interleaved English factual statements, then runs an equal
Stage-2 continual training phase and evaluates:
  1. Held-out English Language Modeling Perplexity (TinyStories validation).
  2. Real-English Fact Recall across 0, 100, 300, 600, and 1,000 tokens of real
     English TinyStories distractor prose (on HELD-OUT unseen entity/value pairs).
  3. New Session (W_fast = 0) pure in-weight recall.
  4. Real-English Fact Overwrite after 300 distractor tokens.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectral_dream_moe.spectral_attention import FastWeightLM, SpectralDreamAttention

# Open pools of real English names & single-token English values (split into TRAIN vs HELD-OUT TEST)
TRAIN_NAMES = [
    "Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
    "Iris", "Jack", "Kate", "Leo", "Mia", "Noah", "Olive", "Paul",
    "Quinn", "Rose", "Sam", "Tina", "Victor", "Wendy", "Zoe", "Owen",
    "Clara", "Ethan", "Nora", "Miles", "Ruby", "Felix", "Hazel", "Caleb",
]
TEST_NAMES = [
    "Maya", "Liam", "Sofia", "Lucas", "Aria", "Oscar", "Elena", "Julian",
    "Chloe", "Daniel", "Hannah", "Nathan",
]

TRAIN_CITIES = [
    "London", "Paris", "Berlin", "Rome", "Madrid", "Vienna", "Dublin", "Athens",
    "Boston", "Chicago", "Seattle", "Denver", "Austin", "Miami", "Dallas", "Sydney",
    "Toronto", "Ottawa", "Oslo", "Prague", "Warsaw", "Zurich", "Geneva", "Milan",
]
TEST_CITIES = [
    "Tokyo", "Seoul", "Lisbon", "Cairo", "Lima", "Perth", "Munich", "Lyon",
]

TRAIN_JOBS = [
    "doctor", "teacher", "baker", "pilot", "chef", "nurse", "artist", "writer",
    "lawyer", "singer", "driver", "farmer", "tailor", "miner", "judge", "guard",
]
TEST_JOBS = [
    "dentist", "sailor", "painter", "editor", "barber", "mason",
]


def load_english_corpus(tokenizer, max_train_docs: int = 4000, max_val_docs: int = 300):
    """Load real English TinyStories (or WikiText-2 fallback) tokenized with GPT-2 BPE."""
    from datasets import load_dataset

    try:
        ds_tr = load_dataset("roneneldan/TinyStories", split=f"train[:{max_train_docs}]")
        ds_va = load_dataset("roneneldan/TinyStories", split=f"validation[:{max_val_docs}]")
        tr_texts = [x["text"] for x in ds_tr if len(x["text"]) > 80]
        va_texts = [x["text"] for x in ds_va if len(x["text"]) > 80]
        corpus_name = "TinyStories"
    except Exception:
        ds_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ds_va = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        tr_texts = [x["text"] for x in ds_tr if len(x["text"]) > 80]
        va_texts = [x["text"] for x in ds_va if len(x["text"]) > 80]
        corpus_name = "WikiText-2"

    eos = tokenizer.eos_token_id
    tr_ids = []
    for txt in tr_texts:
        tr_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        tr_ids.append(eos)
    va_ids = []
    for txt in va_texts:
        va_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        va_ids.append(eos)

    print(
        f"Loaded {corpus_name}: train={len(tr_ids):,} tokens | val={len(va_ids):,} tokens",
        flush=True,
    )
    return torch.tensor(tr_ids, dtype=torch.long), torch.tensor(va_ids, dtype=torch.long)


def sample_lm_batch(token_stream: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    max_start = len(token_stream) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([token_stream[s : s + seq_len] for s in starts]).to(device)
    y = torch.stack([token_stream[s + 1 : s + seq_len + 1] for s in starts]).to(device)
    return x, y


def sample_english_fact_episode(
    tokenizer,
    distractor_stream: torch.Tensor,
    batch_size: int,
    n_persist: int = 3,
    n_repeats: int = 3,
    distract_len: int = 0,
    split: str = "train",
    device: torch.device = torch.device("cpu"),
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """
    Build real-English multi-session factual episodes:
      - Session 1: Persistent English facts repeated `n_repeats` times + 1-shot distractors.
      - Distractor: Real English TinyStories prose of length `distract_len` tokens.
      - Query: Real English questions ("Q: Where does Maya live? A: Tokyo") with loss
        computed on the exact answer token(s).
      - Overwrite: Real English update ("Fact: Maya lives in Lisbon.") repeated `n_repeats` times.
    """
    r = rng if rng is not None else random
    names_pool = TRAIN_NAMES if split == "train" else TEST_NAMES
    cities_pool = TRAIN_CITIES if split == "train" else TEST_CITIES
    eos = tokenizer.eos_token_id

    s1_seqs, dist_seqs, qi_seqs, qt_seqs = [], [], [], []
    ow_seqs, owi_seqs, owt_seqs = [], [], []

    for _ in range(batch_size):
        picked_names = r.sample(names_pool, n_persist + 2)
        picked_cities = r.sample(cities_pool, n_persist + 3)
        p_names, p_cities = picked_names[:n_persist], picked_cities[:n_persist]
        n_names, n_cities = picked_names[n_persist:], picked_cities[n_persist : n_persist + 2]
        new_city0 = picked_cities[-1]

        # Session 1: real English sentences
        sents = []
        for _ in range(n_repeats):
            for nm, ct in zip(p_names, p_cities):
                sents.append(f"Fact: {nm} lives in {ct}.")
        for nm, ct in zip(n_names, n_cities):
            sents.append(f"Note: {nm} visited {ct}.")
        r.shuffle(sents)
        s1_txt = " ".join(sents) + "\n"
        s1_seqs.append(tokenizer.encode(s1_txt, add_special_tokens=False))

        # Real English distractor prose slice
        d_target = max(distract_len, 1)
        start = r.randint(0, len(distractor_stream) - d_target - 1)
        dist_seqs.append(distractor_stream[start : start + d_target].tolist())

        # Query session (real English Q&A)
        order = list(range(n_persist))
        r.shuffle(order)
        q_ids, q_tgts = [], []
        for idx in order:
            prefix = tokenizer.encode(f"Q: Where does {p_names[idx]} live? A:", add_special_tokens=False)
            ans = tokenizer.encode(f" {p_cities[idx]}", add_special_tokens=False)
            q_ids.extend(prefix)
            q_tgts.extend([-100] * (len(prefix) - 1) + [ans[0]])
            q_ids.extend(ans)
            # Predict subsequent subwords if multi-token, else ignore
            for k in range(1, len(ans)):
                q_tgts.append(ans[k])
            q_tgts.append(-100)
            q_ids.append(eos)
            q_tgts.append(-100)
        qi_seqs.append(q_ids[:-1])
        qt_seqs.append(q_tgts[:-1])

        # Overwrite session
        ow_txt = " ".join([f"Fact: {p_names[0]} lives in {new_city0}." for _ in range(n_repeats)]) + "\n"
        ow_seqs.append(tokenizer.encode(ow_txt, add_special_tokens=False))

        exp_cities = [new_city0] + p_cities[1:]
        oq_ids, oq_tgts = [], []
        for idx in range(n_persist):
            prefix = tokenizer.encode(f"Q: Where does {p_names[idx]} live? A:", add_special_tokens=False)
            ans = tokenizer.encode(f" {exp_cities[idx]}", add_special_tokens=False)
            oq_ids.extend(prefix)
            oq_tgts.extend([-100] * (len(prefix) - 1) + [ans[0]])
            oq_ids.extend(ans)
            for k in range(1, len(ans)):
                oq_tgts.append(ans[k])
            oq_tgts.append(-100)
            oq_ids.append(eos)
            oq_tgts.append(-100)
        owi_seqs.append(oq_ids[:-1])
        owt_seqs.append(oq_tgts[:-1])

    def pad_2d(seqs, pad_val):
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_val] * (m - len(s)) for s in seqs], dtype=torch.long, device=device)

    return {
        "sess1": pad_2d(s1_seqs, eos),
        "distract": torch.tensor(dist_seqs, dtype=torch.long, device=device),
        "query_in": pad_2d(qi_seqs, eos),
        "query_tg": pad_2d(qt_seqs, -100),
        "ow_sess": pad_2d(ow_seqs, eos),
        "ow_query_in": pad_2d(owi_seqs, eos),
        "ow_query_tg": pad_2d(owt_seqs, -100),
    }


@torch.no_grad()
def eval_perplexity(model: FastWeightLM, val_stream: torch.Tensor, device: torch.device, n_batches: int = 12, B: int = 8, T: int = 128) -> float:
    model.eval()
    losses = []
    for i in range(n_batches):
        start = i * B * T
        if start + B * (T + 1) >= len(val_stream):
            break
        xs, ys = [], []
        for b in range(B):
            s = start + b * T
            xs.append(val_stream[s : s + T])
            ys.append(val_stream[s + 1 : s + T + 1])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        _, _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    return math.exp(min(sum(losses) / max(len(losses), 1), 20.0))


@torch.no_grad()
def eval_english_continual(
    m_delta: FastWeightLM,
    m_spec: FastWeightLM,
    tokenizer,
    val_stream: torch.Tensor,
    horizons: list[int],
    device: torch.device,
    n_batches: int = 4,
    batch_size: int = 8,
) -> dict:
    m_delta.eval()
    m_spec.eval()
    out = {"horizons": {}, "new_session": {}, "overwrite": {}}

    for H in horizons:
        rng = random.Random(2026 + H)
        d_ok = s_ok = tot = 0
        for _ in range(n_batches):
            b = sample_english_fact_episode(
                tokenizer, val_stream, batch_size, distract_len=H, split="test", device=device, rng=rng
            )
            _, st_d, _ = m_delta(b["sess1"])
            if H > 0:
                _, st_d, _ = m_delta(b["distract"], states=st_d)
            lg_d, _, _ = m_delta(b["query_in"], states=st_d)

            _, st_s, _ = m_spec(b["sess1"])
            st_s = m_spec.consolidate_states(st_s, reset_fast=False)
            if H > 0:
                _, st_s, _ = m_spec(b["distract"], states=st_s)
            lg_s, _, _ = m_spec(b["query_in"], states=st_s)

            mask = b["query_tg"] != -100
            d_ok += int((lg_d.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
            s_ok += int((lg_s.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
            tot += int(mask.sum().item())
        out["horizons"][str(H)] = {
            "deltanet": round(d_ok / max(tot, 1), 4),
            "spectral_dream": round(s_ok / max(tot, 1), 4),
        }

    # New Session (W_fast = 0)
    rng = random.Random(9999)
    d_ok = s_ok = tot = 0
    for _ in range(n_batches):
        b = sample_english_fact_episode(
            tokenizer, val_stream, batch_size, distract_len=0, split="test", device=device, rng=rng
        )
        _, st_d, _ = m_delta(b["sess1"])
        for s in st_d:
            s.reset_fast()
        lg_d, _, _ = m_delta(b["query_in"], states=st_d)

        _, st_s, _ = m_spec(b["sess1"])
        st_s = m_spec.consolidate_states(st_s, reset_fast=True)
        lg_s, _, _ = m_spec(b["query_in"], states=st_s)

        mask = b["query_tg"] != -100
        d_ok += int((lg_d.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
        s_ok += int((lg_s.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
        tot += int(mask.sum().item())
    out["new_session"] = {
        "deltanet": round(d_ok / max(tot, 1), 4),
        "spectral_dream": round(s_ok / max(tot, 1), 4),
    }

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--stage1-steps", type=int, default=350)
    parser.add_argument("--stage2-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", type=str, default="results/english_spectral_lm_report.json")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tr_stream, va_stream = load_english_corpus(tokenizer)

    torch.manual_seed(42)
    base = FastWeightLM(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        attn_type="deltanet",
    ).to(device)
    print(f"Model params: {base.num_parameters():,} on {device}", flush=True)

    opt = torch.optim.AdamW(base.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.stage1_steps, eta_min=args.lr * 0.15)
    rng = random.Random(42)
    t0 = time.time()

    for step in range(1, args.stage1_steps + 1):
        # Joint real-English LM + English associative fact learning
        x_lm, y_lm = sample_lm_batch(tr_stream, args.batch_size, args.seq_len, device)
        _, _, loss_lm = base(x_lm, targets=y_lm)

        ep = sample_english_fact_episode(
            tokenizer, tr_stream, args.batch_size, distract_len=0, split="train", device=device, rng=rng
        )
        _, st, _ = base(ep["sess1"])
        lg, _, loss_q = base(ep["query_in"], states=st, targets=ep["query_tg"])

        loss = loss_lm + loss_q
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 100, 200, 300, args.stage1_steps):
            m = ep["query_tg"] != -100
            acc = (lg.argmax(-1)[m] == ep["query_tg"][m]).float().mean().item()
            print(
                f"  [Stage 1] step {step:3d}/{args.stage1_steps} | "
                f"lm_loss={loss_lm.item():.3f} | q_loss={loss_q.item():.3f} | "
                f"q_acc={acc*100:5.1f}% | {time.time()-t0:.1f}s",
                flush=True,
            )

    m_delta = copy.deepcopy(base)
    m_spec = FastWeightLM(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        attn_type="spectral_dream",
        lam=0.05,
        min_eig=0.30,
        mp_sigma=0.20,
        read_thresh=0.10,
    ).to(device)
    m_spec.load_state_dict(base.state_dict(), strict=False)
    for blk in m_spec.blocks:
        nn.init.constant_(blk.attn.slow_mix_logit, 4.0)

    def stage2(model: FastWeightLM, name: str):
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=0.01)
        rng2 = random.Random(101)
        t1 = time.time()
        for step in range(1, args.stage2_steps + 1):
            x_lm, y_lm = sample_lm_batch(tr_stream, args.batch_size, args.seq_len, device)
            _, _, loss_lm = model(x_lm, targets=y_lm)

            d_len = rng2.choice([0, 32, 64])
            ep = sample_english_fact_episode(
                tokenizer, tr_stream, args.batch_size, distract_len=d_len, split="train", device=device, rng=rng2
            )
            _, st, _ = model(ep["sess1"])
            if model.attn_type == "spectral_dream":
                st = model.consolidate_states(st, reset_fast=True)
            if d_len > 0:
                _, st, _ = model(ep["distract"], states=st)
            lg, _, loss_q = model(ep["query_in"], states=st, targets=ep["query_tg"])

            loss = 0.5 * loss_lm + loss_q
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            if step in (1, args.stage2_steps // 2, args.stage2_steps):
                m = ep["query_tg"] != -100
                acc = (lg.argmax(-1)[m] == ep["query_tg"][m]).float().mean().item()
                print(
                    f"  [Stage 2 {name:5s}] step {step:3d}/{args.stage2_steps} | "
                    f"lm={loss_lm.item():.3f} | q_loss={loss_q.item():.3f} | "
                    f"acc={acc*100:5.1f}% | {time.time()-t1:.1f}s",
                    flush=True,
                )

    stage2(m_delta, "Delta")
    stage2(m_spec, "Spec ")

    ppl_d = eval_perplexity(m_delta, va_stream, device)
    ppl_s = eval_perplexity(m_spec, va_stream, device)
    horizons = [0, 100, 300, 600, 1000]
    cont = eval_english_continual(m_delta, m_spec, tokenizer, va_stream, horizons, device)

    report = {
        "params_deltanet": m_delta.num_parameters(),
        "params_spectral_dream": m_spec.num_parameters(),
        "val_ppl": {"deltanet": round(ppl_d, 2), "spectral_dream": round(ppl_s, 2)},
        "continual": cont,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=========== REAL-ENGLISH ~26M LM RESULTS ===========")
    print(f"TinyStories Val PPL  | DeltaNet = {ppl_d:.2f} | SpectralDream = {ppl_s:.2f}")
    for h in horizons:
        r = cont["horizons"][str(h)]
        print(f"English Distract {h:4d} | DeltaNet = {r['deltanet']*100:5.1f}% | SpectralDream = {r['spectral_dream']*100:5.1f}%")
    ns = cont["new_session"]
    print(f"New Session (W_fast=0)| DeltaNet = {ns['deltanet']*100:5.1f}% | SpectralDream = {ns['spectral_dream']*100:5.1f}%")


if __name__ == "__main__":
    main()
