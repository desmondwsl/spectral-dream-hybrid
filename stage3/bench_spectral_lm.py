"""
Head-to-head From-Scratch Continual Language Modeling Benchmark (2-Stage Protocol):
    Baseline `DeltaNet-LM`  vs.  Ours `SpectralDream-LM`

Fairness guarantees:
  - Identical architecture (`conv_size=2`, `d_model=128`, `n_layers=2`, `n_heads=4`)
    and matched parameter count (+n_layers*n_heads scalars).
  - Stage 1 (Shared Base Pretraining): Single base model trained on associative recall,
    then cloned identically into both `DeltaNet-LM` and `SpectralDream-LM`.
  - Stage 2 (Equal Continual Fine-Tuning): Both models receive the exact same number
    of continual fine-tuning steps on `Session 1 -> Distractor -> Query`; `SpectralDream`
    runs bufferless Marchenko-Pastur consolidation (`reset_fast=True`) at the session boundary.
  - Zero-shot evaluation on 0, 50, 150, 300, 600, and 1,000 distractor tokens,
    plus New Session (`W_fast = 0`) and Fact Overwrite (after 300 distractors).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectral_dream_moe.spectral_attention import FastWeightLM

# Compact token vocabulary (zero hardcoded English word lists):
#   1: BOS, 2: SEP, 3: QUERY, 4..19: 16 entities, 20..35: 16 values, 36..39: fillers
VOCAB_SIZE = 40
BOS_ID = 1
SEP_ID = 2
QUERY_ID = 3
ENT_START, ENT_END = 4, 20
VAL_START, VAL_END = 20, 36
FILL_START, FILL_END = 36, 40


def sample_episode_batch(
    batch_size: int,
    n_persist: int = 4,
    n_repeats: int = 3,
    n_noise: int = 2,
    distract_len: int = 0,
    device: torch.device = torch.device("cpu"),
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    r = rng if rng is not None else random
    sess1_list, dist_list = [], []
    qin_list, qtg_list = [], []
    ow_sess_list, ow_qin_list, ow_qtg_list = [], [], []

    for _ in range(batch_size):
        ents = r.sample(range(ENT_START, ENT_END), n_persist + n_noise)
        vals = r.sample(range(VAL_START, VAL_END), n_persist + n_noise + 1)
        p_ents, p_vals = ents[:n_persist], vals[:n_persist]
        n_ents, n_vals = ents[n_persist:], vals[n_persist : n_persist + n_noise]
        v0_new = vals[-1]

        chunks = [[e, v] for _ in range(n_repeats) for e, v in zip(p_ents, p_vals)]
        chunks += [[e, v] for e, v in zip(n_ents, n_vals)]
        r.shuffle(chunks)
        sess1_list.append([BOS_ID] + [tok for ch in chunks for tok in ch] + [SEP_ID])

        d_target = max(distract_len, 1)
        dist = [
            r.randint(FILL_START, FILL_END - 1)
            if r.random() < 0.6
            else r.randint(ENT_START, VAL_END - 1)
            for _ in range(d_target)
        ]
        for i in range(len(dist)):
            if dist[i] in p_ents:
                dist[i] = r.randint(FILL_START, FILL_END - 1)
        dist_list.append(dist)

        order = list(range(n_persist))
        r.shuffle(order)
        q = [BOS_ID]
        for idx in order:
            q.extend([QUERY_ID, p_ents[idx], p_vals[idx]])
        qi = q[:-1]
        qt = [
            q[pos + 1] if (pos > 0 and qi[pos - 1] == QUERY_ID) else -100
            for pos in range(len(qi))
        ]
        qin_list.append(qi)
        qtg_list.append(qt)

        ow_s = [BOS_ID] + [t for _ in range(n_repeats) for t in [p_ents[0], v0_new]] + [SEP_ID]
        ow_sess_list.append(ow_s)
        oq = [BOS_ID]
        expected_vals = [v0_new] + p_vals[1:]
        for idx in range(n_persist):
            oq.extend([QUERY_ID, p_ents[idx], expected_vals[idx]])
        oqi = oq[:-1]
        oqt = [
            oq[pos + 1] if (pos > 0 and oqi[pos - 1] == QUERY_ID) else -100
            for pos in range(len(oqi))
        ]
        ow_qin_list.append(oqi)
        ow_qtg_list.append(oqt)

    return {
        "sess1": torch.tensor(sess1_list, dtype=torch.long, device=device),
        "distract": torch.tensor(dist_list, dtype=torch.long, device=device),
        "query_in": torch.tensor(qin_list, dtype=torch.long, device=device),
        "query_tg": torch.tensor(qtg_list, dtype=torch.long, device=device),
        "ow_sess": torch.tensor(ow_sess_list, dtype=torch.long, device=device),
        "ow_query_in": torch.tensor(ow_qin_list, dtype=torch.long, device=device),
        "ow_query_tg": torch.tensor(ow_qtg_list, dtype=torch.long, device=device),
    }


def evaluate_pair(
    m_delta: FastWeightLM,
    m_spec: FastWeightLM,
    horizons: list[int],
    n_batches: int = 5,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> dict:
    m_delta.eval()
    m_spec.eval()
    report = {"horizons": {}, "new_session": {}, "overwrite": {}}

    with torch.no_grad():
        for H_len in horizons:
            rng = random.Random(2026 + H_len)
            d_ok = s_ok = tot = 0
            for _ in range(n_batches):
                b = sample_episode_batch(batch_size, distract_len=H_len, device=device, rng=rng)
                _, st_d, _ = m_delta(b["sess1"])
                if H_len > 0:
                    _, st_d, _ = m_delta(b["distract"], states=st_d)
                lg_d, _, _ = m_delta(b["query_in"], states=st_d)

                _, st_s, _ = m_spec(b["sess1"])
                st_s = m_spec.consolidate_states(st_s, reset_fast=False)
                if H_len > 0:
                    _, st_s, _ = m_spec(b["distract"], states=st_s)
                lg_s, _, _ = m_spec(b["query_in"], states=st_s)

                mask = b["query_tg"] != -100
                d_ok += int((lg_d.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
                s_ok += int((lg_s.argmax(-1)[mask] == b["query_tg"][mask]).sum().item())
                tot += int(mask.sum().item())
            report["horizons"][str(H_len)] = {
                "deltanet": round(d_ok / tot, 4),
                "spectral_dream": round(s_ok / tot, 4),
            }

        # New Session (W_fast = 0)
        rng = random.Random(9999)
        d_ok = s_ok = tot = 0
        for _ in range(n_batches):
            b = sample_episode_batch(batch_size, distract_len=0, device=device, rng=rng)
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
        report["new_session"] = {
            "deltanet": round(d_ok / tot, 4),
            "spectral_dream": round(s_ok / tot, 4),
        }

        # Overwrite after 300 distractor tokens
        rng = random.Random(7777)
        du_ok = ds_ok = su_ok = ss_ok = u_tot = s_tot = 0
        for _ in range(n_batches):
            b = sample_episode_batch(batch_size, distract_len=300, device=device, rng=rng)
            _, st_d, _ = m_delta(b["sess1"])
            _, st_d, _ = m_delta(b["ow_sess"], states=st_d)
            _, st_d, _ = m_delta(b["distract"], states=st_d)
            pd = m_delta(b["ow_query_in"], states=st_d)[0].argmax(-1)

            _, st_s, _ = m_spec(b["sess1"])
            st_s = m_spec.consolidate_states(st_s, reset_fast=True)
            _, st_s, _ = m_spec(b["ow_sess"], states=st_s)
            st_s = m_spec.consolidate_states(st_s, reset_fast=True)
            _, st_s, _ = m_spec(b["distract"], states=st_s)
            ps = m_spec(b["ow_query_in"], states=st_s)[0].argmax(-1)

            mask = b["ow_query_tg"] != -100
            for i in range(batch_size):
                idxs = torch.where(mask[i])[0]
                du_ok += int(pd[i, idxs[0]] == b["ow_query_tg"][i, idxs[0]])
                su_ok += int(ps[i, idxs[0]] == b["ow_query_tg"][i, idxs[0]])
                u_tot += 1
                for j in idxs[1:]:
                    ds_ok += int(pd[i, j] == b["ow_query_tg"][i, j])
                    ss_ok += int(ps[i, j] == b["ow_query_tg"][i, j])
                    s_tot += 1
        report["overwrite"] = {
            "deltanet": {"updated": round(du_ok / u_tot, 4), "sibling": round(ds_ok / s_tot, 4)},
            "spectral_dream": {
                "updated": round(su_ok / u_tot, 4),
                "sibling": round(ss_ok / s_tot, 4),
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-steps", type=int, default=220)
    parser.add_argument("--stage2-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--out", type=str, default="results/spectral_lm_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 2-Stage Continual LM Benchmark (conv_size=2) on device={device} ===", flush=True)

    # Stage 1: Shared Base Pretraining
    torch.manual_seed(0)
    rng = random.Random(0)
    base = FastWeightLM(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        attn_type="deltanet",
    ).to(device)
    opt = torch.optim.AdamW(base.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.stage1_steps, eta_min=args.lr * 0.2
    )
    t0 = time.time()
    for step in range(1, args.stage1_steps + 1):
        b = sample_episode_batch(args.batch_size, distract_len=0, device=device, rng=rng)
        _, st, _ = base(b["sess1"])
        lg, _, loss = base(b["query_in"], states=st, targets=b["query_tg"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, args.stage1_steps // 2, args.stage1_steps):
            m = b["query_tg"] != -100
            acc = (lg.argmax(-1)[m] == b["query_tg"][m]).float().mean().item()
            print(
                f"  [Stage 1 Base ] step {step:3d}/{args.stage1_steps} | "
                f"loss={loss.item():.4f} | acc={acc*100:5.1f}% | {time.time()-t0:.1f}s",
                flush=True,
            )

    # Clone exact Stage-1 weights into DeltaNet-LM and SpectralDream-LM
    m_delta = copy.deepcopy(base)
    m_spec = FastWeightLM(
        vocab_size=VOCAB_SIZE,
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

    # Stage 2: Equal Continual Fine-Tuning (exact same steps, batches, lr)
    def stage2_finetune(model: FastWeightLM, label: str):
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.35, weight_decay=0.01)
        rng2 = random.Random(101)
        t1 = time.time()
        for step in range(1, args.stage2_steps + 1):
            d_len = rng2.choice([0, 16, 48])
            b = sample_episode_batch(args.batch_size, distract_len=d_len, device=device, rng=rng2)
            _, st, _ = model(b["sess1"])
            if model.attn_type == "spectral_dream":
                st = model.consolidate_states(st, reset_fast=True)
            if d_len > 0:
                _, st, _ = model(b["distract"], states=st)
            lg, _, loss = model(b["query_in"], states=st, targets=b["query_tg"])
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            if step in (1, args.stage2_steps // 2, args.stage2_steps):
                m = b["query_tg"] != -100
                acc = (lg.argmax(-1)[m] == b["query_tg"][m]).float().mean().item()
                print(
                    f"  [Stage 2 {label:5s}] step {step:3d}/{args.stage2_steps} | "
                    f"loss={loss.item():.4f} | acc={acc*100:5.1f}% | d={d_len:2d} | {time.time()-t1:.1f}s",
                    flush=True,
                )

    stage2_finetune(m_delta, "Delta")
    stage2_finetune(m_spec, "Spec ")

    horizons = [0, 50, 150, 300, 600, 1000]
    eval_res = evaluate_pair(m_delta, m_spec, horizons=horizons, n_batches=5, batch_size=32, device=device)

    report = {
        "device": str(device),
        "params_deltanet": m_delta.num_parameters(),
        "params_spectral_dream": m_spec.num_parameters(),
        "stage1_steps": args.stage1_steps,
        "stage2_steps": args.stage2_steps,
        "eval": eval_res,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ HEAD-TO-HEAD RESULTS (conv_size=2 + Stage-2) ================")
    print(f"Params: DeltaNet={m_delta.num_parameters():,} vs SpectralDream={m_spec.num_parameters():,}")
    for h in horizons:
        r = eval_res["horizons"][str(h)]
        print(f"  Distractor {h:4d} toks | DeltaNet = {r['deltanet']*100:5.1f}% | SpectralDream = {r['spectral_dream']*100:5.1f}%")
    ns = eval_res["new_session"]
    print(f"  New Session (W_fast=0) | DeltaNet = {ns['deltanet']*100:5.1f}% | SpectralDream = {ns['spectral_dream']*100:5.1f}%")
    ow = eval_res["overwrite"]
    print(
        f"  Overwrite (after 300 distractors):\n"
        f"    DeltaNet      = {ow['deltanet']['updated']*100:5.1f}% updated | {ow['deltanet']['sibling']*100:5.1f}% sibling\n"
        f"    SpectralDream = {ow['spectral_dream']['updated']*100:5.1f}% updated | {ow['spectral_dream']['sibling']*100:5.1f}% sibling"
    )


if __name__ == "__main__":
    main()
