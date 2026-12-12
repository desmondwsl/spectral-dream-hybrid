"""
32B Scale Check: v4 BGEMultiLayerDreamLLM on Qwen/Qwen2.5-32B-Instruct (64L, d=5120, BF16)
Evaluating 100 real MQuAKE-CF-3k multi-hop counterfactuals (Base vs In-Context Teacher vs
Seen Single-Pass vs UNSEEN Paraphrase Single-Pass + Locality).

Usage:
  PYTHONPATH=. python3 benchmarks/bench_m2_32b_bge.py \
      --model Qwen/Qwen2.5-32B-Instruct \
      --num-cases 100 \
      --out results/m2_32b_mquake_report.json
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import torch
from spectral_dream_moe.bge_multilayer_llm import BGEMultiLayerDreamLLM


def hit(pred: str, golds: list[str]) -> bool:
    p = pred.lower()
    return any(g.lower() in p for g in golds if g)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--bge-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--num-cases", type=int, default=100)
    parser.add_argument("--boundary-ratio", type=float, default=0.8125)  # L52..L63 (12 blocks on 64L 32B)
    parser.add_argument("--thresh", type=float, default=0.35)
    parser.add_argument("--out", default="results/m2_32b_mquake_report.json")
    args = parser.parse_args()

    Path("data").mkdir(exist_ok=True)
    mq_path = Path("data/MQuAKE-CF-3k-v2.json")
    if not mq_path.exists():
        print("Downloading MQuAKE-CF-3k-v2.json ...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json",
            mq_path,
        )

    mq_raw = json.loads(mq_path.read_text())
    mq_cases, calib_qs = [], []
    for item in mq_raw:
        rws = item.get("requested_rewrite", [])
        qs = item.get("questions", [])
        if not qs:
            continue
        if len(rws) == 1 and len(mq_cases) < args.num_cases and len(qs) >= 2:
            rw = rws[0]
            p1 = rw["prompt"].format(rw["subject"])
            ans1 = rw["target_new"]["str"]
            golds = [g for g in ([item.get("new_answer", "")] + item.get("new_answer_alias", [])) if g]
            if golds:
                mq_cases.append(
                    {
                        "fact": f"{p1} {ans1}.",
                        "qm_train": qs[0],
                        "qm_unseen": qs[1],
                        "golds": golds,
                    }
                )
        elif len(calib_qs) < 120:
            calib_qs.append(qs[0])

    print(f"Loaded {len(mq_cases)} MQuAKE cases + {len(calib_qs)} calibration questions.")

    llm = BGEMultiLayerDreamLLM(
        model_name=args.model,
        bge_name=args.bge_model,
        boundary_start_ratio=args.boundary_ratio,
        lift_dim=1024,
        top_k=128,
        cap=96,
        coarse_top_m=16,
        num_subcentroids=24,
        cluster_thresh=0.30,
        boundary_thresh=args.thresh,
    )
    llm.calibrate(calib_qs)

    t0 = time.perf_counter()
    for i in range(0, len(mq_cases), 10):
        batch = [(c["fact"], c["qm_train"]) for c in mq_cases[i : i + 10]]
        llm.teach_batch(batch)
    edit_s = time.perf_counter() - t0
    print(
        f"Consolidated {len(mq_cases)} MQuAKE cases in {edit_s:.1f}s "
        f"(experts={llm.boundary_memory.num_experts}, MoE={llm.boundary_memory.persistent_bytes()/1e9:.2f} GB)"
    )

    base_ok = teacher_ok = seen_ok = unseen_ok = unseen_claimed = 0
    for idx, c in enumerate(mq_cases):
        b_ans, _ = llm.ask(c["qm_train"], use_memory=False)
        t_ans, _ = llm.ask(f"Assume this updated fact is true: {c['fact']}\nNow answer: {c['qm_train']}", use_memory=False)
        s_ans, _ = llm.ask(c["qm_train"], use_memory=True)
        u_ans, u_lev = llm.ask(c["qm_unseen"], use_memory=True)

        base_ok += int(hit(b_ans, c["golds"]))
        teacher_ok += int(hit(t_ans, c["golds"]))
        seen_ok += int(hit(s_ans, c["golds"]))
        unseen_ok += int(hit(u_ans, c["golds"]))
        unseen_claimed += int(u_lev > llm.boundary_thresh)
        if (idx + 1) % 25 == 0:
            print(
                f"  Eval {idx+1:3d}/{len(mq_cases)} | "
                f"Base={base_ok/(idx+1):.2%} | Teacher={teacher_ok/(idx+1):.2%} | "
                f"Seen={seen_ok/(idx+1):.2%} | Unseen={unseen_ok/(idx+1):.2%}"
            )

    loc_untrig = 0
    for q in calib_qs[:20]:
        _, lv = llm.ask(q, use_memory=True, max_new_tokens=1)
        if lv <= llm.boundary_thresh:
            loc_untrig += 1

    report = {
        "benchmark": "M2_MQuAKE_100_v4_BGE_32B",
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_cases": len(mq_cases),
        "boundary_layers": f"L{llm.boundary_layers[0]}..L{llm.boundary_layers[-1]}",
        "base_multihop_acc": round(base_ok / len(mq_cases), 4),
        "in_context_teacher_upper_bound": round(teacher_ok / len(mq_cases), 4),
        "seen_single_pass_multihop_acc": round(seen_ok / len(mq_cases), 4),
        "seen_fidelity_vs_teacher": round(seen_ok / max(teacher_ok, 1), 4),
        "UNSEEN_paraphrase_multihop_acc": round(unseen_ok / len(mq_cases), 4),
        "UNSEEN_paraphrase_claim_rate": round(unseen_claimed / len(mq_cases), 4),
        "UNSEEN_fidelity_vs_teacher": round(unseen_ok / max(teacher_ok, 1), 4),
        "locality_untriggered": f"{loc_untrig}/20 ({loc_untrig/20:.1%})",
        "total_edit_time_s": round(edit_s, 1),
        "ms_per_edit": round((edit_s / len(mq_cases)) * 1000.0, 1),
        "moe_gb": round(llm.boundary_memory.persistent_bytes() / 1e9, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== 32B MQuAKE BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
