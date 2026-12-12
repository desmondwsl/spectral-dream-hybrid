"""
Stage 3 (M4) Trainer B: Memory-Aware Compositional Mid-Training (Upper-Layer LoRA)
with Airtight Train / Held-Out-Test Split.

Evaluates TRUE compositional generalization:
  - Train split (100 MQuAKE cases): upper-block LoRA (L21..L27) learns to read and
    compose injected Spectral Dream MoE states across unseen paraphrases.
  - Held-Out Test split (50 BRAND-NEW MQuAKE cases, NEVER seen during SFT):
    consolidated via zero-backprop CAS and evaluated BEFORE vs AFTER SFT on
    Seen (`qs[0]`), UNSEEN Paraphrase (`qs[1]`), and Locality!

Usage:
  PYTHONPATH=. python3 stage3/train_memory_aware_sft.py \
      --model Qwen/Qwen2.5-7B-Instruct \
      --steps 200 \
      --lora-r 16 \
      --out results/stage3_sft_7b_report.json
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_dream_moe.bge_multilayer_llm import BGEMultiLayerDreamLLM


class UpperBlockLoRALinear(nn.Module):
    """Minimal dependency-free LoRA wrapper for upper Transformer linear projections."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, in_f, device=dev, dtype=torch.float32) * (1.0 / (r**0.5)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base_out + delta.to(base_out.dtype)


def attach_upper_lora(llm: BGEMultiLayerDreamLLM, r: int = 16, alpha: float = 32.0) -> list[nn.Parameter]:
    trainable = []
    for l_id in llm.boundary_layers:
        block = llm.lm.model.layers[l_id]
        for proj_name in ("q_proj", "v_proj", "o_proj"):
            if hasattr(block.self_attn, proj_name):
                wrapped = UpperBlockLoRALinear(getattr(block.self_attn, proj_name), r=r, alpha=alpha)
                setattr(block.self_attn, proj_name, wrapped)
                trainable.extend([wrapped.lora_A, wrapped.lora_B])
        for proj_name in ("down_proj",):
            if hasattr(block.mlp, proj_name):
                wrapped = UpperBlockLoRALinear(getattr(block.mlp, proj_name), r=r, alpha=alpha)
                setattr(block.mlp, proj_name, wrapped)
                trainable.extend([wrapped.lora_A, wrapped.lora_B])
    return trainable


def hit(pred: str, golds: list[str]) -> bool:
    p = pred.lower()
    return any(g.lower() in p for g in golds if g)


@torch.no_grad()
def evaluate_split(llm: BGEMultiLayerDreamLLM, split_cases: list[dict], calib_qs: list[str]) -> dict:
    seen_ok = unseen_ok = 0
    for c in split_cases:
        s_ans, _ = llm.ask(c["q_teach"], use_memory=True)
        u_ans, _ = llm.ask(c["q_para"], use_memory=True)
        seen_ok += int(hit(s_ans, c["golds"]))
        unseen_ok += int(hit(u_ans, c["golds"]))

    loc_untrig = 0
    for q in calib_qs[:20]:
        _, lv = llm.ask(q, use_memory=True, max_new_tokens=1)
        if lv <= llm.boundary_thresh:
            loc_untrig += 1

    return {
        "seen_acc": round(seen_ok / len(split_cases), 4),
        "unseen_para_acc": round(unseen_ok / len(split_cases), 4),
        "locality_untriggered": f"{loc_untrig}/20 ({loc_untrig/20:.1%})",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-cases", type=int, default=100)
    parser.add_argument("--test-cases", type=int, default=50)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="results/stage3_sft_7b_report.json")
    args = parser.parse_args()

    Path("data").mkdir(exist_ok=True)
    mq_path = Path("data/MQuAKE-CF-3k-v2.json")
    if not mq_path.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json",
            mq_path,
        )

    raw = json.loads(mq_path.read_text())
    all_cases, calib_qs = [], []
    total_needed = args.train_cases + args.test_cases
    for item in raw:
        rws = item.get("requested_rewrite", [])
        qs = item.get("questions", [])
        if len(rws) == 1 and len(qs) >= 2 and len(all_cases) < total_needed:
            rw = rws[0]
            p1 = rw["prompt"].format(rw["subject"])
            ans1 = rw["target_new"]["str"]
            golds = [g for g in ([item.get("new_answer", "")] + item.get("new_answer_alias", [])) if g]
            if golds:
                all_cases.append(
                    {"fact": f"{p1} {ans1}.", "q_teach": qs[0], "q_para": qs[1], "gold": golds[0], "golds": golds}
                )
        elif qs and len(calib_qs) < 120:
            calib_qs.append(qs[0])

    train_cases = all_cases[: args.train_cases]
    test_cases = all_cases[args.train_cases : total_needed]
    print(f"Split: {len(train_cases)} train cases | {len(test_cases)} HELD-OUT test cases | {len(calib_qs)} calib Qs")

    llm = BGEMultiLayerDreamLLM(model_name=args.model)
    llm.calibrate(calib_qs)

    # Consolidate both train & held-out test facts via zero-backprop CAS
    for i in range(0, len(all_cases), 16):
        llm.teach_batch([(c["fact"], c["q_teach"]) for c in all_cases[i : i + 16]])
    print(f"Consolidated {len(all_cases)} MQuAKE facts into Spectral Dream MoE (experts={llm.boundary_memory.num_experts}).")

    # 1. BEFORE SFT Baseline on Train & Held-Out Test Splits
    print("\nEvaluating BEFORE Memory-Aware SFT...")
    before_train = evaluate_split(llm, train_cases[:50], calib_qs)
    before_test = evaluate_split(llm, test_cases, calib_qs)
    print(f"  BEFORE SFT | Train(50): {before_train} | HELD-OUT Test(50): {before_test}")

    # 2. Attach Upper-Block LoRA (L21..L27) and run 200-step Memory-Aware SFT ONLY on `train_cases`!
    trainable = attach_upper_lora(llm, r=args.lora_r)
    n_params = sum(p.numel() for p in trainable)
    print(f"\nAttached Upper-Block LoRA on L{llm.boundary_layers[0]}..L{llm.boundary_layers[-1]} ({n_params/1e6:.2f}M trainable params).")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    t_sft = time.perf_counter()

    for step in range(1, args.steps + 1):
        c = train_cases[(step - 1) % len(train_cases)]
        # Alternate unseen paraphrase `q_para` and `q_teach` so LoRA generalizes across phrasings
        q_use = c["q_para"] if (step % 2 == 1) else c["q_teach"]
        prompt_txt = llm._format_chat(q_use)
        full_txt = prompt_txt + c["gold"] + llm.tok.eos_token

        p_ids = llm.tok(prompt_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(llm.device)
        f_ids = llm.tok(full_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(llm.device)
        p_len = p_ids.size(1)
        if f_ids.size(1) <= p_len:
            continue

        with torch.no_grad():
            kq = llm.encode_bge([q_use])
            tgt_packed, claimed, _ = llm.boundary_memory.readout(kq, thresh=llm.boundary_thresh)

        llm._active_targets = tgt_packed.view(1, len(llm.boundary_layers), llm.d_model) if claimed[0] else None
        llm._active_alpha = 1.0 if claimed[0] else 0.0
        llm.memory_active = bool(claimed[0].item())

        opt.zero_grad()
        logits = llm.lm(input_ids=f_ids).logits
        shift_logits = logits[:, p_len - 1 : -1, :].float()
        shift_labels = f_ids[:, p_len:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        llm.memory_active = False
        llm._active_targets = None

        if step in (1, 50, 100, 150, args.steps):
            print(f"  Memory-Aware SFT Step {step:3d}/{args.steps} | loss={loss.item():.4f} | mem_fired={bool(claimed[0].item())}")

    sft_time_s = time.perf_counter() - t_sft

    # 3. AFTER SFT Evaluation on Train & Held-Out Test Splits
    print("\nEvaluating AFTER Memory-Aware SFT...")
    after_train = evaluate_split(llm, train_cases[:50], calib_qs)
    after_test = evaluate_split(llm, test_cases, calib_qs)
    print(f"  AFTER  SFT | Train(50): {after_train} | HELD-OUT Test(50): {after_test}")

    report = {
        "stage": "Stage3_MemoryAware_SFT_UpperLoRA",
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "steps": args.steps,
        "lora_r": args.lora_r,
        "trainable_params_m": round(n_params / 1e6, 2),
        "sft_time_s": round(sft_time_s, 1),
        "before_sft_train_50": before_train,
        "after_sft_train_50": after_train,
        "before_sft_HELD_OUT_test_50": before_test,
        "after_sft_HELD_OUT_test_50": after_test,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== STAGE 3 MEMORY-AWARE SFT BEFORE/AFTER REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
