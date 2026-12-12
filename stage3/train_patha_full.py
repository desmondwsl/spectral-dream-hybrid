"""
Full-Scale Path A (Stage 3): End-to-End In-Weight Conceptual Memory Trainer.

Upgrades over the frozen-backbone PoC:
  1. Joint Backbone Co-Adaptation: attaches trainable LoRA adapters (`q_proj, k_proj, v_proj,
     o_proj, gate_proj, up_proj, down_proj`) across mid-to-late Transformer blocks alongside
     4-layer `SpectralDreamMemoryLayer` modules so the Transformer itself learns to decode
     arbitrary unseen concepts from internal spectral weights.
  2. Real Open-Domain Passages (`rajpurkar/squad` / Wikipedia): thousands of unique real
     paragraphs so the model CANNOT cheat by memorizing a synthetic entity pool.
  3. Causal Multi-Offset Binding + Differentiable Dual Woodbury Fast Weights + Locality
     Preservation Loss (`L_base_kl` / `L_loc_lev`) + Salience Sparsity Loss.
  4. Multi-GPU `torchrun` DDP Ready (scales from 1x L4/A100 to 8x H100 seamlessly).

Usage (1x GPU PoC on Qwen2.5-1.5B or 7B):
  PYTHONPATH=. python3 stage3/train_patha_full.py --model Qwen/Qwen2.5-7B-Instruct --steps 1000 --lora-rank 32

Usage (8x H100 Multi-GPU Mid-Training):
  torchrun --nproc_per_node=8 stage3/train_patha_full.py --model Qwen/Qwen2.5-7B-Instruct --steps 10000 --lora-rank 64
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _install_numpy2_compat_shims_if_needed():
    try:
        import scipy.optimize  # noqa: F401
        return
    except Exception:
        pass
    for mod_name in ("scipy", "scipy.optimize", "scipy.special", "scipy.stats", "sklearn", "sklearn.metrics"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            sys.modules[mod_name] = m
    sys.modules["sklearn.metrics"].roc_curve = None
    sys.modules["scipy.optimize"].linear_sum_assignment = None


_install_numpy2_compat_shims_if_needed()

from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_dream_moe.native_memory_layer import SpectralDreamMemoryLayer


class LoRALinear(nn.Module):
    """Lightweight zero-dependency LoRA wrapper for joint backbone co-adaptation."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._out_dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora_upper_blocks(
    lm: nn.Module, start_layer: int, rank: int = 32, alpha: float = 64.0
) -> list[nn.Parameter]:
    """Wraps attention & MLP projections in layers `[start_layer .. L-1]` with LoRA."""
    lora_params: list[nn.Parameter] = []
    target_attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    target_mlp = ("gate_proj", "up_proj", "down_proj")

    for lid in range(start_layer, len(lm.model.layers)):
        block = lm.model.layers[lid]
        for name in target_attn:
            if hasattr(block.self_attn, name):
                wrapped = LoRALinear(getattr(block.self_attn, name), rank=rank, alpha=alpha)
                setattr(block.self_attn, name, wrapped)
                lora_params.extend([wrapped.lora_A, wrapped.lora_B])
        for name in target_mlp:
            if hasattr(block.mlp, name):
                wrapped = LoRALinear(getattr(block.mlp, name), rank=rank, alpha=alpha)
                setattr(block.mlp, name, wrapped)
                lora_params.extend([wrapped.lora_A, wrapped.lora_B])
    return lora_params


class PathAModel(nn.Module):
    """
    Full Path A Architecture:
      - 4-layer `SpectralDreamMemoryLayer` with causal suffix-enriched values
      - Joint LoRA adapters in mid-to-late Transformer blocks
      - Gradient-checkpointing compatible
    """

    def __init__(
        self,
        lm: nn.Module,
        tokenizer,
        hook_layers: list[int],
        mem_dim: int = 512,
        lift_dim: int = 1024,
        top_k: int = 128,
        lora_rank: int = 32,
    ):
        super().__init__()
        self.lm = lm
        self.tok = tokenizer
        self.d_model = lm.config.hidden_size
        self.hook_layers = sorted(hook_layers)
        self.device = next(lm.parameters()).device

        self.lora_params = (
            inject_lora_upper_blocks(lm, start_layer=self.hook_layers[0], rank=lora_rank)
            if lora_rank > 0
            else []
        )

        self.mem_layers = nn.ModuleDict(
            {
                str(lid): SpectralDreamMemoryLayer(
                    d_model=self.d_model,
                    mem_dim=mem_dim,
                    lift_dim=lift_dim,
                    top_k=top_k,
                    rls_delta=0.25,
                    lev_gamma=0.05,
                    gate_thresh=0.30,
                    gate_beta=0.10,
                    seed=42 + lid,
                ).to(self.device)
                for lid in self.hook_layers
            }
        )
        # Tie initial W_Q = W_K so matching entities align from step 0
        with torch.no_grad():
            for m in self.mem_layers.values():
                m.W_Q.weight.copy_(m.W_K.weight)

        self._mode = "off"
        self._captured: dict[int, torch.Tensor] = {}
        self._active_fs: dict[int, dict[str, torch.Tensor]] = {}
        self._last_levs: dict[int, torch.Tensor] = {}
        self._register_hooks()

    def _register_hooks(self):
        for lid in self.hook_layers:

            def make_hook(layer_id: int):
                def fn(module, inputs, output):
                    if self._mode == "off":
                        return output
                    h = output[0] if isinstance(output, tuple) else output
                    if self._mode == "capture":
                        self._captured[layer_id] = h.detach()
                        return output
                    if self._mode == "train_read" and layer_id in self._active_fs:
                        dh, lev = self.mem_layers[str(layer_id)].read_fast(h, self._active_fs[layer_id])
                        self._last_levs[layer_id] = lev
                        hn = h + dh
                        return (hn,) + output[1:] if isinstance(output, tuple) else hn
                    return output

                return fn

            self.lm.model.layers[lid].register_forward_hook(make_hook(lid))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.mem_layers.parameters()) + self.lora_params

    def memorize_passage(self, ctx_ids: torch.Tensor) -> tuple[dict[int, dict[str, torch.Tensor]], torch.Tensor]:
        """Captures passage activations and builds differentiable Woodbury fast weights."""
        self._captured.clear()
        self._mode = "capture"
        try:
            with torch.no_grad():
                self.lm(input_ids=ctx_ids)
        finally:
            self._mode = "off"

        fast_states: dict[int, dict[str, torch.Tensor]] = {}
        gate_means = []
        for lid in self.hook_layers:
            h_ctx = self._captured[lid]  # (1, T, d_model)
            # Enrich early tokens with causal suffix context so subjects bind to predicates
            h_seq = h_ctx[0]
            h_end = h_seq[-1:].expand_as(h_seq)
            h_enriched = 0.5 * h_seq + 0.5 * h_end
            fs = self.mem_layers[str(lid)].compute_fast_state(h_enriched)
            fast_states[lid] = fs
            gate_means.append(fs["gates"].mean())
        return fast_states, torch.stack(gate_means).mean()

    def forward_with_memory(
        self, input_ids: torch.Tensor, fast_states: dict[int, dict[str, torch.Tensor]], labels=None
    ):
        self._active_fs = fast_states
        self._last_levs.clear()
        self._mode = "train_read"
        try:
            out = self.lm(input_ids=input_ids, labels=labels)
        finally:
            self._mode = "off"
            self._active_fs = {}
        return out, dict(self._last_levs)


def load_open_domain_episodes(max_examples: int = 5000, seed: int = 42) -> list[dict]:
    """
    Loads real open-domain SQuAD passages (unique entities, dates, facts).
    Falls back to `stage3.native_episode_dataset` when running offline.
    """
    rng = random.Random(seed)
    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="train")
        by_ctx: dict[str, list[tuple[str, str]]] = {}
        for row in ds:
            ctx = row["context"].strip()
            if len(ctx) > 450:
                # Keep crisp 1-3 sentence passages for high-signal inner writes
                ctx = ". ".join(ctx.split(". ")[:2]).strip()
                if not ctx.endswith("."):
                    ctx += "."
            ans = row["answers"]["text"][0].strip() if row["answers"]["text"] else ""
            if ans and ans.lower() in ctx.lower():
                by_ctx.setdefault(ctx, []).append((row["question"].strip(), ans))
            if len(by_ctx) >= max_examples:
                break
        episodes = [{"ctx": c, "qa": qa} for c, qa in by_ctx.items() if len(qa) >= 1]
        rng.shuffle(episodes)
        return episodes
    except Exception as e:
        print(f"[Dataset] Offline fallback ({e}); using local multi-domain episodes.")
        from stage3.native_episode_dataset import sample_train_episodes

        eps = sample_train_episodes(n=max(200, min(max_examples, 600)), distractor_ratio=0.0, seed=seed)
        return [{"ctx": ep.raw_context, "qa": ep.probes} for ep in eps if ep.probes]


LOCALITY_QA = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 2 + 2?", "4"),
    ("What planet is known as the Red Planet?", "Mars"),
    ("Who wrote Romeo and Juliet?", "William Shakespeare"),
]

HELDOUT_CUSTOM = [
    ("Natasha majors in Artificial Intelligence in CUHK.", "What does Natasha major in?", "Artificial Intelligence"),
    ("Natasha majors in Artificial Intelligence in CUHK.", "Where does Natasha study?", "CUHK"),
    ("NovaCore is headquartered in Tokyo.", "Where is NovaCore headquartered?", "Tokyo"),
    ("NovaCore is headquartered in Tokyo.", "In which country is NovaCore headquartered?", "Japan"),
    ("Marcus works as a cardiologist in Melbourne.", "What is Marcus's job?", "cardiologist"),
]


def fmt_qa(tok, q: str, a: str, device: torch.device):
    pref = tok.apply_chat_template(
        [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
    )
    p_ids = tok(pref, add_special_tokens=False)["input_ids"]
    f_ids = tok(pref + a + tok.eos_token, add_special_tokens=False)["input_ids"]
    inp = torch.tensor([f_ids], device=device)
    lab = inp.clone()
    lab[:, : len(p_ids)] = -100
    return inp, lab


def main():
    parser = argparse.ArgumentParser(description="Full-Scale Path A In-Weight Conceptual Memory Trainer")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--mem-dim", type=int, default=384)
    parser.add_argument("--lift-dim", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=96)
    parser.add_argument("--max-passages", type=int, default=5000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-path", default="results/patha_full_ckpt.pt")
    parser.add_argument("--report-path", default="results/patha_full_report.json")
    args = parser.parse_args()

    # Optional multi-GPU DDP via torchrun
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = local_rank == 0
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    elif args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    for p in lm.parameters():
        p.requires_grad_(False)
    if device.type == "cuda":
        lm.gradient_checkpointing_enable()

    n_layers = lm.config.num_hidden_layers
    hook_layers = sorted(
        {
            int(round(n_layers * 0.35)),
            int(round(n_layers * 0.50)),
            int(round(n_layers * 0.65)),
            int(round(n_layers * 0.80)),
        }
    )

    model = PathAModel(
        lm=lm,
        tokenizer=tok,
        hook_layers=hook_layers,
        mem_dim=args.mem_dim,
        lift_dim=args.lift_dim,
        top_k=args.top_k,
        lora_rank=args.lora_rank,
    )
    params = model.trainable_parameters()
    if is_main:
        print(
            f"PathA Full Trainer | model={args.model} | layers={hook_layers} | "
            f"lora_r={args.lora_rank} | trainable={sum(p.numel() for p in params):,} | "
            f"world_size={world_size} | device={device}"
        )

    episodes = load_open_domain_episodes(max_examples=args.max_passages, seed=42 + local_rank)
    if is_main:
        print(f"Loaded {len(episodes)} open-domain training passages.")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    rng = random.Random(42 + local_rank)

    def eval_heldout(tag: str) -> dict:
        model.eval()
        bl, ml, hits = 0.0, 0.0, 0
        samples = []
        with torch.no_grad():
            for ctx, q, gold in HELDOUT_CUSTOM:
                cids = tok(ctx, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                fs, _ = model.memorize_passage(cids)
                inp, lab = fmt_qa(tok, q, gold, device)
                bl += lm(input_ids=inp, labels=lab).loss.item()
                ml += model.forward_with_memory(inp, fs, labels=lab)[0].loss.item()

                model._active_fs = fs
                model._mode = "train_read"
                pref = tok.apply_chat_template(
                    [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                qids = tok(pref, return_tensors="pt", add_special_tokens=False).to(device)
                gen = lm.generate(**qids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
                model._mode = "off"
                model._active_fs = {}
                ans = tok.decode(gen[0, qids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok = gold.lower() in ans.lower()
                hits += int(ok)
                samples.append({"q": q, "gold": gold, "got": ans, "pass": ok})
        res = {
            "base_loss": round(bl / len(HELDOUT_CUSTOM), 4),
            "mem_loss": round(ml / len(HELDOUT_CUSTOM), 4),
            "exact": f"{hits}/{len(HELDOUT_CUSTOM)}",
            "samples": samples,
        }
        if is_main:
            print(f"[{tag}] base_loss={res['base_loss']} | mem_loss={res['mem_loss']} | exact={res['exact']}")
            for s in samples:
                print(f"  [{'PASS' if s['pass'] else 'MISS'}] Q: {s['q']} | gold='{s['gold']}' | got='{s['got']}'")
        return res

    pre = eval_heldout("PRE-TRAIN")
    t0 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        ep = episodes[(step - 1) % len(episodes)]
        opt.zero_grad()

        cids = tok(ep["ctx"], return_tensors="pt", truncation=True, max_length=128, add_special_tokens=False)[
            "input_ids"
        ].to(device)
        fs, mean_gate = model.memorize_passage(cids)

        q, a = rng.choice(ep["qa"])
        inp, lab = fmt_qa(tok, q, a, device)
        out_mem, _ = model.forward_with_memory(inp, fs, labels=lab)

        # Locality protection (preserve base world knowledge + low leverage on unrelated queries)
        lq, la = rng.choice(LOCALITY_QA)
        linp, llab = fmt_qa(tok, lq, la, device)
        out_loc, loc_levs = model.forward_with_memory(linp, fs, labels=llab)
        l_loc_lev = torch.stack([v.mean() for v in loc_levs.values()]).mean()

        loss = out_mem.loss + 0.25 * out_loc.loss + 0.20 * l_loc_lev + 0.03 * mean_gate
        loss.backward()

        if world_size > 1:
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if is_main and (step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps):
            print(
                f"  step {step:5d}/{args.steps} | mem_loss={out_mem.loss.item():.4f} | "
                f"loc_loss={out_loc.loss.item():.4f} | loc_lev={l_loc_lev.item():.3f} | "
                f"gate={mean_gate.item():.3f} | {time.perf_counter()-t0:.1f}s"
            )

    post = eval_heldout(f"POST-TRAIN ({time.perf_counter()-t0:.1f}s)")

    if is_main:
        save_p = Path(args.save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": args.model,
                "hook_layers": hook_layers,
                "lora_rank": args.lora_rank,
                "mem_layers": model.mem_layers.state_dict(),
                "lora_state": {f"lora_{i}": p.detach().cpu() for i, p in enumerate(model.lora_params)},
            },
            save_p,
        )
        Path(args.report_path).write_text(
            json.dumps({"model": args.model, "steps": args.steps, "pre": pre, "post": post}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved Path A checkpoint -> {save_p}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
