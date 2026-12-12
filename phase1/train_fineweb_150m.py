"""
Phase 1 Pretraining Engine: 150M / 350M Parameter Language Models on FineWeb-Edu.

Supports apples-to-apples pretraining of three matched architectures:
  - `transformer`    : Causal Softmax Attention + RoPE (FlashAttention / SDPA)
  - `deltanet`       : Chunkwise-Parallel WY Gated DeltaNet
  - `spectral_dream` : Two-Speed Spectral-Dream Fast-Weight Attention (SpecV4)

Single-GPU usage:
    python phase1/train_fineweb_150m.py --attn-type spectral_dream --preset 150m --total-tokens 2000000000

Multi-GPU DDP usage (e.g., 4x H100):
    torchrun --nproc_per_node=4 phase1/train_fineweb_150m.py --attn-type spectral_dream --preset 150m --total-tokens 2000000000 --compile

Offline local smoke test:
    python phase1/train_fineweb_150m.py --attn-type spectral_dream --preset tiny --max-steps 4 --synthetic-smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectral_dream_moe.spectral_attention import FastWeightLM

PRESETS = {
    "tiny": {"d_model": 128, "n_layers": 2, "n_heads": 4, "seq_len": 128},
    "150m": {"d_model": 768, "n_layers": 12, "n_heads": 12, "seq_len": 1024},
    "350m": {"d_model": 1024, "n_layers": 20, "n_heads": 16, "seq_len": 1024},
}


def setup_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


class FineWebStream:
    """Stateful streaming FineWeb-Edu loader that tracks exact doc_idx for exact resume."""

    def __init__(
        self,
        tokenizer,
        batch_size: int,
        seq_len: int,
        rank: int,
        world_size: int,
        skip_docs: int = 0,
    ):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.doc_idx = skip_docs
        self._iter = self._build_iter(skip_docs)

    def _build_iter(self, skip_docs: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        eos = self.tokenizer.eos_token_id
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        buf: list[int] = []
        need = self.batch_size * (self.seq_len + 1)

        seen = 0
        for row in ds:
            seen += 1
            if seen <= skip_docs:
                continue
            self.doc_idx = seen
            if (seen % self.world_size) != self.rank:
                continue
            txt = row.get("text", "")
            if len(txt) < 100:
                continue
            buf.extend(self.tokenizer.encode(txt, add_special_tokens=False))
            buf.append(eos)
            while len(buf) >= need:
                chunk = buf[:need]
                buf = buf[need:]
                t = torch.tensor(chunk, dtype=torch.long).view(self.batch_size, self.seq_len + 1)
                yield t[:, :-1], t[:, 1:]

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        return next(self._iter)


class SyntheticStream:
    """Offline synthetic stream for fast local CI / smoke testing."""

    def __init__(self, vocab_size: int, batch_size: int, seq_len: int, seed: int = 42):
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.doc_idx = 0
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.doc_idx += 1
        t = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=self.g)
        return t[:, :-1], t[:, 1:]


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(warmup_steps, 1))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_model(args, vocab_size: int, device: torch.device) -> FastWeightLM:
    cfg = PRESETS[args.preset]
    extra = {}
    if args.attn_type in ("spectral_dream", "spectral_hybrid"):
        extra = {
            "chunk_size": args.chunk_size,
            "lam": 0.05,
            "min_eig": 0.45,
            "mp_sigma": 0.30,
            "read_thresh": 0.12,
            "contra_thresh": 0.80,
            "center_keys": False,
        }
        if args.attn_type == "spectral_hybrid":
            extra["hybrid_ratio"] = args.hybrid_ratio
            extra["window_size"] = args.window_size if args.window_size > 0 else 512
    elif args.attn_type in ("deltanet", "deltanet_hybrid"):
        extra = {"chunk_size": args.chunk_size}
        if args.attn_type == "deltanet_hybrid":
            extra["hybrid_ratio"] = args.hybrid_ratio
            extra["window_size"] = args.window_size if args.window_size > 0 else 512
    elif args.attn_type == "transformer" and args.window_size > 0:
        extra = {"window_size": args.window_size}

    model = FastWeightLM(
        vocab_size=vocab_size,
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        attn_type=args.attn_type,
        **extra,
    ).to(device)
    return model


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    doc_idx: int,
    args: argparse.Namespace,
    vocab_size: int,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    raw = model.module if isinstance(model, DDP) else model
    # Handle torch.compile wrapper if present
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    cfg = PRESETS[args.preset]
    torch.save(
        {
            "model_state_dict": raw.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "doc_idx": doc_idx,
            "config": {
                "vocab_size": vocab_size,
                "d_model": cfg["d_model"],
                "n_layers": cfg["n_layers"],
                "n_heads": cfg["n_heads"],
                "attn_type": args.attn_type,
                "chunk_size": args.chunk_size,
                "window_size": args.window_size if args.window_size > 0 else None,
                "hybrid_ratio": args.hybrid_ratio,
            },
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attn-type",
        type=str,
        default="spectral_dream",
        choices=[
            "transformer",
            "deltanet",
            "spectral_dream",
            "deltanet_hybrid",
            "spectral_hybrid",
        ],
    )
    parser.add_argument("--preset", type=str, default="150m", choices=list(PRESETS.keys()))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=0, help="0 uses preset default")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--window-size", type=int, default=0, help="Sliding window size (0=full for transformer, 512 for hybrids)")
    parser.add_argument("--hybrid-ratio", type=int, default=4, help="Every Nth layer is sliding-window softmax in hybrid models (4 = 3:1)")
    parser.add_argument("--total-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--max-steps", type=int, default=0, help="Overrides total-tokens if > 0")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--sleep-phase-frac", type=float, default=0.10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="checkpoints/phase1")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    rank, world_size, _, device = setup_ddp()
    is_main = rank == 0

    cfg = PRESETS[args.preset]
    seq_len = args.seq_len if args.seq_len > 0 else cfg["seq_len"]

    if args.synthetic_smoke:
        vocab_size = 512
        tokenizer = None
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        vocab_size = tokenizer.vocab_size

    torch.manual_seed(42 + rank)
    model = build_model(args, vocab_size, device)
    n_params = model.num_parameters()

    tokens_per_step = args.batch_size * seq_len * args.grad_accum * world_size
    max_steps = args.max_steps if args.max_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    sleep_start_step = int(max_steps * (1.0 - args.sleep_phase_frac))

    if is_main:
        print(
            f"[Phase 1] attn={args.attn_type} | preset={args.preset} | "
            f"params={n_params:,} | world={world_size} | device={device} | "
            f"toks/step={tokens_per_step:,} | max_steps={max_steps:,} | "
            f"sleep_start={sleep_start_step:,}",
            flush=True,
        )

    # Separate weight decay groups (no decay on norms/biases)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.max_lr,
        betas=(0.9, 0.95),
    )

    start_step = 0
    tokens_seen = 0
    resume_doc_idx = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        resume_doc_idx = int(ckpt.get("doc_idx", 0))
        if is_main:
            print(
                f"[Phase 1] Resumed from {args.resume} at step={start_step}, "
                f"tokens={tokens_seen:,}, doc_idx={resume_doc_idx:,}"
            )

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]
    if world_size > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    stream = (
        SyntheticStream(vocab_size, args.batch_size, seq_len, seed=42 + rank)
        if args.synthetic_smoke
        else FineWebStream(
            tokenizer, args.batch_size, seq_len, rank, world_size, skip_docs=resume_doc_idx
        )
    )

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{args.attn_type}_{args.preset}_log.jsonl")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model.train()
    t0 = time.time()
    t_log = t0

    for step in range(start_step + 1, max_steps + 1):
        lr = get_lr(step - 1, args.warmup_steps, max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        in_sleep_phase = (
            args.attn_type in ("spectral_dream", "spectral_hybrid")
            and args.sleep_phase_frac > 0
            and step >= sleep_start_step
            and seq_len >= 128
        )

        for micro in range(args.grad_accum):
            x, y = next(stream)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                if in_sleep_phase:
                    # 2-segment cross-session sleep consolidation inside pretraining!
                    # Use eager `raw_m` to avoid torch.compile symbolic-shape stalls on
                    # dynamic W_slow expert lists and half-length segments.
                    raw_m = model.module if isinstance(model, DDP) else model
                    if hasattr(raw_m, "_orig_mod"):
                        raw_m = raw_m._orig_mod
                    half = x.shape[1] // 2
                    _, st, l1 = raw_m(x[:, :half], targets=y[:, :half])
                    st = raw_m.consolidate_states(st, reset_fast=(micro % 2 == 0))
                    _, _, l2 = raw_m(x[:, half:], states=st, targets=y[:, half:])
                    loss = (0.4 * l1 + 0.6 * l2) / args.grad_accum
                else:
                    _, _, loss = model(x, targets=y)
                    loss = loss / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_seen += tokens_per_step

        if is_main and (step == 1 or step % args.log_every == 0 or step == max_steps):
            now = time.time()
            dt = max(now - t_log, 1e-6)
            step_count = 1 if step == 1 else min(args.log_every, step)
            toks_s = (tokens_per_step * step_count) / dt
            ppl = math.exp(min(step_loss, 20.0))
            print(
                f"  [{args.attn_type:14s}] step {step:5d}/{max_steps} | "
                f"toks={tokens_seen/1e6:7.2f}M | loss={step_loss:.4f} | "
                f"ppl={ppl:7.2f} | lr={lr:.2e} | {toks_s:,.0f} tok/s | "
                f"{'SLEEP' if in_sleep_phase else 'BASE '}",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(
                    json.dumps(
                        {
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "loss": round(step_loss, 5),
                            "ppl": round(ppl, 3),
                            "lr": lr,
                            "toks_per_sec": round(toks_s, 1),
                            "sleep_phase": in_sleep_phase,
                        }
                    )
                    + "\n"
                )
            t_log = now

        if is_main and (step % args.save_every == 0 or step == max_steps):
            ckpt_path = os.path.join(args.out_dir, f"{args.attn_type}_{args.preset}_step{step}.pt")
            save_checkpoint(
                ckpt_path, model, optimizer, step, tokens_seen, stream.doc_idx, args, vocab_size
            )
            print(
                f"  [Checkpoint] Saved -> {ckpt_path} (doc_idx={stream.doc_idx:,})",
                flush=True,
            )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
