# SpectralDream-Hybrid: Two-Speed Spectral Memory Consolidation for Constant-Memory Hybrid Language Models

**Author:** WONG SZE LAM  
**Paper:** [PDF (`paper/main.pdf`)](paper/main.pdf) | [LaTeX Source (`paper/main.tex`)](paper/main.tex) | [BibTeX (`paper/references.bib`)](paper/references.bib)

---

## Overview

**SpectralDream-Hybrid** is a constant-memory ($O(1)$) $3{:}1$ hybrid language model architecture that interleaves three **SpectralDream Gated DeltaNet** layers with one **sliding-window causal Softmax attention** layer ($W=512$).

- **Wake Phase:** Chunkwise-parallel WY Gated DeltaNet updates fast working memory $W_{\mathrm{fast}}$ ($3.58\times 10^{-7}$ exact match to sequential recurrence, **$8.67\times$ faster**), while a differentiable salience projection accumulates session key-covariance $C_{\mathrm{sess}}$.
- **Sleep Phase:** An eigendecomposition filtered by the parameter-free **Marchenko–Pastur** random-matrix bulk threshold ($\lambda_{\mathrm{MP}}$) isolates signal eigenmodes, consolidates them into persistent slow weights $W_{\mathrm{slow}}$ via an orthogonal handoff ($W_{\mathrm{fast}} \leftarrow W_{\mathrm{fast}}(I - \Pi)$), and resolves conflicting updates using **contradiction-gated Schur-complement PSD downdating** (provably preserving $F_{\mathrm{slow}} \succeq 0$).
- **Zero-Regression Frontier Transfer:** Wraps pretrained `Qwen/Qwen3.5-4B` ($24$ asymmetric Gated DeltaNet layers + $8$ Softmax layers) with `0.00e+00` Step-0 exactness and `<0.1%` trainable parameters.

---

## Key Verified Results

### 1. 150M Clean 4-Way From-Scratch Comparison (200M Unique FineWeb-Edu Tokens, 1× H100)

| Model | Params | WikiText-2 PPL ↓ | FW Cold PPL ↓ | FW After 2K ↓ | New Session ($W_{\mathrm{fast}}=0$) ↓ | LAMBADA ↑ | PIQA ↑ | BoolQ ↑ | 6-Task Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer | 123.6M | 149.18 | 53.34 | 195.47 | 58.54 | 5.6% | 57.2% | 58.4% | 40.5% |
| Gated DeltaNet | 130.9M | 154.82 | 49.06 | 56.45 | 49.06 | 4.6% | 57.6% | 57.2% | 40.4% |
| SpectralDream | 131.0M | 153.96 | 49.76 | 53.46 | 46.97 | 3.2% | 57.2% | 54.8% | 40.1% |
| **SpectralDream-Hybrid (3:1)** | **129.2M** | **129.29** | **47.86** | **51.51** | **46.49** | **9.0%** | **58.4%** | **62.2%** | **42.0%** |

### 2. Causal Verification of $W_{\mathrm{slow}}$ on `spectral_hybrid` ($W_{\mathrm{fast}} = 0$, KV $= \emptyset$)

| Evaluation Condition | Held-Out Part 2 PPL ↓ | $\Delta$ vs. Cold |
| :--- | :---: | :---: |
| Cold Baseline ($W_{\mathrm{slow}} = 0$) | 47.862 | `0.000` |
| $W_{\mathrm{slow}}$ Frozen (`consolidate()` disabled) | 47.862 | `0.000` (zero leakage) |
| Wrong-Article $W_{\mathrm{slow}}$ | 49.650 | `+1.788` |
| **Right-Article $W_{\mathrm{slow}}$** | **46.490** | **`-1.372`** (**`-3.160`** vs. Wrong) |

### 3. Pretrained `Qwen/Qwen3.5-4B` Continual Mid-Training (`0.087%` Trainable Params, 350 Steps)

| Held-Out Split ($W_{\mathrm{fast}} = 0$) | Checkpoint | Cold | Frozen | Wrong | Right | Right $-$ Wrong |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FineWeb-Edu (PPL ↓)** | Step 0 | 11.2505 | 11.2505 | 11.3221 | 11.1194 | `-0.2027` |
| **FineWeb-Edu (PPL ↓)** | **Final (350 steps)** | 11.0221 | 11.0221 | 11.1466 | **10.6309** | **`-0.5157`** (`2.54×`) |
| **UltraChat-200k (PPL ↓)** | Step 0 | 4.7394 | 4.7394 | 4.6933 | 4.6353 | `-0.0580` |
| **UltraChat-200k (PPL ↓)** | **Final (350 steps)** | 3.8597 | 3.8597 | 3.8776 | **3.7924** | **`-0.0852`** (`1.47×`) |

*(See `paper/main.pdf` Section 5 for honest limitations, including the pending `deltanet_hybrid` 3:1 control, 200M-token BABILong scale floor, correlated BPE sibling overwrite trade-offs, and soft continuity vs. verbatim proper-noun recall on `Qwen3.5-4B`.)*

---

## Repository Structure

```text
.
├── paper/
│   ├── main.tex                         # Overleaf-ready LaTeX paper
│   ├── references.bib                   # Complete BibTeX bibliography
│   └── main.pdf                         # Compiled paper PDF
├── spectral_dream_moe/
│   └── spectral_attention.py            # Chunkwise WY Gated DeltaNet, Sliding-Window Softmax, SpectralDream-Hybrid
├── phase1/
│   ├── train_fineweb_150m.py            # 150M 4-way from-scratch FineWeb-Edu trainer
│   └── eval_phase1_suite.py             # WikiText-2, 4-way causal W_slow ablations, lm-eval, BABILong
├── phase2/
│   ├── qwen35_spectral_adapter.py       # Native Qwen3.5-4B GatedDeltaNet SpectralDream wrapper
│   └── train_qwen35_sleep.py            # Continual mid-training (FineWeb-Edu + dependency-filtered UltraChat-200k)
├── tests/
│   ├── test_spectral_attention.py       # Core architecture, chunkwise WY exactness & zero-leakage tests (10/10)
│   └── test_qwen35_spectral_adapter.py  # Step-0 exactness & cross-session W_slow tests for Qwen3.5
└── results/                             # Verified JSON benchmark reports backing Tables 1–4
```

---

## Quickstart & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests (chunkwise WY exactness, 3:1 hybrid layout, O(1) KV cap, zero-leakage)
pytest tests/test_spectral_attention.py tests/test_qwen35_spectral_adapter.py
```

### Reproduce 150M From-Scratch Training & Evaluation (1× H100)

```bash
python3 phase1/train_fineweb_150m.py --arch spectral_hybrid --tokens 200000000
python3 phase1/eval_phase1_suite.py --checkpoint checkpoints/spectral_hybrid_150m.pt
```

### Reproduce `Qwen/Qwen3.5-4B` Continual Mid-Training (1× H100)

```bash
python3 phase2/train_qwen35_sleep.py --model Qwen/Qwen3.5-4B --steps 350
```

---

## Citation

```bibtex
@misc{wong2026spectraldream,
  title  = {SpectralDream-Hybrid: Two-Speed Spectral Memory Consolidation for Constant-Memory Hybrid Language Models},
  author = {Wong, Sze Lam},
  year   = {2026},
  note   = {Preprint and open-source implementation}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
