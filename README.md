# Weight-Space Programming & Quantization Survival in Reasoning LLMs

**Author:** Aaryan Kakad (Independent Machine Learning Researcher)  
**Edition:** December 2026 — **5-Model (`0.6B` → `8.2B`, 4 Architectures), 8-Quantizer Edition**  
**Links:** [Interactive Research Site](https://akmessi.github.io/weight-space-programming/) · [Paper 1 (PDF, 14 pp)](papers/Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf) · [Paper 2 (PDF, 11 pp)](papers/Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf) · [Peer-Researcher Briefing](docs/RESEARCHER_BRIEFING.md) · [Chronological Lab Journal](research/JOURNAL.md)

Zero-gradient, zero-extra-byte, zero-latency **Weight-Space Programming (WSP)** compilers and universal hardware-aligned low-bit quantization survival theory, evaluated end-to-end across **five reasoning LLMs spanning four architectural families from `0.6B` to `8.2B`** (`Qwen3-0.6B` pure GQA, `Qwen3.5-0.8B` hybrid Gated-DeltaNet + Full-Attention, `DeepSeek-R1-Distill-Qwen-1.5B` RL-distilled Qwen2, `DeepSeek-R1-Distill-Llama-8B` Meta Llama-3.1, and `Qwen/Qwen3-8B` 8.19B native-RL GQA) and **eight production quantization formats** (`GGUF Q8_0/Q4_0/Q4_K_M/Q3_K_M`, `AWQ/GPTQ INT4/INT3`, `Sym-INT4`, and live PyTorch CUDA `BitsAndBytes NF4/FP4`), totaling **`351` verified WSP runs, `33,741` raw inference responses, `40,280,717` generated completion tokens, and `0` errors (`0 / 33,741`)**.

![Paper 1 Figure 3: 5-Model Stochastic Replication, Pooled N=1,200 Meta-Analysis & OOD Transfer](papers/figures/p1_fig3_ood_and_cross_arch.png)

---

## Companion Papers

| Paper | Camera-Ready PDF | Markdown | Typst / arXiv LaTeX | Core Contributions |
|---|---|---|---|---|
| **Paper 1** | [**Paper 1 PDF (14 pp)**](papers/Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf) | [Markdown](papers/paper1_conditional_wsp_and_greedy_illusion.md) | [Typst](papers/typst/paper1_conditional_wsp_and_greedy_illusion.typ) · [LaTeX](papers/latex/paper1_arxiv.tex) | Exposes the **Bidirectional Greedy-Perturbation Illusion** (`+6.0 pp` false positive on `0.6B`, `2.7×` inflation on `Llama-8B`, spurious `-6.0 pp` `p = 0.0490` false negative on `Qwen3-8B` -> exact `0.08–0.17 pp` null across `N = 1,200` stochastic rollouts) & **Final-Answer Echo Trap**; uncovers the **universal 5-model late-MLP surge** (`Qwen3-8B` `L16` `33.5×` phase transition) & **Virtual Constant-1 Bias Register $b^*$**; proves **`oblique_res`** (`+5.50 pp` pooled `N = 1,200`, `p = 7.20e-7`, `cl_p < 1e-4`; `+4.86 pp` across `N = 2,550`, `p = 3.75e-10`) & **`BA-WSC`** (`+3.92 pp`, `p = 0.00051`, strictly negative `ΔPPL` on `Qwen3-8B` at all precisions); zero-shot science `ARC-100 +15 pp (p = 0.0003)`. |
| **Paper 2** | [**Paper 2 PDF (11 pp)**](papers/Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf) | [Markdown](papers/paper2_quantization_cliff_and_ba_wsc.md) | [Typst](papers/typst/paper2_quantization_cliff_and_ba_wsc.typ) · [LaTeX](papers/latex/paper2_arxiv.tex) | Characterizes the **Scale-Dependent Quantization Collapse Cliff (`0.6B → 8.2B`)**; proves **Theorem 1** (arbitrary group width $k = G \in \{32, 64, 128\}$) & **Generalized Corollary 1** (GGUF K-quants $S = 256$ + `BitsAndBytes` Double Quantization $S_2 = 16,384$); verifies **`4,514×–16,685×` (`0.6B–1.5B` GGUF)**, **`8,045×` (`Llama-8B` GGUF, `0.000%` unedited altered using `1.79%` of $d_{\text{ff}}$)**, **`60,737×–93,286×` (`AWQ/GPTQ INT4/INT3`)**, and **`20.1×` cleaner live PyTorch CUDA `NF4` WikiText-2 PPL**; establishes **`PQ-BA-WSC`** (`#1` at 3-bit, `p = 0.0044`), replicated `0.8B/1.5B` crossovers (Fisher `p = 0.00210`), the **first `8B` behavioral proof of Corollary 1** (`Llama-8B Q3_K_M` `N = 440`, `p = 0.0022`), and the honest `Qwen3-8B Q3_K_M` Pareto boundary. |

---

## Verified Headline Results

Every reported number is programmatically audited directly against immutable JSON logs by [`scripts/wsp_verify_papers.py`](scripts/wsp_verify_papers.py) and embedded-text verified inside both compiled PDFs by [`scripts/wsp_build_pdfs.py`](scripts/wsp_build_pdfs.py). All confirmatory evaluations use official stochastic sampling (`temp = 0.6, top_p = 0.95, top_k = 20`) and **Strict Clean-EOS Accuracy** (`correct ∧ has_think_close ∧ finish_reason == "stop"`).

### 1. Paper 1 — Five-Model (`0.6B → 8.2B`) `Q8_0` Stochastic Replication & Pooled Meta-Analysis

| Model (`Q8_0`, `temp = 0.6`) | Benchmark ($N$) | Baseline | Matched Random | `BA-WSC` ($\Delta$PPL $\le +0.05$) | `oblique_res` (Ours) | Significance (`mc_p` / `cl_p`) |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B`** *(Pure GQA, 28L)* | `MATH-500` ($300$) | `35.0%` | `34.7%` (`-0.3pp`) | `38.0%` (`ΔPPL -0.018`) | **`40.7% (+5.7pp)`** | `cl_p = 0.0148` vs Base, `0.0146` vs Rand |
| **`Qwen3-0.6B`** *(OOD / 0-Shot Sci)* | `GSM8K` / `ARC` ($100$ ea) | `71%` / `56%` | `64%` / `62%` | `75%` / **`67% (+11pp)`** | **`80%` / `71% (+15pp)`** | `ARC p = 0.0003` (Obl), `0.0074` (BA-WSC) |
| **`Qwen3.5-0.8B`** *(Hybrid DeltaNet)* | `MATH-500` ($150$) | `0.7%` (`1`) | `2.0%` (`3`) | `2.0%` (`ΔPPL +0.028`) | **`6.7% (10, 10×)`** | `p = 0.0039` vs Base, `0.0391` vs Rand |
| **`DeepSeek-R1-1.5B`** *(Qwen2 RL)* | `MATH-500` ($150$) | `28.7%` (`43`) | `26.0%` (`39`) | `32.7%` (`ΔPPL +0.003`) | **`35.3% (53, +6.7pp)`** | `p = 0.0288` vs Rand (`-20%` wall) |
| **`DeepSeek-R1-Llama-8B`** *(Llama-3.1)* | `MATH-500` ($300$) | `46.0%` (`138`) | `48.7%` (`146`) | **`49.7% (149, #1!)`** | `48.3%` (`α=0.15` gated) | `bawsc256`: `ΔPPL +0.050`, pooled `N=590` **`p = 0.0298`** |
| **`Qwen3-8B`** *(8.19B Native-RL GQA)* | `MATH-500` ($300$) | `21.7%` (`65`) | `20.7%` (`62`) | **`28.0% (-0.030 PPL!)`** | **`29.3% (+7.7pp)`** | Obl **`cl_p = 0.00015`**, BA-WSC **`0.00305`** vs Rand |
| **5-Model Pooled (`Q8_0`)** | **All 5 (`N = 1,200`)** | `29.33%` | `29.50%` (`p=.93`) | **`33.25% (+3.92pp)`** | **`34.83% (+5.50pp)`** | Obl **`p = 7.20e-7` (`cl_p < 1e-4`)**; BA-WSC **`p = 0.00051`** |
| **5-Model Grand All-Precision** | **`Q8+Q4+Q3` (`N = 2,550`)** | `28.20%` | — | **`32.04% (+3.84pp)`** | **`33.06% (+4.86pp)`** | Obl **`p = 3.75e-10`**; BA-WSC **`p = 6.50e-7`** |

### 2. Paper 2 — Universal 8-Quantizer Proof, PQ-Healing, Crossovers & 8B Corollary 1 Proof

| Verification Axis | Quantizer / Model | Unaligned / Diffuse | Hardware-Aligned `BA-WSC` / `PQ-BA-WSC` | Exact Audited Result |
|---|---|---|---|---|
| **Theorem 1 & Cor. 1** *(Real `llama-quantize`)* | `0.6B / 0.8B / 1.5B` GGUF | `sparse64`: `cos 0.23–0.55`, `col 0.83–4.13` | `k=256`: `cos 0.996–0.99984`, `col 0.00005–0.0005` | **`4,514×–16,685×` lower collateral** (`0` extra bytes) |
| **Corollary 1 at `8B`** *(Real `llama-quantize`)* | `Llama-8B` L25 (`4096×14336`) | `oblique`: `cos 0.547`, `75.5%` uned. altered | `k=256` (`1.79%` of $d_{\text{ff}}$): **`cos 0.99744, col 0.00030`** | **`0.000%` unedited altered (`8,045×` vs unc, `1,319×` vs obl, `145×` vs `k=32`)** |
| **Universal Non-GGUF** *(Theorem 1, `G=128`)* | `AWQ/GPTQ INT4/INT3`, `Sym-INT4` | `sparse64`: `col 1.093–1.679`; `k=64`: `col 0.102–0.191` | `k=128`: **`cos 0.977–0.995, col 0.000018`** | **`60,737×–93,286×` drop (`5,686×–10,637×` purely from `k=64→128`!)** |
| **Live PyTorch CUDA `NF4`** *(1,000 resp, 0 err)* | `Llama-8B` `BnB NF4` (`G=64`, DQ) | `oblique_a0.25`: `WikiText-2 ΔPPL +0.8953` | `bawsc64_a0.25`: **`ΔPPL +0.0445`**, `#1` MATH (`46.0%`) | **`20.1×` cleaner PPL** + discovers **Level-2 DQ coupling (`S_2=16,384`)** |
| **20-Arm PQ-Healing** *(`MATH-500`, `t=0.6`)* | `Qwen3-0.6B` (`Q4_0` & `Q3_K_M`) | `Q4` base `23.3%`; `Q3` base `12.7%` | `Q4` Obl **`33.3%`**; `Q3` `PQ-BA-WSC` **`21.3%`** | **`83%` of 4-bit cliff healed** (`p=.0041`); **`#1` at 3-bit (`+68%` rel, `p=.0044`)** |
| **Small-Model Crossovers** | `Qwen3.5-0.8B` & `DeepSeek-1.5B` | `oblique`: drops below base at `4-bit`/`3-bit` | `BA-WSC`: `#1` at `Q4_0` (`+15/150`) & `+6/+6/+6` | **`p = 0.00336` (`0.8B`), `p = 0.0663` (`1.5B`), Fisher `p = 0.00210`** |
| **First `8B` Cor. 1 Behavioral Proof** | `Llama-8B Q3_K_M` (`N = 440`) | `bawsc32` `55.5%`; `base`/`oblique` `56.6%` | **`bawsc256_res` `61.14%` (`#1` on all 4 suites!)** | **Beats `k=32` (`p=.0022` / `.0357`), `noop` (`p=.0076`), `obl` (`p=.0245`)** |
| **Honest `8B` Pareto Boundary** | `Qwen3-8B Q3_K_M` (`N = 150`) | `oblique`: `27.3%` (`p=.00027`, `ΔPPL +0.164`) | `bawsc256`: `21.3%` (`ΔPPL -0.007` strictly neg!) | `Q4_K` promotion cushions 8B dense acc; `BA-WSC` wins PPL at all bit-widths |

---

## Quick Verification (No GPU Required)

Every committed claim, 5-model meta-analysis, 8-quantizer ratio, figure, and compiled PDF can be verified offline in seconds:

```bash
# 1. Verify all 72 numerical claims, 5-model meta-analysis, 8-quantizer ratios, 9 figures & PDFs
python scripts/wsp_verify_papers.py

# 2. Recompute 5-model 100k-permutation clustered meta-analysis from committed run traces/summaries
python scripts/wsp_meta_analysis.py

# 3. Run all unit tests (WSP core + GGUF transform/patch/grading infrastructure)
PYTHONPATH=src python -m unittest discover -s tests -v

# 4. Regenerate all 9 publication 300-DPI figures from committed JSON summaries
python scripts/wsp_generate_all_paper_figures.py

# 5. Recompile both publication PDFs from Typst sources and audit embedded PDF text (pip install typst pymupdf)
python scripts/wsp_build_pdfs.py
```

See [`docs/REPRODUCING.md`](docs/REPRODUCING.md) for full local and Google Colab A100 reproduction instructions (including exact `BF16` SHA-256 hashes for all 5 models and runnable notebooks in `notebooks/`).

---

## Repository Structure

```text
papers/
  Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf   # 14 pp camera-ready
  Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf                        # 11 pp camera-ready
  paper1_conditional_wsp_and_greedy_illusion.md                             # Synchronized Markdown
  paper2_quantization_cliff_and_ba_wsc.md
  figures/                                         # 9 publication 300-DPI figures (p1_fig1..4, p2_fig1..5)
  typst/                                           # Typst publication sources + NeurIPS/arXiv template
  latex/                                           # arXiv / Overleaf-ready .tex sources
  references.bib                                   # Shared BibTeX bibliography
notebooks/                                         # Zero-click Colab A100 notebooks (Day 1 Llama-8B + Day 2/3 Cross-Quant & Qwen3-8B)
site/                                              # Interactive 5-model, 8-quantizer research showcase (GitHub Pages)
src/wsp/                                           # Core WSP compilers, 0.00e+00 GGUF->PyTorch tracer, PQ loader, grader
scripts/wsp_*.py                                   # End-to-end 0.6B–8.2B pipelines, cross-quantizer audits, meta-analysis, figure & PDF builders
research/wsp/                                      # Immutable JSON summaries, audits & 5-model meta-analysis
  qwen3_0.6b/                                      # Model 1 (Pure GQA, 28L) complete logs & 20-arm quant matrix
  qwen35_0.8b/                                     # Model 2 (Hybrid Gated-DeltaNet, 24L) complete logs & crossover audit
  deepseek_r1_1.5b/                                # Model 3 (RL-Distilled Qwen2, 28L) complete 15-arm logs & crossover audit
  deepseek_r1_llama_8b/                            # Model 4 (Meta Llama-3.1-8B, 32L) 9,334-response GGUF study & Cor. 1 proof
  deepseek_r1_llama_8b_cross_quant/                # 8-quantizer audit (AWQ/GPTQ INT4/3, Sym-INT4, live PyTorch BnB NF4/FP4)
  qwen3_8b/                                        # Model 5 (Native-RL Qwen3-8B, 36L) 4,894-response study & L16 33.5x surge
  five_model_meta_analysis.json                    # 100k-permutation clustered 5-model meta-analysis (N=1,200 & N=2,550)
datasets/wsp/                                      # Pinned anti-leakage cal/dev/test splits & SHA-256 manifest
docs/
  RESEARCHER_BRIEFING.md                           # Complete peer-researcher technical briefing
  REPRODUCING.md                                   # Offline audit & full hardware/Colab reproduction guide
research/JOURNAL.md & research/PROGRESS.md         # Full chronological scientific record (including negative pilots)
```

### Preserved Historical Pilot Record (Negative Results Retained Transparently)
Earlier exploratory pilots (`FIVE_EXPERIMENTS.md`, `NEXT_EXPERIMENTS.md`, `research/portfolio-v3/`, `research/p3/`, `src/weightlab/`)—which tested five bounded pilot tracks on `Qwen3-0.6B`, `LFM3-1.7B`, and `Fable 230M` and yielded negative results on general behavioral repair—are deliberately preserved intact in git history and on disk as part of the honest, non-rewritten scientific record (see [`research/PROGRESS.md`](research/PROGRESS.md)). Those negative results directly motivated the methodological controls and conditional SwiGLU compilers developed in Papers 1 and 2.

---

## Hardware, Provenance & Transparency

- **Hardware:** Small-scale (`0.6B–1.5B`) runs executed locally on one **AMD Radeon RX 6400 (4 GB VRAM, Vulkan)** + CPU PyTorch (`AVX2 float32`, `llama.cpp` build `8864`). Large-scale `8B` (`Llama-8B`, `Qwen3-8B`) and live PyTorch CUDA `BitsAndBytes NF4` + `AWQ/GPTQ` audits executed on **NVIDIA A100-SXM4 (40 GB / 80 GB, CUDA `sm_80`)** via personal Google Colab Pro compute units. Zero target-model training or gradient updates anywhere.
- **Model Integrity (Bit-for-Bit Unmodified Base BF16 SHA-256 Digests):**
  - `Qwen3-0.6B`: `f9c9f1d3c1e21755...` · `Qwen3.5-0.8B`: `cedf89af31c9041b...` · `DeepSeek-R1-Distill-Qwen-1.5B`: `6ec1aa822868a25c...`
  - `DeepSeek-R1-Distill-Llama-8B`: `65eab3030181fd78...` · `Qwen/Qwen3-8B`: `32d6959fabfc2fee...`
- **AI-Assistance Disclosure:** Conceived, directed, authorized, and verified by Aaryan Kakad as an independent ML research program; autonomous AI coding and research agents assisted with experiment orchestration, PyTorch/GGUF/CUDA engineering, statistical verification, figure rendering, and manuscript drafting under human oversight, with every numerical claim anchored strictly in immutable raw JSON logs.

## Citation

If you use these papers, methods, or verification tools, please cite:

```bibtex
@article{kakad2026greedy,
  author  = {Aaryan Kakad},
  title   = {The Greedy-Perturbation Illusion and Zero-Gradient Control-Flow Compilation in Weight Space},
  year    = {2026},
  url     = {https://github.com/AKMessi/weight-space-programming}
}

@article{kakad2026quantization,
  author  = {Aaryan Kakad},
  title   = {The Quantization Cliff of Weight-Space Programming: Universal Hardware-Aligned Block Embedding and Post-Quantization Healing},
  year    = {2026},
  url     = {https://github.com/AKMessi/weight-space-programming}
}
```

## License

Released under the [MIT License](LICENSE).
