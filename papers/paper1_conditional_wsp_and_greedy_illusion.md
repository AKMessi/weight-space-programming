# The Greedy-Perturbation Illusion and Zero-Gradient Control-Flow Compilation in Weight Space

**Author:** Aaryan Kakad (Independent Machine Learning Researcher)  
**Edition:** December 2026 — 5-Model Scale-Up (`0.6B` to `8.2B`, 4 Architectural Families, `33,741` Verified WSP Responses, `0` Errors)  
**Companion Paper:** [Paper 2: The Quantization Cliff of Weight-Space Programming & Hardware-Aligned BA-WSC](paper2_quantization_cliff_and_ba_wsc.md)  
**Camera-Ready PDF:** [Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf](Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf)  
**Code, Raw Evidence & Verification:** `python scripts/wsp_verify_papers.py`

---

## Abstract

Reasoning language models (`0.6B–8.2B`) routinely exhaust their token budget through recursive overthinking and repetition loops inside `<think>` traces. While Weight-Space Programming (WSP) and steering-to-weights methods promise training-free fixes by directly editing frozen weights, causal evaluation on finite-budget reasoning benchmarks has lagged behind headline accuracy claims. We first expose two severe methodological traps across `0.6B–8.2B` models that invalidate naive weight-editing evaluations: **(1) The Bidirectional Greedy-Perturbation Illusion**, wherein injecting pure zero-information isotropic Gaussian noise into frozen MLP weights creates chaotic `temp=0.0` swings in **both directions**—gaining `+6.0 pp` on `Qwen3-0.6B` (`34.7% -> 40.7%`, spanning a `6.0 pp` band across 6 draws) and `+4.7 pp` on `DeepSeek-R1-Llama-8B` (while inflating `BA-WSC k=256` by `2.7×`, `+10.0 -> +3.7 pp`), yet **dropping `-6.0 pp` (`24.0% -> 18.0%`, exact McNemar `p = 0.0490` — a spurious significant false negative)** on `Qwen3-8B`—before collapsing completely to flat zero across all five models under multi-seed stochastic sampling (`temp=0.6`; 5-model pooled `N = 1,200` `Q8_0` random noise: `+0.17 pp` Clean-EOS, `p = 0.931`; `+0.08 pp` standard accuracy, `p = 1.000`); and **(2) The Final-Answer Echo Trap**, wherein high-dose edits score `+8.7 pp` (`p = 0.029`) under standard `\boxed{}` grading at zero perplexity loss while doubling repetition loops (`29 -> 59`, `p = 0.0001`) and plunging below random noise (`32.0%`, `p = 0.011`) under strict Clean-EOS auditing.

To address overthinking causally under strict stochastic controls, we build a `0.00e+00`-diff GGUF-to-PyTorch mechanistic tracer and uncover a **universal late-MLP reasoning-control surge** alongside a tight post-RMSNorm **Virtual Constant-1 Bias Register $b^*$** (`std(b*^T x) = 0.011–0.074`) across **five models spanning four architectural families from `0.6B` to `8.2B`**: pure GQA Transformers (`Qwen3-0.6B`, `Qwen3-8B`—where we additionally uncover a sharp `33.5×` mid-depth phase transition at `L16`), hybrid Gated-DeltaNet + Full-Attention (`Qwen3.5-0.8B`), RL-distilled Qwen2 (`DeepSeek-R1-Distill-Qwen-1.5B`), and RL-distilled Meta Llama-3.1 (`DeepSeek-R1-Distill-Llama-8B`). Leveraging this geometry, we introduce two zero-gradient, zero-extra-byte, zero-latency compilers: **(i) Null-Space-Gated Oblique Surgery (`oblique_res`)** and **(ii) Nonlinear Dormant-SwiGLU `IF-THEN` Compilation (`BA-WSC`)**. Across **`N = 1,200` untouched held-out `MATH-500` stochastic rollouts at `Q8_0`** spanning all five models (`M = 750` unique model×problem clusters; `33,741` total WSP responses, `0` errors), `oblique_res` improves strict Clean-EOS accuracy by **`+5.50 pp` over baseline** (`+121 / -55`, exact McNemar `p = 7.20e-7`, 100k-permutation clustered `cl_p < 1e-4`) and **`+5.33 pp` over matched random noise** (`+123 / -59`, `p = 2.40e-6`, `cl_p < 1e-4`), while `BA-WSC` gains **`+3.92 pp` over baseline** (`p = 0.00051`, `cl_p = 0.00050`) and **`+3.75 pp` over random noise** (`p = 0.00072`, `cl_p = 0.00118`). On native-RL `Qwen3-8B` (`8.19B`, 3 of 36 layers edited), `oblique_res` beats `random_matched` by **`+8.67 pp`** (`34/8`, `cl_p = 0.00015`) and `BA-WSC k=256` beats `random_matched` by **`+7.33 pp`** (`33/11`, `cl_p = 0.00305`) while **strictly improving WikiText-2 PPL at all three precisions (`-0.030, -0.024, -0.007`)** with `0.0 pp` `Copy-90` loss. Across all precisions (`N = 2,550`), `oblique_res` gains `+4.86 pp` (`p = 3.75e-10`) and `BA-WSC` gains `+3.84 pp` (`p = 6.50e-7`), while math-calibrated edits transfer zero-shot to non-math science `ARC-Challenge-100` (`+15.0 pp`, `p = 0.0003`) and cut wall-clock time by `20%–30%`.

---

## 1. Two Methodological Traps in Reasoning Weight Editing

### 1.1 The Bidirectional Greedy-Perturbation Illusion (`0.6B -> 8.2B`)

| Model (`MATH-500-strat150`) | Arm / Perturbation | Greedy `temp=0.0` (`N=150`) | Stochastic `temp=0.6` (`N=300`) | Diagnosis |
|---|---|---:|---:|---|
| `Qwen3-0.6B` (`0.6B`) | `baseline` (`BF16` / `Q8_0`) | `34.7%` / `38.0%` EOS | `35.0%` (`105/300`) | 6 zero-info draws span `34.7%–40.7%` |
| `Qwen3-0.6B` (`0.6B`) | **`random_matched`** (`s999`) | **`+6.00 pp`** (`40.7%`) | `-0.33 pp` (`104/300`, `cl_p=1.000`) | **False positive** (`+6.0 pp -> 0`) |
| `Llama-8B` (`8.03B`) | `baseline` (`Q8_0`) | `42.0%` STD/EOS | `46.0%` (`138/300`) | Greedy depresses baseline `-4.0 pp` |
| `Llama-8B` (`8.03B`) | **`random_matched`** | **`+4.67 pp`** (`14%` flips) | `+3.00 pp` (`cl_p=0.209`) | **False positive** noise drift |
| `Llama-8B` (`8.03B`) | **`bawsc256_res`** | **`+10.00 pp`** (`p=0.0041`) | `+3.67 pp` (`cl_p=0.146`) | **`63%` greedy inflation (`2.7×`)** |
| `Qwen3-8B` (`8.19B`) | `baseline` (`Q8_0`) | `24.0%` STD (`19.3%` EOS) | `22.7%` STD (`21.7%` EOS) | Stochastic stabilizes baseline |
| `Qwen3-8B` (`8.19B`) | **`random_matched`** | **`-6.00 pp` (`p=0.0490`!)** | `-0.33 pp` (`cl_p=1.000`) | **Spurious `p < 0.05` false negative!** |
| **5-Model Pooled (`Q8_0`)** | **`random_matched` (`N=1,200`)** | Chaotic `±6.0 pp` swings | **`+0.08 pp` STD (`p=1.000`) / `+0.17 pp` EOS (`p=0.931`)** | **Exact zero under `temp=0.6`** |

### 1.2 The Final-Answer Echo Trap & Strict Clean-EOS Auditing

High-dose `bawsc32_res_a0.70` on `Qwen3-0.6B-BF16` scores `66/150 (44.0%, +8.7 pp, p=0.0294)` under standard `\boxed{}` grading at `ΔPPL = -0.022`, yet doubles repetition loops (`29 -> 59`, `p=0.0001`) by echoing `\boxed{answer}` after `</think>` until forced truncation, collapsing to **`48/150 (32.0%)`** (`p=0.0106` worse than random) under **Strict Clean-EOS** (`Correct ∧ HasThinkClose ∧ FinishReason == "stop"`).

![Figure 1: Bidirectional Greedy-Perturbation Illusion & Echo Trap](figures/p1_fig1_greedy_illusion_and_stochastic.png)

---

## 2. Universal 5-Model Anatomy, Virtual Bias $b^*$, and Zero-Gradient Compilers

Using a `0.00e+00`-diff GGUF-to-PyTorch bridge (`src/wsp/gguf_to_torch.py`), we trace every decoder layer across all five models:
1. **`Qwen3-0.6B` (28L Pure GQA):** Surge L16–L22 (`1.12 -> 6.98`), frozen `[18, 20, 22]`, OOS `vb_std = 0.048–0.074`.
2. **`Qwen3.5-0.8B` (24L Hybrid: 18 Gated-DeltaNet + 6 Full-Attention):** `10×` spike precisely at Full-Attention L15 (`0.1723`) and L19 (`0.1372`), frozen `[15, 19, 21]`, `vb_std = 0.0208–0.0252`.
3. **`DeepSeek-R1-Distill-Qwen-1.5B` (28L Qwen2 RL):** `35×` late-MLP surge at L19–L26 (`1.316 -> 7.776`), frozen `[20, 22, 25]`, `vb_std = 0.0198–0.0250`.
4. **`DeepSeek-R1-Distill-Llama-8B` (32L Meta Llama-3.1):** Late-MLP surge (`MLPDiff: 0.07 -> 17.42` at L31, `LoopProj = 14.772`), frozen `[23, 25, 27]`, tightest Virtual Bias **`vb_std = 0.0107–0.0190`**.
5. **`Qwen/Qwen3-8B` (36L Native-RL GQA):** `AUROC_x = 1.0000` across all 31 layers `L5–L35`, sharp **`33.5×` mid-depth phase transition at `L16`** (`LoopProj: 0.58 -> 19.49`) before terminal `L34–L35` surge (`143.20`, `MLPDiff = 180.78`), frozen `[26, 28, 30]`, `vb_std = 0.0379–0.0389`.

![Figure 2: Universal 5-Model Late-MLP Anatomy & Virtual Bias b*](figures/p1_fig2_universal_layer_anatomy.png)

---

## 3. Main Experimental Results (`0.6B -> 8.2B`, Stochastic `temp=0.6`)

### 3.1 Five-Model `Q8_0` Stochastic Replication (`MATH-500-strat150`)

| Model (`Q8_0`, `temp=0.6`) | Arm | PPL (`ΔPPL`) | STD | Clean-EOS | Hit-Lim | Copy-90 | `p` / `cl_p` (Base / Rand) |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3-0.6B** (`N=300`) | `baseline` | `19.306 (0.000)` | `109 (36.3%)` | `105 (35.0%)` | `189` | `64/90` | — |
| | `random_s999` | `19.282 (-0.023)` | `109 (36.3%)` | `104 (34.7%)` | `191` | `64/90` | `1.000` / — (`cl_p`) |
| | `bawsc32_res_a0.25` | **`19.287 (-0.018)`** | `118 (39.3%)` | `114 (38.0%)` | `173` | `65/90` | `0.255` / `0.154` (cls `0.020`) |
| | **`oblique_res_a0.25`** | `19.446 (+0.141)` | **`125 (41.7%)`** | **`122 (40.7%)`** | **`171`** | `64/90` | **`0.0148` / `0.0146`** (`cl_p`) |
| **Qwen3.5-0.8B** (`N=150`) | `baseline` | `15.513 (0.000)` | `6 (4.0%)` | `1 (0.7%)` | `149` | `66/90` | — |
| | `random_matched` | `15.723 (+0.210)` | `4 (2.7%)` | `3 (2.0%)` | `147` | `67/90` | `0.500` / — |
| | `bawsc32_res_a0.45` | **`15.541 (+0.028)`** | `8 (5.3%)` | `3 (2.0%)` | `145` | `66/90` | `0.625` / `1.000` (cls `0.031`) |
| | **`oblique_res_a1.0`** | `15.814 (+0.301)` | **`12 (8.0%)`** | **`10 (6.7%, 10×)`** | **`126`** | `66/90` | **`0.0039` / `0.0391`** |
| **DeepSeek-R1-1.5B** (`N=150`) | `baseline` | `37.254 (0.000)` | `45 (30.0%)` | `43 (28.7%)` | `77` | `68/90`* | — |
| | `random_matched` | `37.298 (+0.044)` | `40 (26.7%)` | `39 (26.0%)` | `82` | `76/90`* | `0.541` / — |
| | `bawsc32_res_a0.5` | **`37.257 (+0.003)`** | `51 (34.0%)` | `49 (32.7%)` | **`67`** | `67/90`* | `0.377` / `0.064` (cls `0.0043`) |
| | **`oblique_res_a0.25`** | `37.338 (+0.084)` | **`55 (36.7%)`** | **`53 (35.3%)`** | `69` | `70/90`* | `0.121` / **`0.0288`** |
| **Llama-3.1-8B** (`N=300`) | `baseline` | `13.695 (0.000)` | `138 (46.0%)` | `138 (46.0%)` | `36.0%` | `30.0%` | — |
| | `random_matched` | `13.697 (+0.002)` | `147 (49.0%)` | `146 (48.7%)` | `36.0%` | `27.8%` | `0.256` (`cl_p=0.209`) |
| | **`bawsc256_res`** | **`13.745 (+0.050)`** | **`149 (49.7%)`** | **`149 (49.7%)`** | **`35.3%`** | **`34.4%`** | `0.152` (`cl_p=0.146`; pooled `0.0298`) |
| | `oblique_res` (`α=0.15`) | `14.069 (+0.374)` | `146 (48.7%)` | `145 (48.3%)` | `36.0%` | `31.1%` | `0.371` (`cl_p=0.229`) |
| **Qwen3-8B** (`N=300`) | `baseline` | `9.131 (0.000)` | `68 (22.7%)` | `65 (21.7%)` | `78.3%` | `71.1%` | — |
| | `random_matched` | `9.139 (+0.009)` | `67 (22.3%)` | `62 (20.7%)` | `81.3%` | `71.1%` | `0.680` / — (`cl_p`) |
| | **`bawsc256_res`** | **`9.100 (-0.030)`** | **`87 (29.0%)`** | **`84 (28.0%)`** | **`71.7%`** | **`71.1%`** | **`0.0091` / `0.0031`** (`cl_p`) |
| | **`oblique_res`** | `9.273 (+0.143)` | **`93 (31.0%)`** | **`88 (29.3%)`** | **`70.7%`** | **`71.1%`** | **`0.0013` / `0.0002`** (`cl_p`) |

### 3.2 Five-Model Pooled Meta-Analysis (`research/wsp/five_model_meta_analysis.json`)

- **3-Model Small (`0.6B–1.5B`, `Q8_0`, `N=600`):** `oblique_res` vs. base **`+61 / -25`** (`+6.00 pp`, `p = 0.000130`, Fisher `p = 0.000586`); vs. random **`+65 / -26`** (`+6.50 pp`, `p = 5.31e-5`).
- **5-Model Pooled (`0.6B–8.2B`, `Q8_0`, `N=1,200`, `M=750` unique clusters):**
  - `random_matched` vs. base: `+0.17 pp` Clean-EOS (`67/65`, `p = 0.931`, `cl_p = 0.928`), `+0.08 pp` STD (`p = 1.000`).
  - **`oblique_res` vs. base:** **`+5.50 pp`** (`+121 / -55`, `p = 7.20e-7`, `cl_p < 1e-4`); vs. random **`+5.33 pp`** (`+123 / -59`, `p = 2.40e-6`, `cl_p < 1e-4`).
  - **`BA-WSC` vs. base:** **`+3.92 pp`** (`+112 / -65`, `p = 0.00051`, `cl_p = 0.00050`); vs. random **`+3.75 pp`** (`+108 / -63`, `p = 0.00072`, `cl_p = 0.00118`).
- **All-Precisions Grand Pooled (`Q8_0 + Q4_0 + Q3_K_M`, `N=2,550`, `M=750`):** `oblique_res` **`+4.86 pp`** (`258/134`, `p = 3.75e-10`, `cl_p < 1e-4`); `BA-WSC` **`+3.84 pp`** (`241/143`, `p = 6.50e-7`, `cl_p = 2.0e-5`).
- **OOD & Zero-Shot Transfer (`Qwen3-0.6B` & `Llama-8B`):** `Qwen3-0.6B` `GSM8K-100` `71/100 -> 80/100` (`+9 pp`, `p=0.049`; `+16 pp` vs random `p=0.0001`, `-30%` wall time); zero-shot science `ARC-100` `56/100 -> 71/100` (`oblique_res +15 pp`, `p=0.0003`) and `67/100` (`BA-WSC +11 pp`, `p=0.0074`). `Llama-8B` `Q8_0` pooled across all 4 held-out suites (`N=590`): `bawsc256_res` `58.31%` vs `54.58%` (`p=0.0298`, `ΔPPL=+0.050`).

![Figure 3: 5-Model Q8_0 Stochastic Replication & OOD Transfer](figures/p1_fig3_ood_and_cross_arch.png)

![Figure 4: 5-Model Pareto Frontier & Qwen3-8B Multi-Precision](figures/p1_fig4_pareto_ppl_vs_acc.png)

---

## 4. Honest Limitations & Provenance

1. On `DeepSeek-R1-Llama-8B`, our pre-registered `ΔPPL <= 0.5` dev gate rejected `oblique α=0.25` (`ΔPPL=+0.676`) and selected `α=0.15`, yielding modest `MATH-300` individual gains (`cl_p=0.146–0.229`; reaching `p=0.0298` pooled across `N=590` for `bawsc256_res`, and `p=0.0022` at `Q3_K_M` in Paper 2).
2. On `Qwen3-8B`, the 6.0h / `0.00 CU` compute guard completed all 13 core study arms (`4,894` responses, `0` errors) and skipped `Qwen3-8B` `GSM8K`/`ARC` OOD.
3. Full mathematical proofs, appendices, cryptographic SHA-256 digests (`f9c9f1d3c1e21755`, `cedf89af31c9041b`, `6ec1aa822868a25c`, `65eab3030181fd78`, `32d6959fabfc2fee`), and reproducible tables appear in the camera-ready PDF ([Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf](Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf)) and Typst source ([typst/paper1_conditional_wsp_and_greedy_illusion.typ](typst/paper1_conditional_wsp_and_greedy_illusion.typ)).
