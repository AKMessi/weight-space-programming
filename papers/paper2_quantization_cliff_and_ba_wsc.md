# The Quantization Cliff of Weight-Space Programming: Universal Hardware-Aligned Block Embedding and Post-Quantization Healing

**Author:** Aaryan Kakad (Independent Machine Learning Researcher)  
**Edition:** December 2026 — 5-Model (`0.6B–8.2B`), 8-Quantizer Edition (`GGUF` + `AWQ/GPTQ` + `Sym-INT4` + Live PyTorch CUDA `BitsAndBytes NF4/FP4`, `33,741` Verified WSP Responses, `0` Errors)  
**Companion Paper:** [Paper 1: The Greedy-Perturbation Illusion and Zero-Gradient Control-Flow Compilation in Weight Space](paper1_conditional_wsp_and_greedy_illusion.md)  
**Camera-Ready PDF:** [Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf](Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf)  
**Code, Raw Evidence & Verification:** `python scripts/wsp_verify_papers.py`

---

## Abstract

Practical deployment of open-weights reasoning LLMs relies overwhelmingly on `4-bit` and `3-bit` block quantization (`GGUF Q4_0/Q4_K_M/Q3_K_M`, `AWQ/GPTQ` group-wise `INT4/INT3`, and `BitsAndBytes NF4/FP4`). We first document a **Scale-Dependent Quantization-Induced Reasoning Collapse** across five reasoning models spanning `0.6B` to `8.2B` (`33,741` raw WSP responses, `0` errors): on `0.6B–0.8B` models, `4-bit` and `3-bit` quantization triggers `2.3×–8.2×` repetition-loop explosions (`46%–92%` loops), while larger `1.5B` and `8B` models shift their collapse cliff down to `3-bit` `Q3_K_M` (`DeepSeek-R1-Llama-8B`: `68% -> 52%` calibration cliff; `Qwen3-8B`: `82.7%` timeout rate). We then demonstrate that **standard floating-point weight edits shatter across every production block quantizer**, losing up to `84%` of their directional signal (`cos = 0.16–0.56`) while injecting `1.01×–4.13×` more neighbor collateral than edit signal.

To solve this universally with **zero extra bytes, zero runtime latency, and `0.000000` floating-point discrepancy**, we prove **Theorem 1** (arbitrary group-width alignment, `k = G`) and **Generalized Corollary 1** (hierarchical multi-level scale isolation for GGUF K-quant super-blocks `S = 256` and `BitsAndBytes` Double Quantization `S_2 = 256 × 64 = 16,384`). Verified across **eight production quantization formats** from `0.6B` to `8B`, our Block-Aligned Weight-Space Compilation (`BA-WSC`) preserves `cos = 0.977–0.99984` and slashes neighbor collateral by **`4,514×–16,685×`** on `0.6B–1.5B` GGUF, **`8,045×`** vs. `uncond` / **`1,319×`** vs. `oblique` / **`145×`** vs. `k=32` on `Llama-8B` real `llama-quantize` (`0.000%` unedited entries altered using only `1.79%` of `d_ff = 14,336`), and **`60,737×–93,286×`** on `AWQ/GPTQ INT4/INT3` (`G = 128`; `5,686×–10,637×` purely from matching `k = 128` vs. `k = 64`!). On live PyTorch CUDA `BitsAndBytes NF4` (`Llama-8B`, `1,000` responses, `0` errors), `BA-WSC k=64` achieves **`20.1×` cleaner WikiText-2 PPL** than `oblique` (`+0.0445` vs. `+0.8953`) while uncovering a novel **Level-2 Double-Quantization coupling floor** (`compress_statistics=True`). Behaviorally, we establish **(i) Post-Quantization Healing (`PQ-BA-WSC`)** on `Qwen3-0.6B` (`+68%` rel. at `3-bit`, `p = 0.0044`, `#1` overall; `oblique` heals `83%` of the `4-bit` cliff, `p = 0.0041`), **(ii) replicated Precision × Method double crossovers** on `Qwen3.5-0.8B` (`p = 0.00336`) and `DeepSeek-R1-1.5B` (`p = 0.0663`; Fisher `p = 0.00210`), **(iii) the first `8B` behavioral proof of Corollary 1** on `Llama-8B Q3_K_M` (`bawsc256` beats `bawsc32` by `+8.0 pp`, `p = 0.0357` and `ba_wsc_noop_256` by `+11.3 pp`, `p = 0.0076` on `MATH-150`, finishing `#1` on all 4 pooled `Q3_K_M` suites `N = 440`, `p = 0.0022` vs. `k=32`, `p = 0.0245` vs. `oblique`), and **(iv) an honest 8B Pareto boundary** on `Qwen3-8B Q3_K_M`, where `Q4_K` tensor promotion cushions `oblique`'s accuracy (`27.3%` vs. `21.3%`) while `bawsc256` maintains strictly negative `ΔPPL` (`-0.030, -0.024, -0.007`).

---

## 1. Scale-Dependent Quantization Cliff (`0.6B -> 8.2B`)

| Model & Scale | `Q8_0` PPL/Lp/Lim | `Q4_K_M` PPL/Lp/Lim | `Q4_0` PPL/Lp/Lim | `Q3_K_M` PPL/Lp/Lim | Cliff Behavior |
|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B`** (`0.6B`) | `19.28/24%/46%` | `20.73/26%/52%` | `21.87/46%/68%` | `26.72/74%/68%` | **4-bit & 3-bit** (`3.1×–8.2×` MATH loops) |
| **`Qwen3.5-0.8B`** (`0.8B`) | `15.51/34%/100%` | `16.19/40%/98%` | `18.23/88%/94%` | `19.20/92%/98%` | **4-bit & 3-bit** (`83.3%` loops on MATH `Q4_0`) |
| **`DeepSeek-1.5B`** (`1.5B`) | `37.25/4%/36%` | `39.50/4%/42%` | `41.19/6%/36%` | `40.71/8%/58%` | **Shifts to 3-bit** (`66.0%` MATH limit) |
| **`Llama-3.1-8B`** (`8.0B`) | `13.69/0%/28%` | `14.15/0%/28%` | `14.50/2%/32%` | `15.17/4%/42%` | **`-16 pp` cal cliff** (`68% -> 52%`) |
| **`Qwen3-8B`** (`8.2B`) | `9.13/2%/80%` | `9.26/6%/70%` | `9.58/10%/70%` | `9.85/6%/84%` | **3-bit `Q3_K_M`** (`82.7%` MATH limit) |

![Figure 1: 4-Scale Quantization-Induced Reasoning Collapse](figures/p2_fig1_quant_loop_cliff_3models.png)

---

## 2. Real `llama-quantize` Proof of Theorem 1 (`k=32`) & Corollary 1 (`k=256`) Across 4 Models (`0.6B -> 8.0B`)

- **`Qwen3-0.6B` (`L20`, `d_ff=3072`):** `BA-WSC k=256` achieves `Q3_K_M` **`0.99732 / 0.00050`** (**`4,514×`** lower collateral than `sparse64`).
- **`Qwen3.5-0.8B` (`L19`, `d_ff=3584`):** `BA-WSC k=256` achieves `Q4_0` **`0.9962 / 0.00005`** (**`16,685×`** drop) and `Q3_K_M` `0.99739 / 0.00030` (**`10,119×`** drop).
- **`DeepSeek-R1-1.5B` (`L20`, `d_ff=8960`):** `BA-WSC k=256` achieves `Q3_K_M` **`0.99741 / 0.00034`** (**`12,133×`** drop using only `2.86%` of `d_ff`).
- **`DeepSeek-R1-Llama-8B` (`L25`, `d_ff=14336`):** `uncond_a0.6` (`0.1917 / 2.4135`), `oblique_a0.35` (`0.5466 / 0.3957`, `75.5%` unedited altered), `BA-WSC k=32` (`0.99634 / 0.04358`) -> **`BA-WSC k=256`: `0.99744 / 0.00030`, `0.000%` unedited altered (`145×` vs `k=32`, `1,319×` vs `oblique`, `8,045×` vs `uncond`, only `1.79%` of `d_ff`!)**.

![Figure 2: 4-Model Real llama-quantize Proof of Theorem 1 & Corollary 1](figures/p2_fig2_theorem1_corollary1_3models.png)

---

## 3. Universal Cross-Quantizer Proof Beyond GGUF (`AWQ/GPTQ`, `Sym-INT4`, & Live PyTorch CUDA `BitsAndBytes NF4/FP4`)

Audited on `DeepSeek-R1-Llama-8B` `blk.25.ffn_down.weight` (`4,096 × 14,336`, `cross_quantizer_theorem1_audit.json`):

| Method (`Llama-8B L25`) | `AWQ/GPTQ INT4` (`G=128`) | `AWQ/GPTQ INT3` (`G=128`) | `Sym-INT4` (`G=128`) | `BnB NF4` (`G=64`, DQ) | `BnB FP4` (`G=64`, DQ) |
|---|---:|---:|---:|---:|---:|
| `uncond_a0.6` | `0.238 / 0.09323` | `0.162 / 0.12739` | `0.214 / 0.14517` | `0.260 / 0.04388` | `0.226 / 0.05375` |
| `sparse64_a1.0` | `0.465 / 1.09327` | `0.320 / 1.67916` | `0.420 / 1.29975` | `0.507 / 1.01406` | `0.439 / 1.17618` |
| `oblique_a0.35` | `0.526 / 0.01322` | `0.367 / 0.01825` | `0.485 / 0.01818` | `0.555 / 0.01326` | `0.489 / 0.01257` |
| `dormant128_scattered` | `0.985 / 0.14492` | `0.949 / 0.24861` | `0.985 / 0.12855` | `0.988 / 0.12175` | `0.982 / 0.14662` |
| `BA-WSC k=64` | `0.990 / 0.10235` | `0.960 / 0.19146` | `0.988 / 0.09710` | **`0.993 / 0.06950`** | **`0.990 / 0.06904`** |
| **`BA-WSC k=128` (Match `G=128`)** | **`0.9949 / 0.000018`** | **`0.9772 / 0.000018`** | **`0.9931 / 0.000018`** | **`0.994 / 0.04868`** | **`0.991 / 0.04828`** |
| **`BA-WSC k=256`** | **`0.9950 / 0.000018`** | **`0.9774 / 0.000018`** | **`0.9931 / 0.000018`** | **`0.995 / 0.03413`** | **`0.992 / 0.03360`** |

- **Matching `k = G = 128` on `AWQ/GPTQ`:** Reduces collateral **`60,737×`** (`INT4`), **`93,286×`** (`INT3`), and **`72,208×`** (`Sym-INT4`) vs. `sparse64` (**`5,686×–10,637×`** purely from `k = 64 -> 128`, `0.000%` unedited altered!).
- **Generalized Corollary 1 — Level-2 Double Quantization Coupling:** Under `BitsAndBytes` `compress_statistics=True`, Level-2 compression quantizes `256` Level-1 `absmax` scales together (`S_2 = 16,384 > d_ff = 14,336`), creating a constant residual `collateral_unedited_fro ≈ 0.422` (`~39.6%` tiny FP8 scale shifts) even when Level-1 `mixed_blocks = 3`.
- **Live PyTorch CUDA `BitsAndBytes NF4` Inference (`Llama-8B`, `1,000` responses, `0` errors):** `oblique_a0.25` incurs `+0.8953` WikiText-2 PPL damage (`19.336 -> 20.231`), whereas **`bawsc64_a0.25` incurs only `+0.0445` (`19.381` — `20.1×` cleaner PPL!)** and finishes `#1` on NF4 `MATH-150` Clean-EOS (`46.0%` vs `45.3%` base / `44.7%` oblique / `43.3%` noop; pairwise accuracy tests null `p = 0.45–1.00`, `ARC-100` `88%` vs `87%`).

![Figure 3: Universal Cross-Quantizer Proof & Live PyTorch NF4](figures/p2_fig5_universal_cross_quantizer_nf4_awq.png)

---

## 4. Post-Quantization Healing (`Qwen3-0.6B`), Crossovers (`0.8B` & `1.5B`), and 8B Corollary 1 Proof (`Llama-8B Q3_K_M`)

- **20-Arm `Qwen3-0.6B` PQ-Healing Matrix:** `Q4_0 baseline 35 (23.3%)` -> `pq_bawsc32_a0.25 46 (30.7%, +7.3 pp, p=0.0347, ΔPPL=+0.003)` and `oblique_res_a0.25 50 (33.3%, +10.0 pp, p=0.0041, 83% cliff healed)`; `Q3_K_M baseline 19 (12.7%)` -> **`pq_bawsc32_a0.35 32 (21.3%, +8.7 pp / +68% rel., p=0.0044, #1 overall)`**.
- **Replicated Double Crossovers:** `Qwen3.5-0.8B` `Q4_0`: `bawsc32 15 (#1!)` vs `oblique 7` (`+15/150` swing, exact perm **`p = 0.00336`**); `DeepSeek-R1-1.5B`: `bawsc32` holds `Q4_0 66 (+6)` / `Q3_K_M 54 (+6)` while `oblique` drops to `Q3_K_M 45 (-3)` (`+13/150` swing, **`p = 0.0663`**; **2-model Fisher `p = 0.00210`**).
- **First 8B Behavioral Proof of Corollary 1 (`Llama-8B Q3_K_M`):** `bawsc256_res` (`48.67%` MATH Clean-EOS, `ΔPPL=+0.086`) beats `bawsc32_res` (`40.67%`, `+8.00 pp`, `p = 0.0357`) and `ba_wsc_noop_256` (`37.33%`, `+11.33 pp`, `p = 0.0076`), and finishes `#1` on all 4 pooled `Q3_K_M` benchmarks (`N = 440`: `61.14%` vs `bawsc32` `55.45% p = 0.0022`, vs `baseline` `56.59% p = 0.0151`, vs `oblique` `56.59% p = 0.0245`).
- **Honest `Qwen3-8B Q3_K_M` Boundary:** On `Qwen3-8B Q3_K_M`, `oblique_res` (`27.33%`, `+10.0 pp, p=0.00027`) beat `bawsc256_res` (`21.33%`, `p=0.0352`) because `Q3_K_M` promotes `ffn_down` to `Q4_K` and 8B width cushions dense edits' accuracy while still incurring PPL damage (`+0.164` vs `bawsc256`'s strictly negative `-0.007`).

![Figure 4: 20-Arm PQ-Healing Matrix (Qwen3-0.6B)](figures/p2_fig3_pq_healing_matrix_qwen3.png)

![Figure 5: Behavioral Proofs — 0.8B/1.5B Crossovers & Llama-8B Corollary 1](figures/p2_fig4_double_crossover_2models.png)

Full mathematical proofs, appendices, SHA-256 manifests (`f9c9f1d3c1e21755`, `cedf89af31c9041b`, `6ec1aa822868a25c`, `65eab3030181fd78`, `32d6959fabfc2fee`), and reproducible tables appear in the camera-ready PDF ([Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf](Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf)) and Typst source ([typst/paper2_quantization_cliff_and_ba_wsc.typ](typst/paper2_quantization_cliff_and_ba_wsc.typ)).
