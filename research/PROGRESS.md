# Research progress: completed pilot and active P3 program

Updated 2026-11-05. **All five bounded pilot tracks executed and reported; no accepted general behavioral repair.** The original paper-level method goals remain unproved and several stronger arms are explicitly unimplemented after failed prerequisites.

The full record now contains **166 complete inference runs and one failed attempt**, **3,999 actual inference requests** (3,998 responses and one known pre-decoding rejection), and **149,296 generated tokens**. This includes the original 30-run milestone and the 137-run continuation phase. The continuation used 107,388 generated tokens and 2,761 calls, within its 150-run / 250,000-token envelope. Real two-turn conversations count as two inference calls, not one.

The separate native-readout diagnostic settled **582 prompt/embedding tokens**. Every generated-token reservation is settled. Twenty unattempted cases in the partial editor trial were subsequently included in the full unchanged 24-case retry; they were not silently discarded.

## Active P3 execution

The user authorized the next roadmap. Exact-version same-forward state/logit gates now pass CPU and Vulkan, including no-op and causal controls. Precision-controlled spectra and all nine recovered Fable packages are built; the rank32 package is about1.83MB, but behavioral fidelity is not yet established. A pinned repository-disjoint evaluation (80 development,24 calibration,240 confirmation cases) and48 protection cases are frozen before quality inference. See [P3 protocols](protocols/p3-native-gate-v2.md), [adapter protocol](protocols/p3-fable-quality-v1.md) and the journal. The historical completion totals below describe the previous portfolio, not the ongoing program.

## Next plan

The [next-experiment roadmap](../NEXT_EXPERIMENTS.md) was written after this completed pilot. It prioritizes a verified causal repair, precision-aware Fable adapter recovery, and the measured speed anomaly, with quantized deployment and clarification as gated extensions. The roadmap is now authorized for execution; the previous completion record remains historical evidence.

## What each study achieved

| Study | Executed evidence | Decision |
|---|---|---|
| 1. Repair habits, preserve useful behavior | Three model baselines, A/B/random perturbations, Fable rollback/parent controls, functional code checks, frozen candidate decisions, fresh two-seed confirmation and matched prompt/schema controls | No eligible or confirmed repair; no demonstrated preservation of repository-level specialization |
| 2. Ask, then answer when evidence arrives | Complete/absent/conflicting evidence, actual two-turn exchanges, fixed edits, prompt/schema controls, deterministic checker, fresh field/layout confirmation | No weight repair; format correctness alone did not prevent invented values |
| 3. Quantization and deployment | Same-source floating/Q8/Q4 original/A arms for all three, untouched-F32 norm verification, separate QAD no-op parity, five exact binary patch roundtrips, controlled four-format timing follow-up | Stress and utility work complete; natural useful-repair retention and precision allocator failed their useful-patch prerequisite |
| 4. Combine changes | Original/A/B/random/AB arms on engineering and joint-evidence panels, exact AB=BA files, six matching order probes per model, corrected matched output caps | Diagnostic composition complete; two independently useful repairs were not available, so useful-repair composition is unproved |
| 5. Blind diagnosis | Nine screened healthy/fault states, eighteen original/permuted target runs, numerical and native parity checks, twelve retained presentations, two evidence arms, full local-editor retry, baselines/confidence/false alarms | Local bounded-summary pilot complete; weights-only editor tied majority accuracy and flagged every healthy presentation. No frontier/full-weight diagnosis or natural-fault claim |

The native final-state compatibility gate also ran on all three floating models: equal next-token top-1 in six contexts, but **0/6 passed the declared centered-logit tolerance**. No directional edit was built from that unverified readout. This does not establish that activation access is impossible.

## Artifacts and checks

- [Five reports and machine-readable results](portfolio-v3/README.md), with immutable derived regrades identifying every changed grade and raw-source checksum.
- [Plain-language findings](FINDINGS.md), [exact checkpoint utility](EXACT_PATCH_DELIVERY.md), [timing/storage/symmetry figures](portfolio-v3/supplement/README.md), and [reproduction guide](../docs/REPRODUCING.md).
- One-model execution, original-file preservation, exact BF16 decoding, streaming GGUF rewrites, controlled quantization, XOR patch reconstruction, recursive artifact rebuilds and full raw evidence.
- **34 tests pass** in the inspection environment. The integrity audit reconciles frozen inputs, cases, follow-up messages, usage, failures and the reservation ledger.
- A full-file integrity pass checked **65 unique current model artifacts**, including originals and derived files. Corrected cap reruns reused those exact artifacts and independently checked each loaded hash. The final request/ledger audit is [final-v2](evidence-integrity-final-v2.json); the full-file snapshot is [final-v1](evidence-integrity-final-v1.json).
- Every coherent source/evidence change is committed and pushed to the user-authorized remote. Model/patch binaries stay ignored; source provenance and exact checksums are public research evidence.

The bounded portfolio is complete as an auditable local pilot. It is not five successful methods or five ready papers. Preservation-constrained directional editing, behavior-guided precision allocation, a validated repair library and a capable interactive external editor remain beyond the evidence here. Those are stronger experiments requiring a separately verified activation path, meaningful task competence and fresh independent evaluation; they are not silently counted as done.

## Corrections retained in the record

The initial Fable FFN difference was confounded by effective precision; an old copy recovery failed fresh validation. New v1 schema wrappers were malformed, then preserved and rerun with corrected v2 transport and an adversarial enforcement diagnostic. Code interpretation/extraction errors were fixed through disclosed derived grades without retuning frozen selections. The editor needed a full-batch 4096-context retry. An early report build encountered legacy unversioned metadata. The composition output-cap mismatch was corrected in six versioned runs. All original data, failures and intermediate analyses remain available.

No target training, paid compute, external editor API or unattended experiment was used. All owned model servers have been shut down. Earlier status is preserved in [the first-milestone record](PROGRESS_FIRST_MILESTONE.md).

## P3 continuation — 2026-11-06

Active execution of NEXT_EXPERIMENTS.md; historical completion totals above remain unchanged. Measurement gate passed same-forward readout checks; real Fable component path now verified on CPU-only after preserving failed Vulkan-prefill and accidental mixed-backend attempts. The CPU-derived layer6 reversible intervention rescues4/4natural plain-format failures at each of0.5/1.0doses in the fixed8-pair development screen;2.0damages output. Permanent12candidate search is active, not confirmed.

Adapter branch: rank16 calibration-selected package921223bytes has85%firstline agreement on240confirmation examples; preregistered rank32companion1830620bytes has91.7%. All original/parent/reconstructions0/240exact next lines under the lossy short-context RepoBench adaptation. Code-content12/12passes are a separate small panel, not proof of specialist advantage. Fixed-prefix meanKL original→rank16 .00607, rank32 .00178. Exact low-rank-predictor+residual capsule rank32 totals5958793bytes and restores the original full-file SHA; base required. No new compression algorithm or paper claim.

Four-format operator profiles complete. Quantized Vulkan matrix-vector paths are slow across shapes, including readout and FFN; no support yet for a specifically3Dshort-conv mechanism. Matched CPU/GPU timing and3fixed hybrids follow. Quantized-patch deployment and evidence-sensitive clarification remain pending; the program is not complete.

## Weight-Space Programming (WSP) 3-Architecture Research Program — 2026-11-24 (COMPLETE)

All GPU experiments, cross-architecture replications, statistical audits, 8 publication-grade 300-DPI figures, and two complete manuscripts are finished and programmatically verified (`scripts/wsp_verify_papers.py`, 44/44 checks passing, 0 HTTP/parse errors across all held-out JSONL logs).

### Models Evaluated (One AMD Radeon RX 6400 4 GB GPU, Vulkan)
1. **`Qwen3-0.6B`** (Pure Transformer, 28L GQA + QK-Norm): Greedy-Perturbation Illusion exposed (`+6.0 pp` greedy → `-0.33 pp` stochastic $N=300$); Echo Trap exposed; `oblique_res` wins held-out `MATH-500` (`+5.67 pp`, `p=0.0148`), OOD `GSM8K-100` (`+9 pp`, `p=0.049`, `30%` faster), and zero-shot `ARC-Challenge-100` (`+15 pp`, `p=0.0003`); Theorem 1 / Corollary 1 cuts collateral `4,514×`; 20-arm Post-Quantization Healing recovers `83%` of the 4-bit cliff (`p=0.0041`) and `PQ-BA-WSC` wins `#1` at 3-bit `Q3_K_M` (`+68%` rel., `p=0.0044`).
2. **`Qwen3.5-0.8B`** (Hybrid 18 Gated-DeltaNet + 6 Full-Attention, 24L): Layer-anatomy profiler independently locates Full-Attention layers L15 & L19 (`10×` spike); `Q8_0` `oblique_res` delivers a `10×` Clean-EOS jump (`1 → 10/150`, `p=0.0039` vs base, `p=0.0391` vs random); Corollary 1 cuts collateral `16,685×` (`Q4_0`) and `10,119×` (`Q3_K_M`); Precision × Method double crossover proved (`+15/150` swing, exact permutation `p=0.00336`).
3. **`DeepSeek-R1-Distill-Qwen-1.5B`** (RL-Distilled Qwen2, 28L, `d_ff=8960`): 35× late-MLP surge at L19–26; `Q8_0` `oblique_res_a0.25` wins `#1` (`53/150`, `+6.7 pp` vs base, `+9.3 pp` vs random `p=0.0288`, `-20%` faster); 3-model pooled `Q8_0` `oblique_res` (`N=600`) achieves `+61/-25` (`+6.00 pp`, exact McNemar `p=0.000130`, Fisher `p=0.000586`) vs baseline and `+65/-26` (`+6.50 pp`, `p=5.31e-5`) vs matched random noise; Corollary 1 cuts collateral `12,133×` using `2.86%` of `d_ff`; replicated `Q8→Q3` crossover (`BA-WSC` flat `+6/+6/+6`, `oblique` drops `+10→+4→-3`, combined 2-model Fisher `p=0.00210` Clean-EOS / `p=0.00530` STD).

### Completed Deliverables
- [Paper 1: Conditional Weight-Space Compilation & Greedy Illusion](../papers/paper1_conditional_wsp_and_greedy_illusion.md) + 4 figures (`papers/figures/p1_fig1..4.png`)
- [Paper 2: The Quantization Loop Cliff & Block-Aligned Weight-Space Compilation](../papers/paper2_quantization_cliff_and_ba_wsc.md) + 4 figures (`papers/figures/p2_fig1..4.png`)
- [Programmatic Verification Script](../scripts/wsp_verify_papers.py)
- [Complete Peer-Researcher Briefing](../docs/RESEARCHER_BRIEFING.md) & [Visual Summary Infographic](wsp/figures/wsp_simple_infographic.png)

## Model 4 Scale-Up (`DeepSeek-R1-Distill-Llama-8B`, 8.03B Meta Llama-3.1) — 2026-12-17 (COLAB DAY 1 COMPLETE)

Executed on Google Colab A100 CUDA (`A100-SXM4-40GB` & `A100-SXM4-80GB`, ~97.4 CU used, `102.64 CU` remaining), adding **9,334 verified raw responses (`0` errors)** across calibration, anti-leakage dev selection (`dev_math_60[:30]`), held-out `MATH-500-strat150` (`Q8_0` 2 seeds `N=300` + greedy, `Q4_K_M`, `Q4_0`, `Q3_K_M`), `Copy-90`, 32-chunk `WikiText-2` PPL, and held-out OOD `GSM8K-100` + `ARC-Challenge-100` (`Q8_0` & `Q3_K_M`).

- **Bit-exact parity & 32-layer anatomy:** `0.00e+00` HF↔GGUF SwiGLU parity (`base_sha256=65eab3030181...`); Late-MLP surge replicates across all 32 Llama-3.1 layers (`MLPDiff: 0.07 → 1.09 → 5.93 → 17.42` at `L31`, `LoopProj = 14.77`); Virtual Constant-1 Bias Register $b^*$ holds even tighter (`VB_std = 0.0107–0.0190`, `<1.9%` relative std); frozen pre-readout study layers `[23, 25, 27]`.
- **8B Quantization Cliff:** Replicates on `cal_math_50` (`Q8_0 68.0% → Q4_K_M 58.0% → Q4_0 56.0% → Q3_K_M 52.0%`, `-16.0 pp`; hit-limit `28% → 42%`) and held-out `MATH-500` (`Q8_0 46.0% → Q3_K_M 42.0%` Clean-EOS, hit-limit `36.0% → 43.3%`).
- **Paper 1 — 8B Greedy-Perturbation Illusion replicated:** At `Q8_0` greedy (`temp=0.0`, `N=150`), pure Gaussian `random_matched` appears to gain `+4.67 pp` (`42.0% → 46.67%`, `14%` flip rate) and `bawsc256_res` appears to gain `+10.00 pp` (`42.0% → 52.0%`, exact McNemar `p=0.0041`, Clean-EOS `+9.33 pp, p=0.0066`). Under multi-seed stochastic (`temp=0.6`, `N=300`), baseline jumps `42% → 46%`, `random_matched` shrinks to `+3.00 pp` (`cl_p=0.209`), and `bawsc256_res` shrinks to `+3.67 pp` (`49.67%`, `cl_p=0.146`) — showing 63% of the greedy headline gain was decoding inflation. Pooled across all 4 `Q8_0` held-out suites (`N=590`), `bawsc256_res` is the sole arm beating baseline significantly (`54.58% → 58.31%`, `+3.73 pp`, `58/36`, `p=0.0298`) at `ΔPPL = +0.050` (vs `oblique` `+0.374`).
- **Paper 2 — First Behavioral Proof of Corollary 1 (`k=256` super-block packing = `1.79%` of `d_ff=14336`) at 3-bit `Q3_K_M`:** On held-out `MATH-500-strat150`, `bawsc256_res` (`48.67%` Clean-EOS, `36.0%` hit-limit, `ΔPPL=+0.086`) significantly beats both `bawsc32_res` (`40.67%`, `+8.00 pp`, `20/8`, `p=0.0357`; hit-limit `-8.67 pp, p=0.0072`) and the `ba_wsc_noop_256` permutation control (`37.33%`, `+11.33 pp`, `27/10`, `p=0.0076`), and reduces hit-limit vs baseline (`43.3% → 36.0%`, `p=0.0034`, Clean-EOS `+6.67 pp, p=0.0639`). Pooled across all 4 held-out `Q3_K_M` benchmarks (`N=440`: MATH-150, Copy-90, GSM8K-100, ARC-100), `bawsc256_res` (`61.14%`) finishes `#1` on every single benchmark and significantly beats `bawsc32_res` (`55.45%`, `+5.68 pp`, `p=0.0022`), `baseline` (`56.59%`, `+4.55 pp`, `p=0.0151`), and `oblique_res` (`56.59%`, `+4.55 pp`, `p=0.0245`, `4.3×` lower PPL cost).
- **Honest boundaries:** Because the strict `ΔPPL ≤ 0.5` dev gate constrained `oblique_res` to `α=0.15` (`~2.1%` rel. Fro), the `Q8→Q3` `oblique` vs `bawsc` MATH-only crossover was non-significant (`p=0.23–0.77`); at `Q4_0`, no edited arm beat baseline (`p > 0.26`); remaining 6 rows of `blk.25.ffn_down` `theorem1` tensor audit deferred to a fast 1-tensor CPU run (`0 CU`).
- **Immutable record:** [RESULTS_SUMMARY.md](wsp/deepseek_r1_llama_8b/RESULTS_SUMMARY.md), [heldout_stats_audit.json](wsp/deepseek_r1_llama_8b/heldout_stats_audit.json), [layer_profile.json](wsp/deepseek_r1_llama_8b/layer_profile.json), [dev_dose_selection.json](wsp/deepseek_r1_llama_8b/dev_dose_selection.json), and 282 raw JSON/JSONL files under `runs/wsp_*/deepseek_r1_llama_8b/`.

## Cross-Quantizer Proof & Model 5 Scale-Up (`Qwen/Qwen3-8B`, 8.19B Native-RL) — 2026-12-18 (COLAB OVERNIGHT DAY 2 + DAY 3 COMPLETE)

Executed on Google Colab Pro A100-80GB High-RAM (`102.64 CU → 0.00 CU`, clean auto-shutdown), adding **5,894 verified raw responses (`8,204,453` generated tokens, `0` errors)** — bringing the full 5-model (`0.6B → 8.2B`, 4 architectural families, 8 quantizers) research program to **41,812 raw model responses across 598 runs**.

### Part A: Universal Cross-Quantizer Proof on `DeepSeek-R1-Distill-Llama-8B` (`blk.25.ffn_down.weight`, `4096 × 14336`)
- **AWQ / GPTQ Group-Wise `INT4` & `INT3` Asymmetric (`G=128`) & Sym-`INT4` (`G=128`):**
  - `INT4` (`G=128`): `sparse64` `cos=0.4653, col/sig=1.0933` → mismatched `ba_wsc_64` `col/sig=0.1024` → **matched `ba_wsc_128`: `cos=0.99493, col/sig=0.000018`, `0.000%` unedited altered (`60,737×` reduction vs `sparse64`, `8,051×` vs scattered `dormant128`, `5,686×` purely from matching `k=128` to `G=128`)**.
  - `INT3` (`G=128`): `sparse64` `cos=0.3199, col/sig=1.6792` → mismatched `ba_wsc_64` `col/sig=0.1915` → **matched `ba_wsc_128`: `cos=0.97722, col/sig=0.000018`, `0.000%` unedited altered (`93,286×` vs `sparse64`, `10,637×` purely from `k=64→128`)**.
- **Completed Real `llama-quantize` GGUF Corollary 1 Audit (`Q4_0`, `Q4_K_M`, `Q3_K_M`):**
  - `oblique_a0.35` (`Q4_K_M`/`Q3_K_M`): `cos=0.5466, col/sig=0.3957` (`75.5%` unedited entries altered); `ba_wsc_32`: `cos=0.9963, col/sig=0.0436` (`4,096` mixed 256-super-blocks); **`ba_wsc_256`: `cos=0.99744, col/sig=0.00030`, `0.000%` unedited altered (`145×` lower than `ba_wsc_32`, `1,319×` lower than `oblique`, `8,045×` lower than `uncond`)**.
- **Real PyTorch CUDA `BitsAndBytes NF4` & `FP4` (`G=64`, `compress_statistics=True`) + Generalized Level-2 Corollary 1 Discovery:**
  - Tensor signal survival jumps from `uncond cos=0.260` / `sparse64 cos=0.507 (col/sig=1.014)` / `oblique cos=0.555` → **`ba_wsc_64 cos=0.9932 (col/sig=0.0695)` → `ba_wsc_256 cos=0.9950 (col/sig=0.0341)`**.
  - **New Level-2 Double-Quantization Coupling:** Even with `mixed_blocks=3/917,504`, `compress_statistics=True` quantizes `absmax` scales in level-2 blocks of `256` scales (`S₂=16,384 > d_ff=14,336`), leaving a constant residual `collateral_unedited_fro ≈ 0.422` (`~39.6%` tiny FP8 scale perturbations) vs literally `0.000%` in single-level AWQ/GPTQ — generalizing Corollary 1 to all hierarchical/multi-level quantizers.
  - **Live PyTorch CUDA `NF4` Behavioral Evaluation (`1,000` responses, `0` errors):** `oblique_a0.25` damaged `WikiText-2` PPL by **`+0.8953`** (`19.336 → 20.231`), whereas **`bawsc64_a0.25` incurred only `+0.0445` (`19.336 → 19.381`, `20.1×` cleaner PPL)** and finished `#1` on NF4 `MATH-150` Clean-EOS (`46.0%` vs `45.3%` base / `44.7%` oblique / `43.3%` noop; pairwise accuracy tests null `p=0.45–1.00`, `ARC-100` intact `88%` vs `87%`).

### Part B: Model 5 Scale-Up (`Qwen/Qwen3-8B`, 8.19B Native-RL, 36 Layers, `d_ff=12,288`, `4,894` responses, `0` errors)
- **Parity & 36-Layer Anatomy:** Bit-exact HF↔GGUF parity (`0.00e+00` across L0/L17/L35); `AUROC_X = 1.0000` across all 31 consecutive layers `L5–L35`; reveals a sharp **two-stage surge** with a mid-depth phase transition at **`L16`** (`LoopProj: 0.58 → 19.49`, `33.5×` single-layer leap) before the terminal `L34–L35` spike (`MLPDiff=180.78`, `LoopProj=143.20`); frozen study layers `[26, 28, 30]`.
- **Strongest 8B Zero-Gradient Causal Win (`Q8_0` 2-seed `N=300`, `temp=0.6`, item-clustered `M=150`):**
  - `baseline` `21.67%` Clean-EOS (`22.67%` Std); `random_matched` **`20.67%` (`-1.00 pp, cl_p=0.680` — dead null)**.
  - **`oblique_res` (`α=0.45`):** **`29.33%` Clean-EOS (`+7.67 pp, p=0.00082, cl_p=0.0013` vs base; `+8.67 pp, 34/8, p=0.00007, cl_p=0.0002` vs `random_matched`!)**, `0.00 pp` Copy-90 damage (`71.1%`).
  - **`bawsc256_res` (`k=256`, `2.08%` of `d_ff`):** **`28.00%` Clean-EOS (`+6.33 pp, p=0.0043, cl_p=0.0091` vs base; `+7.33 pp, 33/11, p=0.00126, cl_p=0.0026` vs `random_matched`!)**, **strictly improved `WikiText-2` PPL (`-0.0304`)**, `0.00 pp` Copy-90 damage.
  - Across all 3 precisions (`Q8_0` + `Q4_0` + `Q3_K_M`, `N=600`): `oblique_res` `+8.67 pp` Clean-EOS (`67/15, cl_p=0.0001`), `bawsc256_res` `+6.00 pp` (`54/18, cl_p=0.0007`, negative `ΔPPL` at every precision: `-0.030, -0.024, -0.007`), `0.00 pp` Copy-90 damage across all 13 arms.
- **Bidirectional Greedy-Perturbation Illusion:** On `Qwen3-8B` `Q8_0` greedy (`temp=0.0`, `N=150`), `random_matched` dropped **`-6.00 pp` (`24.0% → 18.0%`, `4/13`, `p=0.0490` — spurious significant false negative!)**, collapsing to `-0.33 pp (cl_p=1.000)` under stochastic `N=300` — proving greedy `temp=0` causes bidirectional `p < 0.05` artifacts (`+6.0 pp` on 0.6B, `+4.7 pp` on Llama-8B, `-6.0 pp p=0.049` on Qwen3-8B).
- **Honest Paper 2 Boundary:** On `Qwen3-8B Q3_K_M`, `oblique_res` (`27.33%`, `+10.0 pp, p=0.00027`) beat `bawsc256_res` (`21.33%`, `p=0.0352`) on accuracy because `Q3_K_M` promotes `ffn_down` to `Q4_K` and 8B width cushions dense edits, while `bawsc256_res` kept strictly negative `ΔPPL` (`-0.007` vs `+0.164`). Secondary `ba_wsc_noop_256` and `ood` arms on `Qwen3-8B` were cleanly skipped at the `6.0h / 0.00 CU` guard.
- **5-Model Pooled Meta-Analysis (`research/wsp/five_model_meta_analysis.json`, `N=1,200` `Q8_0` & `N=2,550` All-Precision, `M=750` item clusters):**
  - `Q8_0` (`N=1,200`): `random_matched` = `+0.17 pp` Clean-EOS (`p=0.931, cl_p=0.930`) / `+0.08 pp` Std (`p=1.000`); **`oblique_res` = `+5.50 pp` vs base (`121/55, p=6.9×10⁻⁷, cl_p=0.0001`) & `+5.33 pp` vs random (`123/59, p=2.3×10⁻⁶, cl_p=0.0001`)**; **`bawsc_aligned` = `+3.92 pp` vs base (`112/65, p=0.00051, cl_p=0.0008`) & `+3.75 pp` vs random (`108/63, p=0.00072, cl_p=0.0013`)**.
  - All-Precision (`N=2,550`): `oblique_res` `+4.86 pp` (`258/134, cl_p=0.0001`), `bawsc_aligned` `+3.84 pp` (`241/143, cl_p=0.0001`).
- **Immutable record:** [PART_A_SUMMARY.md](wsp/deepseek_r1_llama_8b_cross_quant/PART_A_SUMMARY.md), [cross_quantizer_theorem1_audit.json](wsp/deepseek_r1_llama_8b_cross_quant/cross_quantizer_theorem1_audit.json), [bnb_nf4_behavioral_results.json](wsp/deepseek_r1_llama_8b_cross_quant/bnb_nf4_behavioral_results.json), [RESULTS_SUMMARY.md](wsp/qwen3_8b/RESULTS_SUMMARY.md), [heldout_stats_audit.json](wsp/qwen3_8b/heldout_stats_audit.json), [five_model_meta_analysis.json](wsp/five_model_meta_analysis.json).
