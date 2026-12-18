#import "template.typ": *

#show: paper.with(
  title: "The Quantization Cliff of Weight-Space Programming: Universal Hardware-Aligned Block Embedding and Post-Quantization Healing",
  short-title: "The Quantization Cliff of Weight-Space Programming & Hardware-Aligned BA-WSC",
  author: "Aaryan Kakad",
  affiliation: "Independent Machine Learning Researcher",
  date: "December 2026",
  companion-note: "Companion Paper 2 of 2 (5-Model, 8-Quantizer Edition) — see Paper 1 for the Bidirectional Greedy-Perturbation Illusion, 5-Model Anatomy, and Meta-Analysis.",
  keywords: (
    "Weight-Space Programming",
    "Quantization",
    "GGUF / AWQ / GPTQ / NF4",
    "Double Quantization",
    "SwiGLU Symmetry",
    "Post-Quantization Healing",
  ),
  abstract: [
    Practical deployment of open-weights reasoning LLMs relies overwhelmingly on `4-bit` and `3-bit` block quantization (`GGUF Q4_0`/`Q4_K_M`/`Q3_K_M`, `AWQ`/`GPTQ` group-wise `INT4`/`INT3`, and `BitsAndBytes NF4`/`FP4`). Yet the interaction between *Weight-Space Programming (WSP)* and production quantization remains largely uncharacterized. We first document a *Scale-Dependent Quantization-Induced Reasoning Collapse* across five reasoning models spanning `0.6B` to `8.2B` (`33,741` raw WSP responses, `0` errors): on `0.6B–0.8B` models, `4-bit` and `3-bit` quantization triggers `2.3×–8.2×` repetition-loop explosions (`46%–92%` loops), while larger `1.5B` and `8B` models shift their cliff down to `3-bit` `Q3_K_M` (`DeepSeek-R1-Llama-8B`: `68%` $->$ `52%` calibration cliff; `Qwen3-8B`: `82.7%` timeout rate). We then show that *standard floating-point weight edits shatter across every production block quantizer*: because scattered or diffuse edits share group scales ($G in {32, 64, 128, 256}$) with unedited neighbors, edit cosine similarity collapses to `0.16–0.56` while neighbor collateral reaches `1.01×–4.13×` the edit signal norm.

    To solve this universally with *zero extra bytes, zero runtime latency, and `0.000000` floating-point discrepancy*, we prove *Theorem 1* (arbitrary group-width alignment, $k = G$) and *Generalized Corollary 1* (hierarchical multi-level scale isolation for GGUF K-quant super-blocks $S = 256$ and `BitsAndBytes` Double Quantization $S_2 = 256 times 64 = 16,384$): exploiting exact SwiGLU neuron-permutation symmetry $P$ and positive-homogeneity gauge balancing $eta$, we pack replicated constant-payload dormant neurons into dedicated hardware quantization groups. Verified across *eight production quantization formats* from `0.6B` to `8B` (`blk.25.ffn_down`, `4,096 × 14,336`), our Block-Aligned Weight-Space Compilation (`BA-WSC`) preserves $cos >= 0.977"–"0.99984$ and slashes neighbor collateral by *`4,514×–16,685×`* on `0.6B–1.5B` GGUF, *`8,045×`* vs. `uncond` / *`1,319×`* vs. `oblique` / *`145×`* vs. `k=32` on `Llama-8B` real `llama-quantize` (`0.000%` unedited altered using only `1.79%` of `d_ff`), and *`60,737×–93,286×`* on `AWQ`/`GPTQ` `INT4`/`INT3` (`G=128`; `5,686×–10,637×` purely from matching `k=128` vs. `k=64`!). On live PyTorch CUDA `BitsAndBytes NF4` (`Llama-8B`, `1,000` responses), `BA-WSC k=64` achieves *`20.1×` cleaner WikiText-2 PPL* than `oblique` (`+0.0445` vs. `+0.8953`) while uncovering a novel *Level-2 Double-Quantization coupling floor* (`compress_statistics=True`). Behaviorally, we establish *(i) Post-Quantization Healing (`PQ-BA-WSC`)* on `Qwen3-0.6B` (`+68%` rel. at `3-bit`, $p = 0.0044$, `#1` overall), *(ii) Precision $times$ Method double crossovers* on `Qwen3.5-0.8B` ($p = 0.00336$) and `DeepSeek-R1-1.5B` ($p = 0.0663$, Fisher $p = 0.00210$), *(iii) the first `8B` behavioral proof of Corollary 1* on `Llama-8B` `Q3_K_M` (`bawsc256` beats `bawsc32` by `+8.0 pp`, $p = 0.0357$ and `noop_256` by `+11.3 pp`, $p = 0.0076$ on `MATH-150`, finishing `#1` on all 4 pooled `Q3_K_M` suites `N = 440`, $p = 0.0022$ vs. `k=32`, $p = 0.0245$ vs. `oblique`), and *(iv) an honest 8B Pareto boundary* on `Qwen3-8B Q3_K_M`, where `Q4_K` tensor promotion lets `oblique` lead on accuracy (`27.3%` vs. `21.3%`) while `bawsc256` maintains strictly negative $Delta"PPL"$ (`-0.030, -0.024, -0.007`).
  ],
)

= Introduction <sec:intro>

Deployment of open-weights reasoning LLMs relies overwhelmingly on `4-bit` and `3-bit` block quantization—across edge `GGUF` engines (`Q4_0`, `Q4_K_M`, `Q3_K_M` @gerganov2023), GPU `AWQ`/`GPTQ` (`G=128` @lin2024; @frantar2023), and PyTorch `BitsAndBytes NF4`/`FP4` (`G=64` @dettmers2023). While perplexity benchmarks often report modest losses at `4-bit`, multi-step chain-of-thought (`<think>`) inference exhibits far sharper behavioral cliffs: subtle logit perturbations accumulate autoregressively over thousands of tokens, trapping reasoning models in endless verification or verbatim repetition loops.

Weight-Space Programming (WSP)—compiling zero-gradient behavioral patches directly into frozen MLP weights (companion Paper 1; @steer2edit2026; @takehi2026)—would be ideal for quantized deployments because it adds *zero bytes and zero runtime latency*. Yet a foundational question remained open: *do closed-form weight edits survive production `4-bit` and `3-bit` quantizers across architectures and scales up to `8B`, and can WSP directly heal quantization-induced collapse?*

This paper provides a universal theoretical and empirical answer across *five reasoning models (`0.6B` to `8.2B`, four architectures)* and *eight production quantization formats*, making *five contributions*:
1. *Scale-Dependent Quantization Cliff (`0.6B → 8.2B`, @sec:cliff):* We characterize how `4-bit` and `3-bit` quantization causes `2.3×–8.2×` loop explosions on `0.6B–0.8B` models, shifting down to `3-bit` `Q3_K_M` on `1.5B` and `8B` models (`Llama-8B`: `-16 pp` cal cliff; `Qwen3-8B`: `82.7%` timeouts).
2. *Universal Hardware-Aligned Quantization Theory — Theorem 1 & Generalized Corollary 1 (@sec:theory):* We prove *Theorem 1* for arbitrary group width $G in {32, 64, 128}$ and *Generalized Corollary 1* for hierarchical multi-level quantizers—covering both GGUF K-quant super-blocks ($S = 256$) and `BitsAndBytes` Double Quantization ($S_2 = 256 times 64 = 16,384$).
3. *Universal Verification Across Eight Production Quantizers (@sec:audit–@sec:crossquant):* Real `llama-quantize` (`0.6B → 8B`) confirms `cos = 0.996–0.99984` and `4,514×–16,685×` collateral reduction (`8,045×` on `Llama-8B` with `0.000%` unedited altered). Across five non-GGUF quantizers on `Llama-8B` (`4,096 × 14,336`), matching $k = G = 128$ cuts `AWQ`/`GPTQ` `INT4`/`INT3` collateral by *`60,737×–93,286×`* (`5,686×–10,637×` purely from $k = 64 -> 128$), while live PyTorch CUDA `BitsAndBytes NF4` achieves *`20.1×` cleaner WikiText-2 PPL* (`+0.0445` vs. `+0.8953`) and reveals the Level-2 Double-Quantization residual floor.
4. *Post-Quantization Weight-Space Healing (`PQ-BA-WSC`, @sec:pq):* On a 20-arm held-out `MATH-500` matrix (`Qwen3-0.6B`), compiling directly on dequantized low-bit activations outperforms FP-transfer at both `4-bit` and `3-bit`, winning `#1` overall at `3-bit` `Q3_K_M` (`+8.7 pp` / `+68%` rel., $p = 0.0044$) while `oblique_res` heals `83%` of the `4-bit` cliff ($p = 0.0041$).
5. *Behavioral Proofs of Theorem 1 & Corollary 1 Plus Honest 8B Pareto Boundary (@sec:crossover):* We establish replicated Precision $times$ Method crossovers on `Qwen3.5-0.8B` ($p = 0.00336$) and `DeepSeek-R1-1.5B` (Fisher $p = 0.00210$), deliver the *first `8B` behavioral proof of Corollary 1* on `Llama-8B Q3_K_M` (`bawsc256` beats `bawsc32`, `noop_256`, `baseline`, and `oblique` across `N = 440` pooled held-out items, $p = 0.0022–0.0245$), and transparently map the `Qwen3-8B Q3_K_M` boundary where `Q4_K` tensor promotion cushions `oblique`'s accuracy while `bawsc256` wins strictly on perplexity (`ΔPPL < 0`).

= Background: Block, Group-Wise & Hierarchical Multi-Level Quantization <sec:bg>

Modern production quantizers partition each row $w in bb(R)^(d_"ff")$ of $W_"down" in bb(R)^(d times d_"ff")$ along the inner dimension $d_"ff"$ into contiguous groups of width $G$:
- *Single-Level Flat Group Quantizers:* `GGUF Q8_0`/`Q4_0` ($G = 32$, symmetric `FP16` scale $delta_b$), `AWQ`/`GPTQ` asymmetric `INT4`/`INT3` ($G = 128$, per-group scale $s_g$ and zero-point $z_g$ @lin2024; @frantar2023), and symmetric `INT4` ($G = 128$). Modifying even a single weight $w_j$ inside group $g$ alters $(s_g, z_g)$ and perturbs all $G - 1$ unedited neighbors sharing group $g$.
- *Hierarchical Multi-Level Quantizers:*
  1. *GGUF K-Quant Super-Blocks (`Q4_K_M`, `Q3_K_M`, $S = "QK"_K = 256$):* Sub-blocks of 32 (or 16) share a single `FP16` super-block scale $d_S$ across 256 weights.
  2. *`BitsAndBytes NF4`/`FP4` with Double Quantization (`compress_statistics=True`, @dettmers2023):* Level-1 blocks of $G = 64$ weights have per-block `absmax` scales, which are themselves quantized in *Level-2 super-blocks of `256` scales* ($S_2 = 256 times 64 = 16,384$ weights).

Crucially, *every* scale-sharing level induces a boundary condition: isolated zero-collateral weight editing requires alignment with the widest coupled scale hierarchy.

= Scale-Dependent Quantization-Induced Reasoning Collapse (`0.6B` $->$ `8.2B`) <sec:cliff>

@tab:cliff and @fig:cliff characterize unedited baseline quantization cliffs from `0.6B` to `8.2B` across `cal_math_50` and held-out `MATH-500-strat150` (`temp = 0.6`).

#figure(
  booktable(
    columns: (1.65fr, 1.05fr, 1.05fr, 1.05fr, 1.12fr, 1.72fr),
    align: (left, right, right, right, right, left),
    header: ([Model & Scale], [`Q8_0`\ PPL/Lp/Lim], [`Q4_K_M`\ PPL/Lp/Lim], [`Q4_0`\ PPL/Lp/Lim], [`Q3_K_M`\ PPL/Lp/Lim], [Cliff Threshold & Behavior]),
    font-size: 7.25pt,
    inset: (x: 2.9pt, y: 2.9pt),
    rows: (
      ([*`Qwen3-0.6B`* (`0.6B`)], [`19.28/24%/46%`], [`20.73/26%/52%`], [`21.87/`*`46%`*`/68%`], [`26.72/`*`74%`*`/68%`], [*4-bit & 3-bit* (`3.1×–8.2×` MATH loops)]),
      ([*`Qwen3.5-0.8B`* (`0.8B`)], [`15.51/34%/100%`], [`16.19/40%/98%`], [`18.23/`*`88%`*`/94%`], [`19.20/`*`92%`*`/98%`], [*4-bit & 3-bit* (`83.3%` loops on MATH)]),
      ([*`DeepSeek-1.5B`* (`1.5B`)], [`37.25/4%/36%`], [`39.50/4%/42%`], [`41.19/6%/36%`], [`40.71/8%/`*`58%`*], [*Shifts to 3-bit* (`66.0%` MATH limit)]),
      ([*`Llama-3.1-8B`* (`8.0B`)], [`13.69/0%/28%`], [`14.15/0%/28%`], [`14.50/2%/32%`], [`15.17/4%/`*`42%`*], [*`-16pp` cal cliff* (`68%→52%`; `43.3%` MATH lim)]),
      ([*`Qwen3-8B`* (`8.2B`)], [`9.13/2%/80%`], [`9.26/6%/70%`], [`9.58/10%/70%`], [`9.85/6%/`*`84%`*], [*3-bit `Q3_K_M`* (`82.7%` MATH lim, `17.3%` EOS)]),
    ),
  ),
  caption: [Scale-dependent quantization-induced reasoning collapse across all five models (`0.6B → 8.2B`, `cal_math_50` + held-out `MATH-500` summary). `Lp` = repetition loop rate; `Lim` = 2048-token cutoff rate.],
) <tab:cliff>

#figure(
  image("../figures/p2_fig1_quant_loop_cliff_3models.png", width: 100%),
  caption: [Quantization-induced reasoning collapse from `0.6B` to `8.0B` (`cal_math_50`, four architectures). Smaller `0.6B–0.8B` models experience immediate loop explosions at `4-bit`, whereas `1.5B` and `8.0B` (`Llama-3.1-8B`: `68% → 52%`, `-16 pp`) shift severe control-flow degradation down to `3-bit` `Q3_K_M`.],
) <fig:cliff>

= Universal Quantization Geometry of Weight-Space Programming <sec:theory>

== Metrics for Edit Quantization Survival <sec:metrics>

Let $W$ be an unedited floating-point tensor, $W' = W + Delta W_"FP"$ the edited tensor, and $Q(dot)$ any real block/group quantizer followed by exact dequantization. Define the realized quantized edit $Delta W_Q = Q(W') - Q(W)$. On the edited support mask $M = bb(I)[Delta W_"FP" != 0]$ and its unedited complement $M^c$, decompose $Delta W_Q = Delta W_Q^"sig" + Delta W_Q^"col"$ and measure:
1. *Full Edit Cosine Similarity:* $cos_"full" = chevron.l Delta W_Q, Delta W_"FP" chevron.r \/ (norm(Delta W_Q)_F norm(Delta W_"FP")_F)$.
2. *Collateral-to-Signal Norm Ratio:* $rho_"col" = norm(Delta W_Q^"col")_F \/ norm(Delta W_Q^"sig")_F$, plus the exact fraction of unedited entries modified (`collateral_unedited_changed_frac`).

For permutation-aligned `BA-WSC`, we evaluate $Q(W'_"BA") - Q(W_"noop")$ against the exact permuted no-op so permutation re-binning is separated cleanly from edit quantization distortion (and benchmark `ba_wsc_noop` directly in @sec:pq, @sec:crossquant, and @sec:crossover).

== Theorem 1: Universal Group-Aligned Constant-Payload Embedding ($k = G$) <sec:thm1>

#theorem(1, title: "Zero-Collateral Exact-Code Group-Aligned Embedding")[
  Consider a SwiGLU MLP layer $"MLP"(x) = W_"down" ("SiLU"(W_"gate" x) dot.o (W_"up" x))$ with $W_"down" in bb(R)^(d times d_"ff")$ quantized row-wise by any single-level block/group quantizer $Q_G$ of group width $G$ (e.g., $G = 32$ in `GGUF Q4_0`/`Q8_0`, $G = 64$ in `BitsAndBytes NF4`/`FP4`, $G = 128$ in `AWQ`/`GPTQ INT4`/`INT3` and `Sym-INT4`) with per-group scale (and optional zero-point). Let $cal(S) subset {0, dots, d_"ff" - 1}$ be any set of $|cal(S)| = G$ dormant neuron indices, and let $P in {0, 1}^(d_"ff" times d_"ff")$ be a permutation mapping $cal(S)$ to contiguous group $0 = {0, dots, G - 1}$. Form $tilde(W)_"down" = W_"down" P$, $tilde(W)_"gate" = P^top W_"gate"$, $tilde(W)_"up" = P^top W_"up"$, and compile a replicated rank-1 constant payload across group $0$:
  $ tilde(W)'_"gate" [j, :] = g^top, quad tilde(W)'_"up" [j, :] = eta u_"up"^top, quad tilde(W)'_"down" [:, j] = 1 / (G eta) v quad forall j in {0, dots, G - 1}, $
  with gauge factor $eta > 0$ balancing $max abs(tilde(W)'_"up" [0:G, :])$ and $max abs(tilde(W)'_"down" [:, 0:G])$. Then:
  1. *Exact Floating-Point Functional Symmetry:* Before editing $cal(S)$, the permutation $P$ changes $"MLP"(x)$ by identically $0$ for all $x in bb(R)^d$ and adds $0$ parameters and $0$ runtime ops.
  2. *Zero Mixed Groups & Zero Neighbor Collateral:* Every group $g >= 1$ of every row $i$ of $tilde(W)'_"down"$ is bit-identical to $tilde(W)_"down"$, so $N_"mixed" = 0$, `collateral_unedited_changed_frac = 0.000%`, and $Delta W_Q^"col" equiv 0$ across all unedited columns $j >= G$.
  3. *Exact Extreme-Code Quantization:* Inside group $g = 0$ of row $i$, all $G$ entries equal the constant $c_i = v_i / (G eta)$, quantizing identically to the exact extreme quantization code ($plus.minus q_max$ for symmetric grids, exact constant endpoint for asymmetric/non-uniform grids) with zero intra-group rounding error, bounded solely by scale storage precision (`FP16`: relative error $<= 2^(-11) approx 4.88 times 10^(-4)$).
]

#proof-box[
  *(1)* Elementwise $"SiLU"(dot)$ and $dot.o$ commute with permutation $P^top$: $W_"down" P ("SiLU"(P^top W_"gate" x) dot.o P^top W_"up" x) = "MLP"(x)$.
  *(2)* Because $Q_G$ quantizes disjoint contiguous segments $lr([g G, (g + 1) G))$ independently and $tilde(W)'_"down" [:, g G : (g + 1) G] = tilde(W)_"down" [:, g G : (g + 1) G]$ for all $g >= 1$, every unedited group's scale, zero-point, and quantized codes are bit-identical between $Q_G (tilde(W)'_"down")$ and $Q_G (tilde(W)_"down")$.
  *(3)* For $g = 0$, all $G$ weights share identical value $c_i$, so $max_j abs(tilde(W)'_"down"[i,j]) = abs(c_i)$ (symmetric/NF4) or $min_j = max_j = c_i$ (asymmetric AWQ/GPTQ). Thus every weight maps identically to the exact boundary code with zero intra-group quantization noise, leaving only the scale representation error. Positive homogeneity of SwiGLU's linear `up` branch guarantees $eta$ invariance while matching dynamic ranges.
]

== Generalized Corollary 1: Hierarchical Multi-Level Scale Isolation <sec:cor1>

#corollary(1, title: "Multi-Level Scale Coupling in K-Quants & Double Quantization")[
  Suppose a quantizer applies a *Level-2 scale hierarchy* grouping $M$ Level-1 blocks of width $G$ into a super-block of width $S = M G$:
  1. *GGUF K-Quants (`Q4_K_M`, `Q3_K_M`, $S = "QK"_K = 256$):* Aligning only $k = 32$ leaves sub-block $0$ sharing super-block scale $d_S$ with unedited sub-blocks $1"–"7$ ($rho_"col" approx 0.01"–"0.08$). Extending $P$ to $|cal(S)| = 256$ isolates super-block $S = 0$ completely, driving `collateral_unedited_changed_frac` $->$ `0.000%` and $rho_"col" -> O(10^(-4))$ while consuming only *`1.79%`* of `Llama-8B`'s $d_"ff" = 14,336$ (`2.08%` of `Qwen3-8B`'s `12,288`, `2.86%` of `DeepSeek-1.5B`'s `8,960`).
  2. *`BitsAndBytes` Double Quantization (`compress_statistics=True`, $S_2 = 256 times 64 = 16,384$):* When $S_2 > d_"ff"$ (e.g., `16,384 > 14,336` on `Llama-8B`), editing even 1 Level-1 block per row touches *every* Level-2 `absmax` super-block, leaking a bounded, constant-Frobenius Level-2 `FP8` scale residual across unedited blocks even when Level-1 $N_"mixed" approx 0$ (`collateral_unedited_fro ≈ 0.422`), whereas scaling packing width $k = 64 -> 128 -> 256$ monotonically halves the relative collateral-to-signal ratio ($0.0695 -> 0.0487 -> 0.0341$) and disabling double quantization restores exact $0.000\%$ Level-1 isolation.
]

= Empirical Verification on Real `llama-quantize` (`0.6B` $->$ `8.0B`) <sec:audit>

We verified Theorem 1 ($k = 32$) and Corollary 1 ($k = 256$) directly on real `llama-quantize` binaries across *four models spanning `0.6B` to `8.03B`* (`Qwen3-0.6B` L20, `Qwen3.5-0.8B` L19, `DeepSeek-R1-1.5B` L20, and `DeepSeek-R1-Llama-8B` L25 `4,096 × 14,336`, @tab:audit, @fig:thm1). On `Llama-8B`, `oblique_a0.35` alters *`75.5%` of all unedited weights* under `Q4_K_M`/`Q3_K_M` (`cos = 0.5466, col/sig = 0.3957`); `BA-WSC k=256` achieves *`cos = 0.99744, col/sig = 0.00030, 0.000%` unedited entries altered*—reducing collateral *`145×`* vs. `k=32`, *`1,319×`* vs. `oblique`, and *`8,045×`* vs. `uncond` using only `1.79%` of FFN neurons!

#figure(
  booktable(
    columns: (1.42fr, 1.44fr, 1.14fr, 1.16fr, 1.16fr, 1.68fr),
    align: (left, left, right, right, right, right),
    header: ([Model (Layer, $d_"ff"$)], [Method], [`Q4_0` cos / col], [`Q4_K_M` cos / col], [`Q3_K_M` cos / col], [Peak Collateral Drop]),
    font-size: 7.05pt,
    inset: (x: 2.7pt, y: 2.45pt),
    row-fills: ("5": callout-blue-bg, "6": win-bg, "10": callout-blue-bg, "11": win-bg, "15": callout-blue-bg, "16": win-bg, "19": callout-blue-bg, "20": win-bg),
    rows: (
      ([*Qwen3-0.6B*\ (L20, `3072`)], [`uncond_a0.6`], [`0.386 / 0.47296`], [`0.754 / 0.27529`], [`0.332 / 0.95781`], [—]),
      ([], [`sparse64_a1.0`], [`0.640 / 0.63272`], [`0.916 / 0.35082`], [`0.379 / 2.25724`], [`1×` (ref)]),
      ([], [`oblique_a0.35`], [`0.772 / 0.11012`], [`0.978 / 0.04430`], [`0.784 / 0.16088`], [`14×`]),
      ([], [`dormant32_scat`], [`0.988 / 0.11608`], [`0.999 / 0.03872`], [`0.950 / 0.31281`], [`7×`]),
      ([], [*`BA-WSC k=32`*], [*`0.9959 / 0.00063`*], [*`0.9997 / 0.01453`*], [*`0.9942 / 0.07877`*], [*`1,004×`* (`Q4_0`)]),
      ([], [*`BA-WSC k=256`*], [*`0.9961 / 0.00031`*], [*`0.99983 / 0.00011`*], [*`0.99732 / 0.00050`*], [*`4,514×`* (`Q3_K_M`)]),
      ([*Qwen3.5-0.8B*\ (L19, `3584`)], [`sparse64_a1.0`], [`0.548 / 0.83424`], [`0.293 / 3.03570`], [`0.293 / 3.03570`], [`1×` (ref)]),
      ([], [`oblique_a0.25`], [`0.544 / 0.26070`], [`0.526 / 0.42700`], [`0.526 / 0.42700`], [`7×`]),
      ([], [`dormant32_scat`], [`0.991 / 0.09220`], [`0.938 / 0.35170`], [`0.938 / 0.35170`], [`9×`]),
      ([], [*`BA-WSC k=32`*], [*`0.9961 / 0.00013`*], [*`0.9955 / 0.05881`*], [*`0.9955 / 0.05881`*], [*`6,417×`* (`Q4_0`)]),
      ([], [*`BA-WSC k=256`*], [*`0.9962 / 0.00005`*], [*`0.99739 / 0.00030`*], [*`0.99739 / 0.00030`*], [*`16,685×`* (`Q4_0`) / *`10,119×`*]),
      ([*DeepSeek-1.5B*\ (L20, `8960`)], [`sparse64_a1.0`], [`0.511 / 0.84142`], [`0.798 / 0.62476`], [`0.226 / 4.12538`], [`1×` (ref)]),
      ([], [`oblique_a0.25`], [`0.461 / 0.40406`], [`0.828 / 0.22321`], [`0.406 / 0.78398`], [`5×`]),
      ([], [`dormant32_scat`], [`0.990 / 0.09639`], [`0.999 / 0.03788`], [`0.935 / 0.36143`], [`11×`]),
      ([], [*`BA-WSC k=32`*], [*`0.9961 / 0.00115`*], [*`0.99979 / 0.00834`*], [*`0.99618 / 0.04540`*], [*`732×`* (`Q4_0`)]),
      ([], [*`BA-WSC k=256`*], [*`0.99625 / 0.00014`*], [*`0.99984 / 0.00007`*], [*`0.99741 / 0.00034`*], [*`12,133×`* (`2.86%` $d_"ff"$)]),
      ([*Llama-3.1-8B*\ (L25, `14336`)], [`uncond_a0.6`], [`0.267 / 0.92879`], [`0.192 / 2.41345`], [`0.192 / 2.41345`], [`1×` (ref)]),
      ([], [`oblique_a0.35`], [`0.566 / 0.24093`], [`0.547 / 0.39566`], [`0.547 / 0.39566`], [`6×` (`75.5%` uned. chg)]),
      ([], [*`BA-WSC k=32`*], [*`0.99625 / 0.00020`*], [*`0.99634 / 0.04358`*], [*`0.99634 / 0.04358`*], [*`4,644×`* (`Q4_0`)]),
      ([], [*`BA-WSC k=256`*], [*`0.99629 / 0.00019`*], [*`0.99744 / 0.00030`*], [*`0.99744 / 0.00030`*], [*`8,045×`* (unc) / *`1,319×`* (obl)]),
    ),
  ),
  caption: [Real `llama-quantize` verification of Theorem 1 ($k = 32$) and Corollary 1 ($k = 256$) across four models (`0.6B → 8.0B`). Note: on `Llama-8B`, `llama-quantize` maps `blk.25.ffn_down` to `Q4_K` inside both `Q4_K_M` and `Q3_K_M`, where `BA-WSC k=256` achieves `0.000%` unedited entries altered and `145×` lower collateral than `k=32`.],
) <tab:audit>

#figure(
  image("../figures/p2_fig2_theorem1_corollary1_3models.png", width: 100%),
  caption: [Full $Delta W$ cosine similarity (top) and log-scale collateral-to-signal ratio $rho_"col"$ (bottom) on real `llama-quantize` outputs across all four models (`0.6B → 8.0B`). Corollary 1 ($k = 256$) maintains $cos >= 0.996$ and $rho_"col" = O(10^(-4))$ at `3-bit` `Q3_K_M` across every family.],
) <fig:thm1>

#pagebreak()
= Universal Cross-Quantizer Proof Beyond GGUF: `AWQ`/`GPTQ` & Live PyTorch `BitsAndBytes NF4`/`FP4` <sec:crossquant>

To prove that Theorem 1 and Generalized Corollary 1 are *not* `llama.cpp`-specific artifacts, we audited *five production non-GGUF quantizers* directly on `DeepSeek-R1-Distill-Llama-8B` `blk.25.ffn_down.weight` (`4,096 × 14,336` = `58.72M` weights, @tab:crossq, @fig:crossquant\(a)), and ran *end-to-end live PyTorch CUDA `BitsAndBytes NF4` inference* (`1,000` raw responses + 32-chunk `WikiText-2` PPL, `0` errors, @fig:crossquant\(b)).

#figure(
  booktable(
    columns: (1.58fr, 1.32fr, 1.32fr, 1.25fr, 1.28fr, 1.25fr),
    align: (left, right, right, right, right, right),
    header: ([Method (`Llama-8B L25`)], [`AWQ/GPTQ INT4`\ (`G=128`) cos / col], [`AWQ/GPTQ INT3`\ (`G=128`) cos / col], [`Sym-INT4`\ (`G=128`) cos / col], [`BnB NF4` (`G=64`)\ (Double-Q) cos / col], [`BnB FP4` (`G=64`)\ (Double-Q) cos / col]),
    font-size: 6.95pt,
    inset: (x: 2.5pt, y: 2.6pt),
    row-fills: ("5": callout-blue-bg, "7": win-bg, "8": win-bg),
    rows: (
      ([`uncond_a0.6`], [`0.238 / 0.09323`], [`0.162 / 0.12739`], [`0.214 / 0.14517`], [`0.260 / 0.04388`], [`0.226 / 0.05375`]),
      ([`sparse64_a1.0`], [`0.465 / 1.09327`], [`0.320 / 1.67916`], [`0.420 / 1.29975`], [`0.507 / 1.01406`], [`0.439 / 1.17618`]),
      ([`oblique_a0.35`], [`0.526 / 0.01322`], [`0.367 / 0.01825`], [`0.485 / 0.01818`], [`0.555 / 0.01326`], [`0.489 / 0.01257`]),
      ([`dormant128_scat`], [`0.985 / 0.14492`], [`0.949 / 0.24861`], [`0.985 / 0.12855`], [`0.988 / 0.12175`], [`0.982 / 0.14662`]),
      ([`BA-WSC k=64` (mismatch `G=128`)], [`0.990 / 0.10235`], [`0.960 / 0.19146`], [`0.988 / 0.09710`], [*`0.993 / 0.06950`*], [*`0.990 / 0.06904`*]),
      ([`BA-WSC k=32`], [`0.987 / 0.12082`], [`0.955 / 0.21110`], [`0.987 / 0.10732`], [`0.991 / 0.09585`], [`0.986 / 0.11346`]),
      ([*`BA-WSC k=128` (Match `G=128`!)*], [*`0.9949 / 0.000018`*], [*`0.9772 / 0.000018`*], [*`0.9931 / 0.000018`*], [*`0.994 / 0.04868`*], [*`0.991 / 0.04828`*]),
      ([*`BA-WSC k=256`*], [*`0.9950 / 0.000018`*], [*`0.9774 / 0.000018`*], [*`0.9931 / 0.000018`*], [*`0.995 / 0.03413`*], [*`0.992 / 0.03360`*]),
    ),
  ),
  caption: [Universal Theorem 1 verification across five non-GGUF production quantizers on `DeepSeek-R1-Llama-8B` `blk.25.ffn_down.weight` (`4,096 × 14,336`; `cross_quantizer_theorem1_audit.json`). Matching $k = G = 128$ yields `0.000%` unedited entries altered and a *`60,737×` (`INT4`) / `93,286×` (`INT3`) / `72,208×` (`Sym-INT4`)* collateral drop vs. `sparse64` (`5,686×–10,637×` purely from matching `k=128` vs. `k=64`!). Under `BitsAndBytes` Double Quantization (`compress_statistics=True`), Level-2 `FP8` scale coupling leaves a constant residual `‖ΔW_col‖_F ≈ 0.422` whose relative ratio halves monotonically from `k=64` to `k=256`.],
) <tab:crossq>

*Live PyTorch CUDA `BitsAndBytes NF4` Behavioral Audit (`Llama-8B`, `layers = [23, 25, 27]`, `blocksize = 64`, `compress_statistics = True`, `1,000` raw responses, `0` errors):*
- *Perplexity Preservation (`20.1×` Win):* Unedited NF4 baseline `WikiText-2` 32-chunk PPL = `19.3360`. Diffuse `oblique_a0.25` degrades PPL by *`+0.8953`* (`20.2313`), whereas block-aligned *`bawsc64_a0.25` moves PPL by only `+0.0445` (`19.3805` — `20.1×` cleaner!)* (`ba_wsc_noop_64`: `19.3585`, `+0.0225`).
- *Held-Out Accuracy (Honest Reporting):* `bawsc64_a0.25` ranks `#1` on NF4 `MATH-150` Clean-EOS (`46.0%` vs. `45.3%` baseline, `44.7%` oblique, `43.3%` `ba_wsc_noop_64`) with `ARC-100` preserved (`88.0%` vs. `87.0%` baseline), while all pairwise NF4 accuracy McNemar tests on `N = 150` are non-significant (`p = 0.45–1.00`). Thus the decisive live PyTorch NF4 win is *`cos = 0.993–0.995` signal survival and `20.1×` cleaner perplexity preservation*.

#figure(
  image("../figures/p2_fig5_universal_cross_quantizer_nf4_awq.png", width: 100%),
  caption: [*(a)* Universal Theorem 1 across five non-GGUF quantizers on `Llama-8B` (`4,096 × 14,336`): matching $k = G = 128$ cuts `AWQ`/`GPTQ` collateral by `60,737×–93,286×` (`0.000%` unedited altered), while `BitsAndBytes` Double Quantization (`S_2 = 16,384`) reveals Generalized Corollary 1's Level-2 residual floor. *(b)* Live PyTorch CUDA `BitsAndBytes NF4` end-to-end inference (`1,000` responses, `0` errors): `BA-WSC k=64` delivers `20.1×` cleaner `WikiText-2` PPL (`+0.0445` vs. `+0.8953`) and `#1` `MATH-150` Clean-EOS.],
) <fig:crossquant>

#pagebreak()
= Post-Quantization Weight-Space Healing (`PQ-BA-WSC`): 20-Arm Study <sec:pq>

Even when a floating-point edit survives quantization geometrically, quantization shifts the activation manifold and induces new quantization-specific repetition loops (`3.1×` at `Q4_0`, `8.2×` at `Q3_K_M`). *Post-Quantization Weight-Space Healing (`PQ-BA-WSC` / `PQ-Oblique`)* (Algorithm 1) traces exact dequantized low-bit tensors $Q(W)$ on rollouts generated by $M_Q$ itself to heal its native quantization loops.

#algorithm-box(1, "Post-Quantization Weight-Space Healing (PQ-BA-WSC)")[
  *Input:* Target low-bit quantized checkpoint $M_Q$; calibration splits; hardware-matched block width $k in {32, 64, 128, 256}$. \
  *1. Exact Low-Bit Dequantization:* Load exact dequantized tensors $Q(W)$ from $M_Q$ into PyTorch (`src/wsp/pq_loader.py`). \
  *2. Native Quantized Tracing:* Collect calibration rollouts *from $M_Q$ itself* to capture its native quantization-induced loops $cal(P)_Q$ and clean closures $cal(R)_Q$. \
  *3. Hardware-Aligned Compilation:* Solve Virtual Bias $b^*_Q$, detector $u_Q$, and resolution vector $v_("resolve", Q)$; permute $k$ dormant neurons to $lr([0, k))$ and compile `BA-WSC` onto $Q(W)$. \
  *4. Re-Quantize:* Write patched tensor and re-quantize (`0` extra bytes, `0` runtime ops).
]

@tab:pq and @fig:pq summarize our complete *20-arm held-out `MATH-500-strat150` + `Copy-90` + 32-chunk PPL matrix* on `Qwen3-0.6B` (`temp = 0.6`, Seed 42; unedited `Q8_0` ref: `PPL = 19.280`, `Clean-EOS = 53/150` [`35.3%`], `Loops = 9`). `oblique_res_a0.25` heals *`83%` of the `4-bit` cliff* (`+10.0 pp`, $p = 0.0041$), while `PQ-BA-WSC` systematically beats FP-transfer at *both* `4-bit` (`46` vs. `41/150`, $Delta"PPL" = +0.003$) and *`3-bit` (`32/150 = +68%` rel., $p = 0.0044$, `#1` overall, $19times$ less PPL cost than `uncond_a0.8`)*, with both `ba_wsc_noop` ($p >= 0.607$) and `random_matched` ($p >= 0.664$) cleanly null.

#figure(
  booktable(
    columns: (2.15fr, 1.05fr, 0.42fr, 1.15fr, 1.18fr, 0.44fr, 0.48fr, 0.56fr, 1.08fr),
    align: (left, right, right, right, right, right, right, right, right),
    header: ([Precision & Arm (`Qwen3-0.6B`)], [PPL ($Delta$PPL)], [STD], [Clean-EOS (/150)], [`p` vs Base], [Lim], [Lp], [`Copy`], [$Delta W$ cos / col]),
    font-size: 7.0pt,
    inset: (x: 2.5pt, y: 2.45pt),
    row-fills: ("8": win-bg, "9": win-bg, "13": warn-bg, "17": callout-blue-bg, "18": callout-blue-bg, "19": win-bg),
    rows: (
      ([*`Q4_0` `baseline`* (`-12.0pp` cliff)], [`21.866 (0.000)`], [`36`], [`35 (23.3%)`], [—], [`114`], [`28`], [`65/90`], [—]),
      ([`Q4_0` `ba_wsc_noop` (Perm ctrl)], [`21.870 (+0.004)`], [`33`], [`32 (21.3%)`], [`0.607`], [`116`], [`25`], [`64/90`], [—]),
      ([`Q4_0` `random_matched` (Noise)], [`21.785 (-0.081)`], [`34`], [`32 (21.3%)`], [`0.664`], [`118`], [`23`], [`66/90`], [`0.582 / 0.1474`]),
      ([`Q4_0` `uncond_a0.8` (Prior WSP)], [`22.805 (+0.939)`], [`38`], [`38 (25.3%)`], [`0.581`], [`110`], [`25`], [`65/90`], [`0.443 / 0.3702`]),
      ([`Q4_0` `bawsc32_res_a0.25` (FP→Q4)], [`21.847 (-0.019)`], [`43`], [`41 (27.3%)`], [`0.263`], [`102`], [`42`], [`64/90`], [`0.9959 / 0.00063`]),
      ([`Q4_0` `dormant32_res_a0.25` (Scat.)], [`21.848 (-0.018)`], [`45`], [`44 (29.3%)`], [`0.078`], [`102`], [`53`], [`65/90`], [`0.9884 / 0.1163`]),
      ([`Q4_0` `pq_oblique_a0.25`], [`21.838 (-0.028)`], [`48`], [`40 (26.7%)`], [`0.332`], [`108`], [`38`], [`64/90`], [`0.668 / 0.1735`]),
      ([*`Q4_0` `pq_bawsc32_a0.25`* (PQ)], [*`21.869 (+0.003)`*], [`47`], [*`46 (30.7%, +7.3pp)`*], [*`0.0347`* (`.0125` R)], [`100`], [`36`], [`64/90`], [*`0.9960 / 0.00036`*]),
      ([*`Q4_0` `oblique_res_a0.25`* (\#1)], [`22.034 (+0.168)`], [*`53`*], [*`50 (33.3%, +10.0pp)`*], [*`0.0041`* (`.0005` R)], [*`98`*], [`41`], [`64/90`], [`0.691 / 0.1563`]),
      ([*`Q3_K_M` `baseline`* (`-22.7pp` cliff)], [`26.723 (0.000)`], [`24`], [`19 (12.7%)`], [—], [`115`], [`74`], [`39/90`], [—]),
      ([`Q3_K_M` `ba_wsc_noop` (Perm ctrl)], [`26.792 (+0.069)`], [`22`], [`20 (13.3%)`], [`1.000`], [`122`], [`84`], [`42/90`], [—]),
      ([`Q3_K_M` `random_matched` (Noise)], [`26.775 (+0.052)`], [`26`], [`21 (14.0%)`], [`0.815`], [`119`], [`81`], [`39/90`], [`0.625 / 0.1700`]),
      ([`Q3_K_M` `uncond_a0.8` (Prior WSP)], [*`28.924 (+2.202)`*], [`27`], [`27 (18.0%)`], [`0.096`], [`93`], [`68`], [`41/90`], [`0.401 / 0.6904`]),
      ([`Q3_K_M` `bawsc32_res_a0.25` (FP→Q3)], [`26.807 (+0.084)`], [`27`], [`26 (17.3%)`], [`0.167`], [`97`], [`79`], [`40/90`], [`0.9941 / 0.0788`]),
      ([`Q3_K_M` `oblique_res_a0.25` (FP→Q3)], [`27.117 (+0.394)`], [`32`], [`29 (19.3%)`], [`0.0525`], [`84`], [`71`], [`40/90`], [`0.688 / 0.2441`]),
      ([`Q3_K_M` `dormant32_res_a0.25` (Scat.)], [`26.714 (-0.009)`], [`32`], [`31 (20.7%)`], [`0.0227`], [`79`], [`64`], [`40/90`], [`0.950 / 0.3127`]),
      ([*`Q3_K_M` `pq_oblique_a0.25`*], [`26.765 (+0.043)`], [`32`], [`30 (20.0%, +7.3pp)`], [*`0.0266`*], [`85`], [*`53 (-28%)`*], [`39/90`], [`0.566 / 0.4114`]),
      ([*`Q3_K_M` `pq_bawsc32_a0.25`*], [`26.834 (+0.112)`], [`30`], [`30 (20.0%, +7.3pp)`], [*`0.0347`*], [`87`], [`63`], [`41/90`], [*`0.9941 / 0.0789`*]),
      ([*`Q3_K_M` `pq_bawsc32_a0.35`* (\#1!)], [*`26.839 (+0.116)`*], [*`34`*], [*`32 (21.3%, +8.7pp)`*], [*`0.0044`* (`.0266` R)], [*`82`*], [`60`], [`40/90`], [*`0.9941 / 0.0788`*]),
    ),
  ),
  caption: [Complete 20-arm held-out `MATH-500-strat150` + `Copy-90` + 32-chunk PPL healing matrix on `Qwen3-0.6B` (`temp = 0.6`, Seed 42; 19 quantized arms + `Q8_0` ref `53/150`). `R` = exact McNemar $p$ vs. `random_matched`.],
) <tab:pq>

#figure(
  image("../figures/p2_fig3_pq_healing_matrix_qwen3.png", width: 100%),
  caption: [Complete `Q4_0` and `Q3_K_M` held-out `MATH-500-strat150` healing results on `Qwen3-0.6B` (`temp = 0.6`). `PQ-BA-WSC` beats FP-transfer at both precisions and ranks `#1` overall at `3-bit` `Q3_K_M` ($p = 0.0044$).],
) <fig:pq>

= Behavioral Proofs of Theorem 1 & Corollary 1 (`0.8B`, `1.5B`, & `8.0B`) <sec:crossover>

== Replicated Precision $times$ Method Crossovers on `0.8B` & `1.5B` (Fisher $p = 0.00210$) <sec:smallcross>

In high quantization-pressure small models (`Qwen3.5-0.8B` and `DeepSeek-R1-1.5B`, @tab:cross23, @fig:crossover\(a–b)), diffuse `oblique_res` leads at `8-bit` `Q8_0` and collapses at low bit-widths, whereas block-aligned `BA-WSC` (`cos = 0.996`) survives intact and overtakes it:
- *`Qwen3.5-0.8B` (`Q8_0` $->$ `Q4_0`):* `oblique_res_a1.0` collapses below baseline (`10` $->$ `7/150`, $Delta"PPL" = +0.490$, `perm_p = 0.0115`), while `bawsc32_res_a0.45` ($Delta"PPL" = +0.065$) surges to `#1` (`15/150` EOS, `17/150` STD) — *exact 100k-permutation crossover `+15/150 (+10.00 pp)`, $p = 0.00336$*.
- *`DeepSeek-R1-1.5B` (`Q8_0` $->$ `Q4_0` $->$ `Q3_K_M`):* `BA-WSC` holds an invariant `+6, +6, +6` Clean-EOS advantage across all three precisions while diffuse `oblique_res` plunges monotonically `+10` $->$ `+4` $->$ `-3` (`Q3_K_M` $Delta"PPL" = +0.242$) — *`+13/150 (+8.67 pp)` swing (`perm_p = 0.0663` EOS / `0.0594` STD); 2-model Fisher combined $chi^2_4 = 16.82$, `p = 0.00210` (EOS) / `p = 0.00530` (STD)*.

#figure(
  booktable(
    columns: (1.72fr, 1.50fr, 1.65fr, 1.65fr, 1.62fr),
    align: (left, left, right, right, right),
    header: ([Model (`N=150`)], [Arm], [`Q8_0` PPL / *EOS* ($Delta$)], [`Q4_0` PPL / *EOS* ($Delta$)], [`Q3_K_M` PPL / *EOS* ($Delta$)]),
    font-size: 7.15pt,
    inset: (x: 2.7pt, y: 2.7pt),
    row-fills: ("2": warn-bg, "3": win-bg, "5": warn-bg, "6": win-bg),
    rows: (
      ([`Qwen3.5-0.8B`], [`baseline`], [`15.513 / 1 (0)`], [`18.227 / 9 (0)`], [—]),
      ([], [*`oblique_res`* (`cos=.54`)], [`15.814 / `*`10 (+9)`*], [*`18.717 (+0.49)`*` / `*`7 (-2)`*], [—]),
      ([], [*`bawsc32_res`* (`cos=.996`)], [`15.541 / 3 (+2)`], [*`18.292 (+0.07)`*` / `*`15 (#1!)`*], [—]),
      ([`DeepSeek-1.5B`], [`baseline`], [`37.254 / 43 (0)`], [`41.186 / 60 (0)`], [`40.710 / 48 (0)`]),
      ([], [*`oblique_res`* (`Q3 .41`)], [`37.338 / `*`53 (+10)`*], [`41.223 / 64 (+4)`], [*`40.952 (+0.24)`*` / `*`45 (-3)`*]),
      ([], [*`bawsc32_res`* (`Q3 .996`)], [*`37.257 (+0.00)`*` / `*`49 (+6)`*], [*`41.056 (-0.13)`*` / `*`66 (+6)`*], [*`40.761 (+0.05)`*` / `*`54 (+6)`*]),
    ),
  ),
  caption: [Replicated Precision $times$ Method double crossovers on `Qwen3.5-0.8B` (`+15/150`, $p = 0.00336$) and `DeepSeek-R1-1.5B` (`+13/150`, $p = 0.0663$; combined Fisher $p = 0.00210$).],
) <tab:cross23>

== First `8B` Behavioral Proof of Corollary 1 (`Llama-8B` `Q3_K_M`, `N = 440`) <sec:llama8bcor1>

On `DeepSeek-R1-Distill-Llama-8B` (`8.03B`, $d_"ff" = 14,336$) at `3-bit` `Q3_K_M`, Corollary 1 predicts that super-block packing ($k = 256$, `1.79%` of $d_"ff"$, `col/sig = 0.00030`) should outperform sub-block-only alignment ($k = 32$, `4,096` mixed super-blocks, `col/sig = 0.04358`) and diffuse `oblique` (`col/sig = 0.3957`, `75.5%` unedited weights altered) *in live `3-bit` reasoning*. @tab:llamaq3 and @fig:crossover\(c) confirm this prediction directly across *four held-out `Q3_K_M` benchmarks (`N = 440`)*:
- On untouched `MATH-500-strat150`, *`bawsc256_res` (`48.67%` Clean-EOS, `36.0%` hit-limit, $Delta"PPL" = +0.086$)* significantly beats *`bawsc32_res` (`40.67%`, `+8.00 pp`, `20/8`, exact McNemar $p = 0.0357$; hit-limit `-8.67 pp`, $p = 0.0072$)* and *`ba_wsc_noop_256` (`37.33%`, `+11.33 pp`, `27/10`, $p = 0.0076$; hit-limit $p = 0.0044$)*, while cutting timeouts vs. baseline (`43.3%` $->$ `36.0%`, $p = 0.0034$).
- Pooled across *all four held-out `Q3_K_M` benchmarks (`N = 440`: MATH-150, Copy-90, GSM8K-100, ARC-100)*, *`bawsc256_res` (`61.14%`) finishes `#1` on every single benchmark* and significantly beats *`bawsc32_res` (`55.45%`, `+5.68 pp`, `44/19`, $p = 0.0022$)*, *`baseline` (`56.59%`, `+4.55 pp`, `41/21`, $p = 0.0151$)*, and *`oblique_res` (`56.59%`, `+4.55 pp`, `46/26`, $p = 0.0245$)* at *$4.3times$ lower PPL cost* (`+0.086` vs. `+0.372`).

#figure(
  booktable(
    columns: (1.58fr, 0.98fr, 0.98fr, 0.72fr, 0.78fr, 0.78fr, 0.92fr, 1.38fr),
    align: (left, right, right, right, right, right, right, left),
    header: ([`Llama-8B Q3_K_M` Arm], [PPL ($Delta$PPL)], [`MATH-150` EOS], [`Copy-90`], [`GSM8K`], [`ARC-100`], [Pooled (`N=440`)], [Exact McNemar `p` vs `k=256`]),
    font-size: 7.15pt,
    inset: (x: 2.6pt, y: 2.7pt),
    row-fills: ("5": win-bg),
    rows: (
      ([`ba_wsc_noop_256`], [`15.190 (+0.023)`], [`37.3%` (`44.7%` lim)], [`35.6%`], [—], [—], [—], [*`MATH p=0.0076`* (`+11.3pp`)]),
      ([`bawsc32_res` (`k=32`)], [`15.181 (+0.014)`], [`40.7%` (`44.7%` lim)], [`35.6%`], [`64.0%`], [`87.0%`], [`55.45%`], [*`MATH .0357`* / *`Pool .0022`*]),
      ([`baseline`], [`15.167 (0.000)`], [`42.0%` (`43.3%` lim)], [`32.2%`], [`72.0%`], [`84.0%`], [`56.59%`], [`MATH .0639` / *`Pool .0151`*]),
      ([`oblique_res` (`α=.15`)], [`15.539 (+0.372)`], [`46.0%` (`40.7%` lim)], [`32.2%`], [`64.0%`], [`86.0%`], [`56.59%`], [`MATH .522` / *`Pool .0245`*]),
      ([*`bawsc256_res` (Cor 1)*], [*`15.253 (+0.086)`*], [*`48.7%` (`36.0%` lim)*], [*`38.9%`*], [*`72.0%`*], [*`89.0%`*], [*`61.14%` (#1!)*], [Reference (`4.3×` < obl PPL)]),
    ),
  ),
  caption: [First `8B` behavioral proof of Corollary 1 (`DeepSeek-R1-Distill-Llama-8B` at `3-bit` `Q3_K_M`, `temp = 0.6`). Super-block-aligned `bawsc256_res` (`1.79%` of $d_"ff"$) finishes `#1` on all four held-out benchmarks (`N = 440`) and significantly beats `bawsc32_res`, `ba_wsc_noop_256`, `baseline`, and `oblique_res`.],
) <tab:llamaq3>

#figure(
  image("../figures/p2_fig4_double_crossover_2models.png", width: 100%),
  caption: [Behavioral proofs across three models: *(a)* `Qwen3.5-0.8B` `Q8→Q4` crossover ($p = 0.00336$); *(b)* `DeepSeek-1.5B` `Q8→Q4→Q3` crossover ($p = 0.0663$, Fisher $p = 0.00210$); *(c)* First `8B` behavioral proof of Corollary 1 (`Llama-8B Q3_K_M`: `bawsc256` beats `bawsc32` [$p = 0.0022$ pooled, $p = 0.0357$ MATH], `noop_256` [$p = 0.0076$], and `oblique` [$p = 0.0245$ pooled]).],
) <fig:crossover>

= Honest Scale Boundary, Multi-Model Synthesis & Deployment Decision Rule <sec:limits>

1. *The Honest `8B` Pareto Boundary (`Qwen3-8B` vs. `Llama-8B` and Small Models):* Across small models (`0.6B–1.5B`, `N = 750` pooled `Q4_0 + Q3_K_M`), `BA-WSC` overtakes `oblique` at low bit-widths (`26.93%` vs. `26.00%`, `cl_p = 0.0052` vs. baseline), and on `Llama-8B` `Q3_K_M` (`N = 440`), `bawsc256` beats `oblique` significantly (`p = 0.0245`). However, on *`Qwen3-8B` `Q3_K_M` (`N = 150`)*, dense `oblique_res` (`α = 0.45`) did *not* collapse—scoring `27.33%` Clean-EOS (`+10.0 pp`, `16/1`, $p = 0.00027$) vs. `bawsc256_res` `21.33%` (`p = 0.0352`), while `bawsc256_res` achieved *strictly negative $Delta"PPL"$ (`-0.007` vs. `+0.164`)* (and `-0.030`, `-0.024` at `Q8_0`/`Q4_0`, where `bawsc256` gained `+6.33 pp` [$p = 0.0043$] and `+7.33 pp` [$p = 0.0127$]). Two physical mechanisms explain this boundary cleanly: (i) `llama.cpp` promotes `ffn_down` to `Q4_K` inside `Q3_K_M` on 8B models (@tab:audit), giving dense edits an extra bit of headroom; and (ii) wider 8B matrices cushion diffuse edits' accuracy while still incurring `+0.14–0.895` PPL damage. Across *all 5 models and all precisions (`N = 2,550`, `five_model_meta_analysis.json`)*, both compilers deliver highly significant gains (`oblique` `+4.86 pp`, `cl_p < 1e-4`; `BA-WSC` `+3.84 pp`, `cl_p =` $2.0 times 10^(-5)$), with *`BA-WSC` dominating on `Q3_K_M` pooled across all 4 models (`N = 600`: `+4.83 pp`, $p = 0.0031$ vs. `oblique` `+4.67 pp`, $p = 0.0066$) at near-zero/negative PPL cost*.
2. *Live `BitsAndBytes NF4` Accuracy Null (`Llama-8B`):* Under live PyTorch CUDA `NF4` (`N = 150` MATH / `N = 100` ARC), `bawsc64` wins dramatically on tensor retention (`cos = 0.993–0.995`) and `WikiText-2` PPL (`20.1×` cleaner: `+0.0445` vs. `+0.8953`), while pairwise accuracy differences are statistically null (`p = 0.45–1.00`).
3. *Other Disclosed Boundaries:* On `DeepSeek-R1-1.5B Q3_K_M`, `uncond_a0.8` unexpectedly reached `59/150` EOS ($p = 0.071$) despite `cos = 0.236` (failing severely on `0.6B`/`0.8B`). On `Llama-8B Q4_0`, no edited arm beat baseline (`47.3%` vs. `44.0%–46.7%`, all $p > 0.26$). Always include `ba_wsc_noop` to control for permutation re-binning noise.
4. *Universal Practical Deployment Rule:*
   - *Any `4-bit`/`3-bit` Quantizer Where Zero Collateral & Perplexity Integrity Matter (`GGUF`, `AWQ`/`GPTQ`, `NF4`):* Deploy *`BA-WSC` / `PQ-BA-WSC`* with width matched to the hardware group/super-block ($k = 32$ for `Q4_0`, $k = 64$ for `NF4` without double quant, $k = 128$ for `AWQ`/`GPTQ`, $k = 256$ for `GGUF K-quants` on `1.5B–8B+` widths where `256` neurons is $<= 2.9\%$ of $d_"ff"$).
   - *High Precision (`Q8_0`/`FP16`) or `8B` `Q4_K`-Promoted Regimes Optimizing Raw Accuracy:* Deploy *`oblique_res`* after verifying $Delta"PPL" <= 0.2$ on a disjoint development screen.

= Conclusion <sec:conclusion>

Weight-space edits designed in floating point shatter across every production block quantizer (`GGUF`, `AWQ`/`GPTQ`, `BitsAndBytes NF4`/`FP4`), while quantization itself triggers scale-dependent reasoning cliffs from `0.6B` to `8.2B`. By aligning exact SwiGLU permutation symmetries with hardware group and super-block boundaries (*Theorem 1 & Generalized Corollary 1*) and compiling directly on dequantized low-bit activations (*`PQ-BA-WSC`*), we preserve edit fidelity at `cos = 0.977–0.99984`, slash neighbor collateral up to `16,685×` (`GGUF`) and `93,286×` (`AWQ`/`GPTQ`) at zero memory or latency cost, achieve `20.1×` cleaner perplexity in live PyTorch CUDA `NF4`, uncover Level-2 Double-Quantization scale coupling, heal `+68%` rel. at `3-bit` (`Qwen3-0.6B`), and deliver both replicated low-bit crossovers ($p = 0.00210$) and the first `8B` behavioral proof of Corollary 1 (`Llama-8B Q3_K_M`, $p = 0.0022$).

#v(0.5em)
#bibliography("../references.bib", title: "References", style: "ieee")

#pagebreak()
#line(length: 100%, stroke: 0.9pt + navy)
#v(0.25em)
#align(center)[#text(size: 8.6pt, weight: "bold", tracking: 0.12em, fill: navy)[APPENDICES · 5-MODEL PROVENANCE, 8-QUANTIZER AUDITS & REPRODUCIBILITY]]
#v(0.25em)
#line(length: 100%, stroke: 0.45pt + rule-gray)
#set text(size: 9.8pt)
#set par(hanging-indent: 0em, leading: 0.62em, spacing: 0.78em)
#counter(heading).update(0)
#set heading(numbering: "A.1")

= Five-Model, Eight-Quantizer & Hardware Provenance <app:prov>

Small-scale `0.6B–1.5B` audits ran locally on one *AMD Radeon RX 6400 (4 GB VRAM, Vulkan)* (`llama.cpp` build `8864`). `8B` GGUF and live PyTorch CUDA `BitsAndBytes NF4` + `AWQ`/`GPTQ` audits ran on *NVIDIA A100-SXM4 (40 GB / 80 GB)*. Original BF16 weights remained bit-for-bit untouched; every baseline and patched checkpoint was SHA-256 verified before inference.

#figure(
  booktable(
    columns: (1.65fr, 0.45fr, 0.65fr, 0.88fr, 0.85fr, 1.92fr),
    align: (left, right, right, right, left, left),
    header: ([Base Model (BF16)], [$L$], [$d_"ff"$], [`k=256` Budget], [Target $cal(L)$], [Original BF16 SHA-256]),
    font-size: 7.3pt,
    rows: (
      ([`Qwen3-0.6B` (`1.20 GB`)], [`28`], [`3072`], [`8.33%`], [`[18, 20, 22]`], [`f9c9f1d3c1e21755...`]),
      ([`Qwen3.5-0.8B` (`1.52 GB`)], [`24`], [`3584`], [`7.14%`], [`[15, 19, 21]`], [`cedf89af31c9041b...`]),
      ([`DeepSeek-R1-1.5B` (`3.56 GB`)], [`28`], [`8960`], [`2.86%`], [`[20, 22, 25]`], [`6ec1aa822868a25c...`]),
      ([`DeepSeek-R1-Llama-8B` (`16.07 GB`)], [`32`], [`14336`], [*`1.79%`*], [`[23, 25, 27]`], [`65eab3030181fd78...`]),
      ([`Qwen3-8B` (`16.38 GB`)], [`36`], [`12288`], [*`2.08%`*], [`[26, 28, 30]`], [`32d6959fabfc2fee...`]),
    ),
  ),
  caption: [Exact architectural dimensions, Corollary 1 (`k = 256`) neuron budget percentage (shrinking to `< 2.1%` at `8B`!), target layers, and SHA-256 digests of all five base models.],
) <tab:appmodels>

Across our complete 5-model WSP research program (`runs/wsp_*/`), *`351` verified runs* logged *`33,741` raw inference responses* (`40,280,717` generated tokens) with *`0` errors* (`0 / 33,741`).

= Complete Pairwise McNemar, Crossover & Five-Model Low-Bit Meta-Analysis <app:stats>

@tab:crossall summarizes all Precision $times$ Method double-crossover interactions (100k exact permutations), `Llama-8B Q3_K_M` Corollary 1 contrasts, and 5-model pooled low-bit meta-analysis (`research/wsp/five_model_meta_analysis.json`).

#figure(
  booktable(
    columns: (1.52fr, 2.50fr, 1.15fr, 1.05fr),
    align: (left, left, right, right),
    header: ([Model / Scope], [Statistical Contrast (Held-Out Stochastic `temp=0.6`)], [Effect / Swing], [Two-Sided `p`]),
    font-size: 7.25pt,
    inset: (x: 2.8pt, y: 2.65pt),
    row-fills: ("1": win-bg, "4": win-bg, "5": win-bg, "6": win-bg, "7": win-bg, "8": callout-blue-bg),
    rows: (
      ([`Qwen3.5-0.8B`], [`(BA-WSC - Oblique)_(Q4_0 - Q8_0)` — Clean-EOS (100k perm)], [*`+15/150 (+10.0pp)`*], [*`0.00336`*]),
      ([], [`(BA-WSC - Oblique)_(Q4_0 - Q8_0)` — Standard (100k perm)], [`+12/150 (+8.0pp)`], [*`0.01067`*]),
      ([`DeepSeek-1.5B`], [`(BA-WSC - Oblique)_(Q3_K_M - Q8_0)` — Clean-EOS / STD], [`+13` / `+14` (`/150`)], [`0.0663` / `0.0594`]),
      ([*2-Model Fisher*], [*Combined Crossover Meta-Analysis — Clean-EOS / STD*], [*$chi^2_4 = 16.82 \/ 14.73$*], [*`0.00210` / `0.00530`*]),
      ([`Llama-8B Q3_K_M`], [`bawsc256` vs. `bawsc32` — `MATH-150` / Pooled `N=440`], [*`+8.0pp`* / *`+5.7pp`*], [*`0.0357`* / *`0.0022`*]),
      ([], [`bawsc256` vs. `ba_wsc_noop_256` (`MATH-150`) / vs. `oblique` (`N=440`)], [*`+11.3pp`* / *`+4.6pp`*], [*`0.0076`* / *`0.0245`*]),
      ([*4-Model `Q3_K_M`*], [*Pooled `bawsc_aligned` vs. baseline (`N=600`, `M=600`)*], [*`+4.83pp` (`60/31`)*], [*`0.00311`* (`cl .0029`)]),
      ([*5-Model All-Prec*], [*Pooled `bawsc_aligned` / `oblique` vs. base (`N=2,550`, `M=750`)*], [`+3.84pp` / `+4.86pp`], [*`6.5e-7`* / *`3.8e-10`*]),
    ),
  ),
  caption: [Complete low-bit crossover, 8B Corollary 1 behavioral proof, and 5-model pooled low-bit statistical audit (`heldout_stats_audit.json` & `five_model_meta_analysis.json`).],
) <tab:crossall>

= Reproducibility & Transparent Acknowledgments <app:repro>

*Programmatic Verification:* Running `python scripts/wsp_verify_papers.py` verifies every cited metric, Theorem 1 / Corollary 1 / AWQ / GPTQ / NF4 collateral ratio, Fisher meta-analysis $p$-value, 5-model pooled audit, 300-DPI figure, and zero-error JSONL log directly from `research/wsp/`. Figure regeneration is `python scripts/wsp_generate_all_paper_figures.py`, and PDF build + embedded text audit is `python scripts/wsp_build_pdfs.py`.

*Acknowledgments & AI-Assistance Disclosure:* This research was conceived, directed, authorized, and executed by Aaryan Kakad as an independent ML research program on personal workstation hardware (RX 6400 4 GB) and personal Google Colab Pro A100 compute units. Autonomous AI coding and research agents were used extensively for experiment orchestration, GGUF/PyTorch/CUDA engineering, `llama-quantize`/`BitsAndBytes` auditing, statistical verification, figure rendering, and manuscript drafting under human oversight; every empirical claim is backed strictly by immutable, cryptographically hashed raw JSON logs in the public repository.
