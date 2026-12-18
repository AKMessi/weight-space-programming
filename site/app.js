/* All numbers below match immutable JSON audits in research/wsp/ and scripts/wsp_verify_papers.py (5-Model, 8-Quantizer Dec 2026 Edition) */

const HERO_DATA = {
  qwen3: {
    high: {
      desc: "Pure GQA Transformer (28 layers, d_ff = 3,072). Multi-seed stochastic MATH-500 (Q8_0, temp = 0.6, N = 300 rollouts).",
      verdict: "Oblique surgery ranks first (+5.67 pp, clustered p = 0.0148 vs baseline, p = 0.0146 vs random noise).",
      maxPct: 48,
      bars: [
        { name: "Unedited baseline", pct: 35.0, detail: "105/300 · ΔPPL 0.000", cls: "is-base" },
        { name: "Matched random noise", pct: 34.7, detail: "104/300 · cl_p = 1.000", cls: "is-random" },
        { name: "Prior unconditional WSP", pct: 38.7, detail: "116/300 · ΔPPL +1.338", cls: "is-uncond" },
        { name: "BA-WSC (Ours, -PPL)", pct: 38.0, detail: "114/300 · ΔPPL -0.018", cls: "is-bawsc", nameCls: "is-green" },
        { name: "Oblique surgery (Ours, #1)", pct: 40.7, detail: "122/300 · cl_p = 0.0148", cls: "is-oblique", nameCls: "is-winner" },
      ],
    },
    low: {
      desc: "Pure GQA Transformer at 3-bit Q3_K_M (8.2x baseline loop explosion). Held-out MATH-500 (temp = 0.6, N = 150).",
      verdict: "Quantization-native PQ-BA-WSC ranks first overall (+8.7 pp / +68% rel., p = 0.0044, 19x less PPL loss than prior WSP).",
      maxPct: 30,
      bars: [
        { name: "Q3_K_M baseline (74 loops)", pct: 12.7, detail: "19/150 · ΔPPL 0.000", cls: "is-base" },
        { name: "Permutation no-op control", pct: 13.3, detail: "20/150 · p = 1.000", cls: "is-uncond" },
        { name: "Matched random noise", pct: 14.0, detail: "21/150 · p = 0.815", cls: "is-random" },
        { name: "Prior unconditional WSP", pct: 18.0, detail: "27/150 · ΔPPL +2.202", cls: "is-uncond" },
        { name: "FP Oblique transferred", pct: 19.3, detail: "29/150 · ΔPPL +0.394", cls: "is-oblique" },
        { name: "PQ-BA-WSC heal (Ours, #1)", pct: 21.3, detail: "32/150 · p = 0.0044", cls: "is-bawsc", nameCls: "is-green" },
      ],
    },
  },
  qwen35: {
    high: {
      desc: "Hybrid 18 Gated-DeltaNet + 6 Full-Attention (24 layers, d_ff = 3,584). Held-out MATH-500 (Q8_0, temp = 0.6, N = 150).",
      verdict: "Oblique surgery delivers a 10x Clean-EOS jump (1 to 10/150, p = 0.0039 vs baseline, p = 0.0391 vs random); prior WSP gets 0/150.",
      maxPct: 12,
      bars: [
        { name: "Unedited baseline", pct: 0.7, detail: "1/150 · 149 timeouts", cls: "is-base" },
        { name: "Matched random noise", pct: 2.0, detail: "3/150 · p = 0.500", cls: "is-random" },
        { name: "Prior unconditional WSP", pct: 0.0, detail: "0/150 · 150 timeouts", cls: "is-uncond" },
        { name: "BA-WSC (Ours, 0 PPL)", pct: 2.0, detail: "3/150 · ΔPPL +0.028", cls: "is-bawsc", nameCls: "is-green" },
        { name: "Oblique surgery (Ours, #1)", pct: 6.7, detail: "10/150 · p = 0.0039", cls: "is-oblique", nameCls: "is-winner" },
      ],
    },
    low: {
      desc: "Hybrid Qwen3.5-0.8B compressed to 4-bit Q4_0 (83.3% baseline loops). Held-out MATH-500 (temp = 0.6, N = 150).",
      verdict: "Exact behavioral double crossover: diffuse oblique drops below baseline (7/150, ΔPPL +0.490) while block-aligned BA-WSC surges to #1 (15/150, crossover p = 0.00336).",
      maxPct: 14,
      bars: [
        { name: "Q4_0 baseline (83% loops)", pct: 6.0, detail: "9/150 · ΔPPL 0.000", cls: "is-base" },
        { name: "Matched random noise", pct: 4.7, detail: "7/150 · ΔPPL +0.205", cls: "is-random" },
        { name: "Prior unconditional WSP", pct: 4.0, detail: "6/150 · ΔPPL -0.037", cls: "is-uncond" },
        { name: "Diffuse Oblique (breaks)", pct: 4.7, detail: "7/150 · ΔPPL +0.490", cls: "is-oblique" },
        { name: "Block-aligned BA-WSC (#1)", pct: 10.0, detail: "15/150 · ΔPPL +0.065", cls: "is-bawsc", nameCls: "is-green" },
      ],
    },
  },
  deepseek: {
    high: {
      desc: "RL-distilled Qwen2 (28 layers, d_ff = 8,960). Held-out MATH-500 (Q8_0, temp = 0.6, N = 150).",
      verdict: "Oblique surgery ranks #1 (+6.7 pp vs base, +9.3 pp vs random p = 0.0288, 20% faster); BA-WSC holds ΔPPL +0.003 and 22% faster wall time.",
      maxPct: 44,
      bars: [
        { name: "Unedited baseline", pct: 28.7, detail: "43/150 · 4,403s wall", cls: "is-base" },
        { name: "Matched random noise", pct: 26.0, detail: "39/150 · -2.7 pp", cls: "is-random" },
        { name: "Prior unconditional WSP", pct: 32.0, detail: "48/150 · ΔPPL +0.278", cls: "is-uncond" },
        { name: "BA-WSC (Ours, 0 PPL)", pct: 32.7, detail: "49/150 · ΔPPL +0.003", cls: "is-bawsc", nameCls: "is-green" },
        { name: "Oblique surgery (Ours, #1)", pct: 35.3, detail: "53/150 · p = 0.0288 vs R", cls: "is-oblique", nameCls: "is-winner" },
      ],
    },
    low: {
      desc: "DeepSeek-R1-1.5B at its 3-bit Q3_K_M cliff (66% baseline timeouts). Held-out MATH-500 (temp = 0.6, N = 150).",
      verdict: "Block-aligned BA-WSC holds an invariant +6/+6/+6 gain across 8-bit, 4-bit, and 3-bit while diffuse oblique (cos = 0.406) drops below baseline (-3).",
      maxPct: 46,
      bars: [
        { name: "Q3_K_M baseline (66% lim)", pct: 32.0, detail: "48/150 · ΔPPL 0.000", cls: "is-base" },
        { name: "Matched random noise", pct: 34.0, detail: "51/150 · ΔPPL +0.040", cls: "is-random" },
        { name: "Diffuse Oblique (breaks)", pct: 30.0, detail: "45/150 · ΔPPL +0.242", cls: "is-oblique" },
        { name: "Block-aligned BA-WSC", pct: 36.0, detail: "54/150 · ΔPPL +0.051", cls: "is-bawsc", nameCls: "is-green" },
      ],
    },
  },
  llama8b: {
    high: {
      desc: "RL-distilled Meta Llama-3.1-8B (32 layers, d_ff = 14,336, tightest b* std = 0.011–0.019). Multi-seed Q8_0 MATH-500 (N = 300).",
      verdict: "Super-block BA-WSC k=256 (1.79% of d_ff) ranks #1 on MATH-300 (49.7%, ΔPPL +0.050) and is the sole arm significantly beating baseline across N = 590 pooled Q8_0 items (p = 0.0298).",
      maxPct: 58,
      bars: [
        { name: "Unedited baseline", pct: 46.0, detail: "138/300 · ΔPPL 0.000", cls: "is-base" },
        { name: "Matched random noise", pct: 48.7, detail: "146/300 · cl_p = 0.209", cls: "is-random" },
        { name: "Oblique (α=0.15 gated)", pct: 48.3, detail: "145/300 · ΔPPL +0.374", cls: "is-oblique" },
        { name: "BA-WSC k=256 (Ours, #1)", pct: 49.7, detail: "149/300 · ΔPPL +0.050", cls: "is-bawsc", nameCls: "is-green" },
      ],
    },
    low: {
      desc: "First 8B Behavioral Proof of Corollary 1: DeepSeek-R1-Llama-8B at 3-bit Q3_K_M across MATH-150 (N = 150) & 4-suite pooled (N = 440).",
      verdict: "Super-block BA-WSC k=256 (0.000% unedited altered) beats k=32 (+8.0 pp MATH p = 0.0357; pooled N = 440 p = 0.0022), noop_256 (p = 0.0076), baseline (p = 0.0151), and oblique (p = 0.0245).",
      maxPct: 58,
      bars: [
        { name: "Permutation no-op (k=256)", pct: 37.3, detail: "56/150 · p = 0.0076 vs k=256", cls: "is-uncond" },
        { name: "BA-WSC k=32 (sub-block)", pct: 40.7, detail: "61/150 · p = 0.0357 vs k=256", cls: "is-uncond" },
        { name: "Q3_K_M baseline", pct: 42.0, detail: "63/150 · 43.3% timeouts", cls: "is-base" },
        { name: "Diffuse Oblique (α=0.15)", pct: 46.0, detail: "69/150 · ΔPPL +0.372", cls: "is-oblique" },
        { name: "BA-WSC k=256 (Cor 1, #1!)", pct: 48.7, detail: "73/150 · 61.1% pooled #1", cls: "is-bawsc", nameCls: "is-green" },
      ],
    },
  },
  qwen38b: {
    high: {
      desc: "8.19B Native-RL Qwen3-8B (36 layers, d_ff = 12,288, sharp 33.5x L16 phase transition). Multi-seed Q8_0 MATH-500 (N = 300).",
      verdict: "Strongest single-model causal proof: oblique (+8.67 pp vs random, cl_p = 0.00015) and BA-WSC k=256 (+7.33 pp vs random, cl_p = 0.00305) with strictly NEGATIVE ΔPPL (-0.030) and 0.0 pp Copy-90 loss!",
      maxPct: 36,
      bars: [
        { name: "Matched random noise", pct: 20.7, detail: "62/300 · cl_p = 0.680", cls: "is-random" },
        { name: "Unedited baseline", pct: 21.7, detail: "65/300 · PPL 9.131", cls: "is-base" },
        { name: "BA-WSC k=32 (Ours)", pct: 26.3, detail: "79/300 · ΔPPL -0.002", cls: "is-bawsc" },
        { name: "BA-WSC k=256 (-0.030 PPL!)", pct: 28.0, detail: "84/300 · cl_p = 0.0031 vs R", cls: "is-bawsc", nameCls: "is-green" },
        { name: "Oblique surgery (Ours, #1)", pct: 29.3, detail: "88/300 · cl_p = 0.00015 vs R", cls: "is-oblique", nameCls: "is-winner" },
      ],
    },
    low: {
      desc: "Qwen3-8B at 4-bit Q4_0 & 3-bit Q3_K_M (MATH-150, N = 150 each; showing Q4_0 + honest Q3_K_M Pareto boundary).",
      verdict: "At Q4_0: oblique 33.3% (p = 0.0026) & BA-WSC k=256 31.3% (p = 0.0127, ΔPPL -0.024). Honest Q3_K_M boundary: Q4_K promotion lets oblique hit 27.3% (+0.164 PPL) while bawsc256 holds negative ΔPPL (-0.007)!",
      maxPct: 40,
      bars: [
        { name: "Q4_0 baseline (76% lim)", pct: 24.0, detail: "36/150 · PPL 9.578", cls: "is-base" },
        { name: "Q4_0 BA-WSC k=32", pct: 28.0, detail: "42/150 · ΔPPL -0.013", cls: "is-bawsc" },
        { name: "Q4_0 BA-WSC k=256 (-PPL!)", pct: 31.3, detail: "47/150 · p = 0.0127, -0.024", cls: "is-bawsc", nameCls: "is-green" },
        { name: "Q4_0 Oblique surgery (#1)", pct: 33.3, detail: "50/150 · p = 0.0026, +0.194", cls: "is-oblique", nameCls: "is-winner" },
      ],
    },
  },
};

const TRAP_DATA = {
  greedy: {
    note: "Bidirectional Greedy-Perturbation Illusion (0.6B -> 8.2B): pure Gaussian noise swings +6.0 pp on Qwen3-0.6B, +4.7 pp on Llama-8B (inflating BA-WSC 2.7x), and -6.0 pp (spurious significant p = 0.0490 false negative!) on Qwen3-8B — then collapses to exact zero (+0.08 pp STD p = 1.000, +0.17 pp EOS p = 0.931) across N = 1,200 multi-seed stochastic rollouts.",
    pairs: [
      {
        name: "Qwen3-0.6B: Pure Gaussian noise (False Positive)",
        delta: "+6.0 pp greedy -> -0.33 pp stochastic (cl_p = 1.000)",
        deltaCls: "is-bad",
        aLabel: "Greedy t=0.0",
        aVal: 40.7,
        aColor: "#EF4444",
        bLabel: "Stoch t=0.6",
        bVal: 34.7,
        bColor: "#94A3B8",
      },
      {
        name: "Qwen3-8B (8.19B): Pure Gaussian noise (Spurious p = 0.0490 False Negative!)",
        delta: "-6.0 pp greedy (p = 0.0490!) -> -0.33 pp stochastic (cl_p = 1.000)",
        deltaCls: "is-bad",
        aLabel: "Greedy t=0.0",
        aVal: 18.0,
        aColor: "#DC2626",
        bLabel: "Stoch t=0.6",
        bVal: 22.3,
        bColor: "#94A3B8",
      },
      {
        name: "Llama-8B (8.03B): BA-WSC k=256 (63% Greedy Inflation)",
        delta: "+10.0 pp greedy (p = 0.0041) -> +3.7 pp real stochastic",
        deltaCls: "is-bad",
        aLabel: "Greedy t=0.0",
        aVal: 52.0,
        aColor: "#F59E0B",
        bLabel: "Stoch t=0.6",
        bVal: 49.7,
        bColor: "#10B981",
      },
      {
        name: "5-Model Pooled Oblique (N = 1,200): Real Stochastic Signal",
        delta: "+5.50 pp vs base (p = 7.20e-7, cl_p < 1e-4) vs +0.17 pp random",
        deltaCls: "is-good",
        aLabel: "Base t=0.6",
        aVal: 29.3,
        aColor: "#64748B",
        bLabel: "Oblique t=0.6",
        bVal: 34.8,
        bColor: "#1446C8",
      },
    ],
  },
  echo: {
    note: "Standard boxed-answer extraction hides severe post-answer echoing. High-dose BA-WSC (alpha = 0.70) doubled repetition loops (29 to 59, p = 0.0001) and fell to 32.0% under Strict Clean-EOS. Reducing the dose to alpha = 0.25 restored 100% Clean-EOS alignment (65/65).",
    pairs: [
      {
        name: "High-dose BA-WSC (alpha = 0.70, Echo Trap)",
        delta: "44.0% standard -> 32.0% Clean-EOS (59 loops, p = 0.011 vs R)",
        deltaCls: "is-bad",
        aLabel: "Boxed grade",
        aVal: 44.0,
        aColor: "#F59E0B",
        bLabel: "Clean-EOS",
        bVal: 32.0,
        bColor: "#C81E1E",
      },
      {
        name: "Clean-dose BA-WSC (alpha = 0.25, Ours)",
        delta: "100% Clean-EOS alignment (22 loops, ΔPPL -0.022)",
        deltaCls: "is-good",
        aLabel: "Boxed grade",
        aVal: 43.3,
        aColor: "#10B981",
        bLabel: "Clean-EOS",
        bVal: 43.3,
        bColor: "#047857",
      },
      {
        name: "Unedited BF16 baseline",
        delta: "35.3% standard vs 34.7% Clean-EOS (29 loops)",
        deltaCls: "is-neutral",
        aLabel: "Boxed grade",
        aVal: 35.3,
        aColor: "#64748B",
        bLabel: "Clean-EOS",
        bVal: 34.7,
        bColor: "#475569",
      },
    ],
  },
};

const ANATOMY_DATA = {
  qwen3: {
    stat: "Compiled layers [18, 20, 22] · Virtual bias std = 0.048 to 0.074 (OOS)",
    caption: "Qwen3-0.6B (28L Pure GQA + QK-Norm): flat through L0 to L15 (<= 0.65), surging across L16 to L22 (1.12 to 6.98; readout L27 = 65.87 excluded for scale).",
    vals: [0.2268, 0.3142, 0.1247, 0.2514, 0.1525, 0.1537, 0.2516, 0.2528, 0.3371, 0.4612, 0.6477, 0.3765, 0.28, 0.0383, 0.16, 0.1375, 1.1238, 1.2717, 1.5161, 2.2873, 3.2877, 4.6985, 6.9774, 3.8357, 2.9672, -0.1792, 4.6017],
    targets: [18, 20, 22],
    special: [],
  },
  qwen35: {
    stat: "Compiled layers [15, 19, 21] (Full-Attn L15 & L19!) · Virtual bias std = 0.021 to 0.025",
    caption: "Qwen3.5-0.8B (24L Hybrid: 18 Gated-DeltaNet + 6 Full-Attention): flat across L0 to L13, surging 10x directly at Full-Attention L15 (0.1723) and L19 (0.1372). Amber bars mark earlier Full-Attention layers.",
    vals: [0.064, 0.0398, 0.0232, 0.0135, 0.0228, 0.0211, 0.0232, -0.0033, 0.0044, 0.0115, 0.0046, 0.0042, 0.0146, 0.0172, 0.0923, 0.1723, 0.1129, 0.121, 0.0706, 0.1372, 0.1271, 0.167, 0.1474],
    targets: [15, 19, 21],
    special: [3, 7, 11],
  },
  deepseek: {
    stat: "Compiled layers [20, 22, 25] (35x late surge) · Virtual bias std = 0.020 to 0.025",
    caption: "DeepSeek-R1-Distill-Qwen-1.5B (28L Qwen2 RL, d_ff = 8,960): flat through L0 to L18 (L18 = 0.038), then surging 35x across L19 (1.316) through L26 (7.776; readout L27 = 40.13 excluded).",
    vals: [1.087, 0.2639, 0.5071, 0.1812, 0.5607, -0.3178, 0.4206, 0.1842, 0.1319, 0.3691, 0.1685, -0.2328, 0.0082, -0.0303, 0.1058, 0.4252, 0.3488, 0.012, 0.038, 1.3161, 1.4808, 2.4666, 2.6715, 1.9446, 2.853, 5.5279, 7.7758],
    targets: [20, 22, 25],
    special: [],
  },
  llama8b: {
    stat: "Compiled layers [23, 25, 27] · Tightest Virtual bias std = 0.011 to 0.019 (< 1.8% rel!)",
    caption: "DeepSeek-R1-Distill-Llama-8B (32L Meta Llama-3.1, d_ff = 14,336): flat early layers (<= 0.07), climbing across L18–L27 and surging into readout L30–L31 (readout L31 = 14.77 excluded). AUROC_x = 1.000.",
    vals: [0.046, 0.0285, 0.0402, 0.0648, 0.0635, 0.0637, 0.0595, 0.0298, 0.0542, 0.0411, 0.0274, -0.0056, 0.0425, 0.0453, 0.117, 0.0576, 0.0669, 0.1133, 0.1232, 0.2569, 0.0962, 0.1735, 0.2258, 0.3319, 0.2803, 0.2124, 0.4117, 0.2893, 0.2381, 0.3568, 2.3271],
    targets: [23, 25, 27],
    special: [],
  },
  qwen38b: {
    stat: "Compiled [26, 28, 30] · Sharp 33.5x Mid-Depth Transition at L16 (amber)! AUROC_x = 1.000 (L5–L35)",
    caption: "Qwen/Qwen3-8B (36L Native-RL GQA, d_ff = 12,288): uncovers a sharp two-stage structure — L16 (amber) leaps 33.5x in a single layer (0.58 to 19.49) before late-MLP growth into L34–L35 (readout L35 = 143.20 excluded).",
    vals: [0.6301, 0.2143, 0.3104, 0.2542, 0.3458, 0.4546, 0.3207, 0.2035, 0.5355, 0.5788, 0.4467, 0.5874, 0.4991, 0.4271, 0.3756, 0.5816, 19.4939, 1.8084, 1.7306, 2.8338, 2.3292, 2.1361, 3.5806, 4.1832, 3.5182, 5.1025, 5.054, 5.1614, 6.5597, 5.0525, 7.0508, 6.759, 5.875, 7.6718, 20.0822],
    targets: [26, 28, 30],
    special: [16],
  },
};

const LAB_AUDIT = {
  qwen3: {
    dff: 3072,
    scattered: { cos: "0.379", col: "2.25724", drop: "1x (sparse64 ref)", budget: "64 / 3,072 (2.08%)", good: false, explain: "In Q3_K_M on Qwen3-0.6B L20, scattered edits contaminate shared super-block scales so neighbor collateral is 2.26x larger than the intended edit signal." },
    thm1: { cos: "0.9959", col: "0.00063", drop: "1,004x lower (Q4_0)", budget: "32 / 3,072 (1.04%)", good: true, explain: "Permuting 32 dormant neurons into Block 0 isolates Q4_0 completely: exact extreme integer codes (+/-7), zero rounding error, and 1,004x lower collateral." },
    cor1: { cos: "0.99732", col: "0.00050", drop: "4,514x lower (Q3_K_M)", budget: "256 / 3,072 (8.33%)", good: true, explain: "Packing 256 dormant neurons fills an entire K-quant super-block, eliminating shared super-block scale drift and cutting Q3_K_M collateral by 4,514x at zero byte cost." },
  },
  qwen35: {
    dff: 3584,
    scattered: { cos: "0.293", col: "3.03570", drop: "1x (sparse64 ref)", budget: "64 / 3,584 (1.79%)", good: false, explain: "On Hybrid Qwen3.5-0.8B L19, sparse64 loses over 70% of directional fidelity under K-quantization and injects 3.04x more collateral noise than signal." },
    thm1: { cos: "0.9961", col: "0.00013", drop: "6,417x lower (Q4_0)", budget: "32 / 3,584 (0.89%)", good: true, explain: "Sub-block alignment on Q4_0 drives neighbor collateral down to 0.00013 (6,417x reduction) while preserving 0.9961 cosine fidelity." },
    cor1: { cos: "0.99739", col: "0.00030", drop: "16,685x (Q4) / 10,119x (Q3)", budget: "256 / 3,584 (7.14%)", good: true, explain: "Super-block isolation hits 0.00005 collateral on Q4_0 (16,685x drop) and 0.00030 on Q3_K_M (10,119x drop) with 0.000000 floating-point discrepancy." },
  },
  deepseek: {
    dff: 8960,
    scattered: { cos: "0.226", col: "4.12538", drop: "1x (sparse64 ref)", budget: "64 / 8,960 (0.71%)", good: false, explain: "On DeepSeek-R1-1.5B L20 at 3-bit Q3_K_M, sparse64 collapses to 0.226 cosine and triggers 4.13x neighbor collateral distortion." },
    thm1: { cos: "0.9961", col: "0.00115", drop: "732x lower (Q4_0)", budget: "32 / 8,960 (0.36%)", good: true, explain: "Just 32 dormant neurons (0.36% of FFN width) isolate Q4_0 completely at 0.9961 cosine with zero extra storage or latency." },
    cor1: { cos: "0.99741", col: "0.00034", drop: "12,133x lower (Q3_K_M)", budget: "256 / 8,960 (2.86%)", good: true, explain: "Wider MLPs make Corollary 1 almost free: 256 dormant neurons consume just 2.86% of DeepSeek-R1-1.5B's 8,960 FFN width while slashing 3-bit collateral 12,133x." },
  },
  llama8b: {
    dff: 14336,
    scattered: { cos: "0.547 / 0.192", col: "0.3957 / 2.4135", drop: "75.5% unedited altered!", budget: "Full dense rank-1", good: false, explain: "On Llama-8B L25 (4,096 x 14,336), real llama-quantize oblique_a0.35 alters 75.5% of all unedited weights (cos = 0.5466, col = 0.3957) and uncond hits 2.4135 collateral." },
    thm1: { cos: "0.9963", col: "0.00020 (Q4) / 0.0436 (Q3)", drop: "4,644x (Q4_0)", budget: "32 / 14,336 (0.22%)", good: true, explain: "Sub-block k=32 nails Q4_0 (0.00020 col), but inside K-quants (Q4_K_M/Q3_K_M) leaves 4,096 mixed 256-weight super-blocks (col = 0.04358)." },
    cor1: { cos: "0.99744", col: "0.00030 (0.000% altered!)", drop: "8,045x unc / 1,319x obl / 145x k=32", budget: "256 / 14,336 (1.79%)", good: true, explain: "At 8B scale, super-block packing costs only 1.79% of FFN neurons, hits 0.000% unedited weights altered, and proves Corollary 1 behaviorally on Q3_K_M (p = 0.0022 pooled N = 440)!" },
  },
  awqnf4: {
    dff: 14336,
    scattered: { cos: "0.465 / 0.320", col: "1.0933 (INT4) / 1.6792 (INT3)", drop: "1x (sparse64 ref)", budget: "64 / 14,336 (0.45%)", good: false, explain: "Across AWQ/GPTQ INT4 & INT3 (G=128) and BitsAndBytes NF4/FP4 (G=64), sparse64 loses up to 68% of directional signal and injects 1.01x–1.68x neighbor collateral." },
    thm1: { cos: "0.9949 (INT4) / 0.993 (NF4)", col: "0.000018 (AWQ) / 0.0695 (NF4 DQ)", drop: "60,737x–93,286x AWQ; 20.1x NF4 PPL!", budget: "k=128 (0.89%) / k=64 (0.45%)", good: true, explain: "Matching k = G = 128 on AWQ/GPTQ cuts collateral 60,737x (INT4) and 93,286x (INT3) with 0.000% altered (5,686x–10,637x jump over k=64!). Live CUDA NF4 achieves 20.1x cleaner WikiText-2 PPL (+0.0445 vs +0.8953)!" },
    cor1: { cos: "0.9950 (INT4) / 0.995 (NF4)", col: "0.000018 (AWQ) / 0.0341 (NF4 DQ)", drop: "Halves Level-2 DQ floor (0.0695->0.0341)", budget: "256 / 14,336 (1.79%)", good: true, explain: "Generalized Corollary 1: BitsAndBytes Double Quantization couples 256 Level-1 scales (S_2 = 16,384 > d_ff = 14,336), leaving a constant Frobenius floor whose relative collateral halves from k=64 to k=256." },
  },
};

const CROSS_DATA = {
  qwen35: {
    caption: "Qwen3.5-0.8B Hybrid: diffuse oblique drops at 4-bit (10 to 7/150, ΔPPL +0.490) while block-aligned BA-WSC surges to #1 (3 to 15/150). Exact 100k-permutation crossover: +15 items (+10.00 pp), p = 0.00336.",
    xLabels: ["8-bit Q8_0", "4-bit Q4_0"],
    yLabel: "Clean-EOS solved (/150)",
    yMin: 0,
    yMax: 17,
    series: [
      { label: "Block-aligned BA-WSC (cos = 0.996)", color: "#10B981", pts: [3, 15], dash: false },
      { label: "Diffuse Oblique (cos = 0.544)", color: "#60A5FA", pts: [10, 7], dash: false },
      { label: "Quantized baseline", color: "#94A3B8", pts: [1, 9], dash: true },
      { label: "Matched random noise", color: "#F87171", pts: [3, 7], dash: true },
    ],
  },
  deepseek: {
    caption: "DeepSeek-R1-1.5B: block-aligned BA-WSC holds a flat +6, +6, +6 gain across 8-bit, 4-bit, and 3-bit while diffuse oblique slides +10 to +4 to -3 (+13 item swing, p = 0.0663; 2-model Fisher p = 0.00210).",
    xLabels: ["8-bit Q8_0", "4-bit Q4_0", "3-bit Q3_K_M"],
    yLabel: "Delta Clean-EOS vs baseline (/150)",
    yMin: -8,
    yMax: 12,
    zeroLine: true,
    series: [
      { label: "Block-aligned BA-WSC (Q3 cos = 0.996)", color: "#10B981", pts: [6, 6, 6], dash: false },
      { label: "Diffuse Oblique (Q3 cos = 0.406)", color: "#60A5FA", pts: [10, 4, -3], dash: false },
      { label: "Matched random noise", color: "#F87171", pts: [-4, -6, 3], dash: true },
    ],
  },
  llama8b: {
    caption: "First 8B Behavioral Proof of Corollary 1 (Llama-3.1-8B Q3_K_M, N = 440 across MATH-150, Copy-90, GSM8K-100, ARC-100): super-block bawsc256 finishes #1 on all 4 suites (61.14% pooled, p = 0.0022 vs k=32, p = 0.0245 vs oblique, p = 0.0076 vs noop_256 on MATH).",
    xLabels: ["MATH-150", "Copy-90", "GSM8K-100", "ARC-100", "Pooled (N=440)"],
    yLabel: "Accuracy (%)",
    yMin: 25,
    yMax: 96,
    series: [
      { label: "BA-WSC k=256 (Cor 1, #1 all 4!)", color: "#10B981", pts: [48.7, 38.9, 72.0, 89.0, 61.1], dash: false },
      { label: "Diffuse Oblique (ΔPPL +0.372)", color: "#60A5FA", pts: [46.0, 32.2, 64.0, 86.0, 56.6], dash: false },
      { label: "BA-WSC k=32 (mixed super-blocks)", color: "#F59E0B", pts: [40.7, 35.6, 64.0, 87.0, 55.5], dash: true },
      { label: "Q3_K_M baseline", color: "#94A3B8", pts: [42.0, 32.2, 72.0, 84.0, 56.6], dash: true },
    ],
  },
};

const LEDGER_TABLES = {
  p1: {
    headers: [
      { text: "Model (Q8_0, temp = 0.6)" },
      { text: "Benchmark (N)" },
      { text: "Baseline", num: true },
      { text: "Random noise", num: true },
      { text: "BA-WSC (Low/Neg PPL)", num: true },
      { text: "Oblique surgery", num: true },
      { text: "Exact significance (mc_p / cl_p)" },
    ],
    rows: [
      { cells: ["Qwen3-0.6B (Pure GQA)", "MATH-500 (300)", "35.0%", "34.7% (-0.3 pp)", "38.0% (-0.018 PPL)", "<strong>40.7% (+5.7 pp)</strong>", "cl_p = 0.0148 vs Base, 0.0146 vs Rand"] },
      { cells: ["Qwen3-0.6B (OOD / 0-Shot)", "GSM8K / ARC (100 ea)", "71% / 56%", "64% / 62%", "75% / <strong>67% (+11 pp)</strong>", "<strong>80% / 71% (+15 pp)</strong>", "ARC p = 0.0003 (Obl), p = 0.0074 (BA-WSC)"] },
      { cells: ["Qwen3.5-0.8B (Hybrid)", "MATH-500 (150)", "0.7% (1)", "2.0% (3)", "2.0% (+0.028 PPL)", "<strong>6.7% (10, 10x)</strong>", "p = 0.0039 vs Base, 0.0391 vs Rand"] },
      { cells: ["DeepSeek-R1-1.5B (Qwen2)", "MATH-500 (150)", "28.7% (43)", "26.0% (39)", "32.7% (+0.003 PPL)", "<strong>35.3% (53, +6.7 pp)</strong>", "p = 0.0288 vs Rand (-20% wall)"] },
      { cells: ["Llama-3.1-8B (Meta 32L)", "MATH-500 (300)", "46.0% (138)", "48.7% (146)", "<strong>49.7% (#1, +0.050 PPL)</strong>", "48.3% (α=.15 gated)", "bawsc256 pooled N=590: <strong>p = 0.0298</strong>"] },
      { cells: ["Qwen3-8B (Native-RL 36L)", "MATH-500 (300)", "21.7% (65)", "20.7% (62)", "<strong>28.0% (-0.030 PPL!)</strong>", "<strong>29.3% (+7.7 pp)</strong>", "Obl <strong>cl_p = 0.00015</strong>, BA <strong>0.00305</strong> vs Rand"] },
      { cells: ["<strong>5-Model Pooled (Q8_0)</strong>", "<strong>MATH-500 (1,200)</strong>", "29.33%", "29.50% (p = 0.93)", "<strong>33.25% (+3.92 pp)</strong>", "<strong>34.83% (+5.50 pp)</strong>", "<strong>Obl p = 7.20e-7 (cl &lt; 1e-4); BA p = 0.00051</strong>"], cls: "row-win" },
      { cells: ["<strong>5-Model All-Precisions</strong>", "<strong>Q8+Q4+Q3 (2,550)</strong>", "28.20%", "—", "<strong>32.04% (+3.84 pp)</strong>", "<strong>33.06% (+4.86 pp)</strong>", "<strong>Obl p = 3.75e-10; BA p = 6.50e-7</strong>"], cls: "row-win" },
    ],
  },
  crossq: {
    headers: [
      { text: "Method (Llama-8B blk.25, 4096x14336)" },
      { text: "AWQ/GPTQ INT4 (G=128)", num: true },
      { text: "AWQ/GPTQ INT3 (G=128)", num: true },
      { text: "Sym-INT4 (G=128)", num: true },
      { text: "BnB NF4 (G=64, DQ)", num: true },
      { text: "Live CUDA NF4 PPL / MATH", num: true },
    ],
    rows: [
      { cells: ["uncond_a0.6 (Prior WSP)", "0.238 / 0.09323", "0.162 / 0.12739", "0.214 / 0.14517", "0.260 / 0.04388", "—"] },
      { cells: ["sparse64_a1.0 (Takehi-style)", "0.465 / 1.09327", "0.320 / 1.67916", "0.420 / 1.29975", "0.507 / 1.01406", "—"], cls: "row-warn" },
      { cells: ["oblique_a0.35 / a0.25", "0.526 / 0.01322", "0.367 / 0.01825", "0.485 / 0.01818", "0.555 / 0.01326", "+0.8953 PPL / 44.7%"], cls: "row-warn" },
      { cells: ["dormant128_scattered", "0.985 / 0.14492", "0.949 / 0.24861", "0.985 / 0.12855", "0.988 / 0.12175", "—"] },
      { cells: ["BA-WSC k=64 (Match NF4 G=64)", "0.990 / 0.10235", "0.960 / 0.19146", "0.988 / 0.09710", "<strong>0.993 / 0.06950</strong>", "<strong>+0.0445 (20.1x!) / 46.0% (#1)</strong>"], cls: "row-win" },
      { cells: ["<strong>BA-WSC k=128 (Match AWQ G=128!)</strong>", "<strong>0.9949 / 0.000018</strong>", "<strong>0.9772 / 0.000018</strong>", "<strong>0.9931 / 0.000018</strong>", "<strong>0.994 / 0.04868</strong>", "<strong>60,737x–93,286x drop (0.000%!)</strong>"], cls: "row-win" },
      { cells: ["<strong>BA-WSC k=256 (Cor. 1)</strong>", "<strong>0.9950 / 0.000018</strong>", "<strong>0.9774 / 0.000018</strong>", "<strong>0.9931 / 0.000018</strong>", "<strong>0.995 / 0.03413</strong>", "Halves Level-2 DQ floor"] },
    ],
  },
  p2heal: {
    headers: [
      { text: "Precision & arm (Qwen3-0.6B, N = 150)" },
      { text: "PPL (delta)", num: true },
      { text: "Clean-EOS", num: true },
      { text: "p vs quant base", num: true },
      { text: "Timeouts", num: true },
      { text: "Loops", num: true },
      { text: "Copy-90", num: true },
    ],
    rows: [
      { cells: ["Q4_0 baseline (4-bit cliff: -12.0 pp)", "21.866 (0.000)", "35 (23.3%)", "ref", "114", "28", "65/90"] },
      { cells: ["Q4_0 permutation no-op (ba_wsc_noop)", "21.870 (+0.004)", "32 (21.3%)", "0.607", "116", "25", "64/90"] },
      { cells: ["Q4_0 matched random noise", "21.785 (-0.081)", "32 (21.3%)", "0.664", "118", "23", "66/90"] },
      { cells: ["Q4_0 prior unconditional WSP", "22.805 (+0.939)", "38 (25.3%)", "0.581", "110", "25", "65/90"], cls: "row-warn" },
      { cells: ["Q4_0 PQ-BA-WSC heal (quant-native)", "<strong>21.869 (+0.003)</strong>", "<strong>46 (30.7%, +7.3 pp)</strong>", "<strong>0.0347</strong>", "100", "36", "64/90"], cls: "row-win" },
      { cells: ["Q4_0 Oblique surgery (#1, 83% cliff healed)", "22.034 (+0.168)", "<strong>50 (33.3%, +10.0 pp)</strong>", "<strong>0.0041</strong>", "<strong>98</strong>", "41", "64/90"], cls: "row-win" },
      { cells: ["Q3_K_M baseline (3-bit cliff: -22.7 pp)", "26.723 (0.000)", "19 (12.7%)", "ref", "115", "74", "39/90"] },
      { cells: ["Q3_K_M prior unconditional WSP", "<strong>28.924 (+2.202)</strong>", "27 (18.0%)", "0.096", "93", "68", "41/90"], cls: "row-warn" },
      { cells: ["Q3_K_M PQ-Oblique heal (-28% loops)", "26.765 (+0.043)", "30 (20.0%, +7.3 pp)", "0.0266", "85", "<strong>53</strong>", "39/90"] },
      { cells: ["Q3_K_M PQ-BA-WSC heal a = 0.35 (#1 at 3-bit)", "<strong>26.839 (+0.116)</strong>", "<strong>32 (21.3%, +8.7 pp)</strong>", "<strong>0.0044</strong>", "<strong>82</strong>", "60", "40/90"], cls: "row-win" },
    ],
  },
  t1: {
    headers: [
      { text: "Model (target layer, d_ff)" },
      { text: "Method" },
      { text: "Q4_0 cos / col", num: true },
      { text: "Q4_K_M cos / col", num: true },
      { text: "Q3_K_M cos / col", num: true },
      { text: "Peak collateral drop", num: true },
    ],
    rows: [
      { cells: ["Qwen3-0.6B (L20, 3,072)", "sparse64 (Prior WSP)", "0.640 / 0.63272", "0.916 / 0.35082", "0.379 / 2.25724", "1x ref"] },
      { cells: ["Qwen3-0.6B (L20, 3,072)", "BA-WSC k = 256 (Corollary 1)", "<strong>0.9961 / 0.00031</strong>", "<strong>0.99983 / 0.00011</strong>", "<strong>0.99732 / 0.00050</strong>", "<strong>4,514x (Q3_K_M)</strong>"], cls: "row-win" },
      { cells: ["Qwen3.5-0.8B (L19, 3,584)", "sparse64 (Prior WSP)", "0.548 / 0.83424", "0.293 / 3.03570", "0.293 / 3.03570", "1x ref"] },
      { cells: ["Qwen3.5-0.8B (L19, 3,584)", "BA-WSC k = 256 (Corollary 1)", "<strong>0.9962 / 0.00005</strong>", "<strong>0.99739 / 0.00030</strong>", "<strong>0.99739 / 0.00030</strong>", "<strong>16,685x (Q4_0)</strong>"], cls: "row-win" },
      { cells: ["DeepSeek-R1-1.5B (L20, 8,960)", "sparse64 (Prior WSP)", "0.511 / 0.84142", "0.798 / 0.62476", "0.226 / 4.12538", "1x ref"] },
      { cells: ["DeepSeek-R1-1.5B (L20, 8,960)", "BA-WSC k = 256 (Corollary 1)", "<strong>0.99625 / 0.00014</strong>", "<strong>0.99984 / 0.00007</strong>", "<strong>0.99741 / 0.00034</strong>", "<strong>12,133x (2.86% FFN)</strong>"], cls: "row-win" },
      { cells: ["Llama-3.1-8B (L25, 14,336)", "uncond / oblique (75.5% chg)", "0.267 / 0.92879", "0.547 / 0.39566", "0.192 / 2.41345", "1x / 6x"] },
      { cells: ["Llama-3.1-8B (L25, 14,336)", "BA-WSC k = 32 (Theorem 1)", "0.99625 / 0.00020", "0.99634 / 0.04358", "0.99634 / 0.04358", "4,644x (Q4_0)"] },
      { cells: ["Llama-3.1-8B (L25, 14,336)", "BA-WSC k = 256 (Cor. 1, 1.79%!)", "<strong>0.99629 / 0.00019</strong>", "<strong>0.99744 / 0.00030</strong>", "<strong>0.99744 / 0.00030</strong>", "<strong>8,045x unc / 1,319x obl</strong>"], cls: "row-win" },
    ],
  },
};

const GALLERY_FIGURES = [
  { src: "./papers/figures/p1_fig1_greedy_illusion_and_stochastic.png", title: "Paper 1 Fig. 1: Bidirectional Greedy Illusion (0.6B–8.2B) & Echo Trap" },
  { src: "./papers/figures/p1_fig2_universal_layer_anatomy.png", title: "Paper 1 Fig. 2: 5-Model Late-MLP Surge, Qwen3-8B L16 & Virtual Bias b*" },
  { src: "./papers/figures/p1_fig3_ood_and_cross_arch.png", title: "Paper 1 Fig. 3: 5-Model Q8_0 Meta-Analysis (N=1,200) & OOD Transfer" },
  { src: "./papers/figures/p1_fig4_pareto_ppl_vs_acc.png", title: "Paper 1 Fig. 4: 5-Model Accuracy vs. PPL Pareto & Qwen3-8B Multi-Prec" },
  { src: "./papers/figures/p2_fig1_quant_loop_cliff_3models.png", title: "Paper 2 Fig. 1: 4-Scale Quantization-Induced Reasoning Collapse (0.6B–8B)" },
  { src: "./papers/figures/p2_fig2_theorem1_corollary1_3models.png", title: "Paper 2 Fig. 2: 4-Model Real llama-quantize Proof of Theorem 1 & Cor. 1" },
  { src: "./papers/figures/p2_fig5_universal_cross_quantizer_nf4_awq.png", title: "Paper 2 Fig. 3: Universal AWQ/GPTQ/Sym-INT4 & Live CUDA NF4 (20.1x PPL)" },
  { src: "./papers/figures/p2_fig3_pq_healing_matrix_qwen3.png", title: "Paper 2 Fig. 4: 20-Arm Post-Quantization Healing Matrix (Qwen3-0.6B)" },
  { src: "./papers/figures/p2_fig4_double_crossover_2models.png", title: "Paper 2 Fig. 5: Behavioral Proofs — 0.8B/1.5B Crossovers & 8B Cor. 1" },
  { src: "./assets/wsp_simple_infographic.png", title: "Plain-English visual summary of Weight-Space Programming" },
];

// State
let heroModel = "qwen3";
let heroPrec = "high";
let labMode = "scattered";
let labModel = "qwen3";

function setActiveTab(container, attr, value) {
  container.querySelectorAll(".seg-btn").forEach((btn) => {
    const active = btn.dataset[attr] === value;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
}

/* ---------- 1. Hero Workbench ---------- */
function renderHero() {
  const entry = HERO_DATA[heroModel][heroPrec];
  document.getElementById("wb-arch-desc").textContent = entry.desc;
  document.getElementById("wb-verdict").textContent = entry.verdict;
  const wrap = document.getElementById("wb-bars");
  wrap.innerHTML = entry.bars
    .map((b) => {
      const width = Math.max(1.2, Math.min(100, (b.pct / entry.maxPct) * 100));
      return `
        <div class="bar-row">
          <div class="bar-name ${b.nameCls || ""}">${b.name}</div>
          <div class="bar-track"><div class="bar-fill ${b.cls}" style="width:${width.toFixed(1)}%"></div></div>
          <div class="bar-metric"><strong>${b.pct.toFixed(1)}%</strong> · ${b.detail}</div>
        </div>
      `;
    })
    .join("");
}

/* ---------- 2. Evaluation Traps Stage ---------- */
function renderTrap(mode) {
  const d = TRAP_DATA[mode];
  document.getElementById("trap-note").textContent = d.note;
  const stage = document.getElementById("trap-stage");
  stage.innerHTML = d.pairs
    .map((p) => {
      const wa = Math.min(100, (p.aVal / 55) * 100);
      const wb = Math.min(100, (p.bVal / 55) * 100);
      return `
        <div class="trap-pair">
          <div class="trap-pair-head">
            <span class="trap-pair-name">${p.name}</span>
            <span class="trap-pair-delta ${p.deltaCls}">${p.delta}</span>
          </div>
          <div class="dual-track">
            <span>${p.aLabel}</span>
            <div class="dual-bar-bg"><div class="dual-bar-fill" style="width:${wa.toFixed(1)}%;background-color:${p.aColor}"></div></div>
            <strong style="text-align:right">${p.aVal.toFixed(1)}%</strong>
          </div>
          <div class="dual-track">
            <span>${p.bLabel}</span>
            <div class="dual-bar-bg"><div class="dual-bar-fill" style="width:${wb.toFixed(1)}%;background-color:${p.bColor}"></div></div>
            <strong style="text-align:right">${p.bVal.toFixed(1)}%</strong>
          </div>
        </div>
      `;
    })
    .join("");
}

/* ---------- 3. Universal Layer Anatomy SVG ---------- */
function renderAnatomy(key) {
  const d = ANATOMY_DATA[key];
  document.getElementById("anatomy-stat").textContent = d.stat;
  document.getElementById("anatomy-caption").textContent = d.caption;

  const svg = document.getElementById("anatomy-svg");
  const W = 960;
  const H = 250;
  const padL = 52;
  const padR = 18;
  const padT = 22;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxV = Math.max(...d.vals) * 1.1;
  const minV = Math.min(0, ...d.vals) * 1.15;
  const span = maxV - minV;
  const yZero = padT + (maxV / span) * plotH;

  const n = d.vals.length;
  const step = plotW / n;
  const barW = Math.max(8, step * 0.68);

  let out = "";
  [0, 0.5, 1].forEach((f) => {
    const val = maxV * f;
    const y = padT + ((maxV - val) / span) * plotH;
    out += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${f === 0 ? "#94A3B8" : "#E2E8F0"}" stroke-width="${f === 0 ? 1.2 : 1}"/>`;
    out += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#475569" font-size="11.5" font-family="Inter, sans-serif">${val.toFixed(maxV < 1 ? 2 : 1)}</text>`;
  });

  d.vals.forEach((v, i) => {
    const x = padL + i * step + (step - barW) / 2;
    const yVal = padT + ((maxV - v) / span) * plotH;
    const y = Math.min(yVal, yZero);
    const h = Math.max(1.5, Math.abs(yVal - yZero));
    let fill = "#94A3B8";
    if (d.targets.includes(i)) fill = "#1446C8";
    else if (d.special.includes(i)) fill = "#D97706";
    else if (i >= n - 9) fill = "#64748B";

    out += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${fill}"><title>Layer ${i}: MLPProj = ${v.toFixed(4)}</title></rect>`;
    const showLbl = n <= 28 ? (i % 2 === 0 || d.targets.includes(i) || d.special.includes(i)) : (i % 3 === 0 || d.targets.includes(i) || d.special.includes(i));
    if (showLbl) {
      const lblFill = d.targets.includes(i) ? "#1446C8" : (d.special.includes(i) ? "#D97706" : "#475569");
      const lblWt = (d.targets.includes(i) || d.special.includes(i)) ? "700" : "400";
      out += `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${lblFill}" font-weight="${lblWt}" font-size="10.5" font-family="Inter, sans-serif">L${i}</text>`;
    }
  });

  svg.innerHTML = out;
}

/* ---------- 4. Theorem 1 & Corollary 1 Hardware Block Lab ---------- */
const SCATTERED_SLOTS = {
  0: [4, 19],
  1: [11],
  2: [2, 24],
  3: [15],
  4: [7, 29],
  5: [13],
  6: [6, 21],
  7: [27],
};

function renderBlockLab() {
  const grid = document.getElementById("superblock-grid");
  let html = "";
  for (let b = 0; b < 8; b++) {
    let cls = "";
    let status = "Pristine block";
    if (labMode === "scattered") {
      cls = "is-contaminated";
      status = "Mixed scale";
    } else if (labMode === "thm1") {
      if (labModel === "awqnf4") {
        if (b < 4) {
          cls = "is-isolated";
          status = "Dedicated G=128 group";
        } else {
          status = "Bit-identical G=128";
        }
      } else if (b === 0) {
        cls = "is-isolated";
        status = "Dedicated edit block";
      } else {
        status = "Shared K-super-block only";
      }
    } else {
      cls = "is-isolated";
      status = "Full super-block (S = 0)";
    }

    let cells = "";
    for (let j = 0; j < 32; j++) {
      let cCls = "";
      if (labMode === "scattered") {
        cCls = (SCATTERED_SLOTS[b] || []).includes(j) ? "is-edit-bad" : "is-col";
      } else if (labMode === "thm1") {
        cCls = (labModel === "awqnf4" ? b < 4 : b === 0) ? "is-edit" : "";
      } else {
        cCls = "is-edit";
      }
      cells += `<span class="w-cell ${cCls}"></span>`;
    }

    html += `
      <div class="subblock ${cls}">
        <div class="subblock-title"><span>Block ${b} (32 w)</span><span>${status}</span></div>
        <div class="subblock-cells">${cells}</div>
      </div>
    `;
  }
  grid.innerHTML = html;

  const stats = LAB_AUDIT[labModel][labMode];
  const roCos = document.getElementById("ro-cos");
  const roCol = document.getElementById("ro-col");
  const roDrop = document.getElementById("ro-drop");
  roCos.textContent = stats.cos;
  roCol.textContent = stats.col;
  roDrop.textContent = stats.drop;
  document.getElementById("ro-budget").textContent = stats.budget;
  document.getElementById("ro-explain").textContent = stats.explain;

  roCos.className = `readout-value ${stats.good ? "is-good" : "is-bad"}`;
  roCol.className = `readout-value ${stats.good ? "is-good" : "is-bad"}`;
  roDrop.className = `readout-value ${stats.good ? "is-good" : "is-bad"}`;
}

/* ---------- 5. Behavioral Crossover / Corollary 1 SVG ---------- */
function renderCrossover(key) {
  const d = CROSS_DATA[key];
  document.getElementById("cross-caption").textContent = d.caption;
  const svg = document.getElementById("crossover-svg");
  const W = 540;
  const H = 280;
  const padL = 52;
  const padR = 26;
  const padT = 38;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const nX = d.xLabels.length;

  const xPos = (idx) => (nX === 2 ? padL + (idx === 0 ? plotW * 0.16 : plotW * 0.84) : padL + (idx / (nX - 1)) * plotW * 0.84 + plotW * 0.08);
  const yPos = (val) => padT + ((d.yMax - val) / (d.yMax - d.yMin)) * plotH;

  let out = "";
  d.series.forEach((s, idx) => {
    const lx = padL + (idx % 2) * 245;
    const ly = 12 + Math.floor(idx / 2) * 15;
    out += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${s.color}" stroke-width="2.4" ${s.dash ? 'stroke-dasharray="4 3"' : ""}/>`;
    out += `<text x="${lx + 24}" y="${ly + 4}" fill="#CBD5E1" font-size="10.5" font-family="Inter, sans-serif">${s.label}</text>`;
  });

  const ticks = key === "llama8b" ? [30, 50, 70, 90] : (d.zeroLine ? [-5, 0, 5, 10] : [0, 5, 10, 15]);
  ticks.forEach((t) => {
    const y = yPos(t);
    out += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${t === 0 ? "#64748B" : "#1E2E4E"}" stroke-width="${t === 0 ? 1.2 : 1}" ${t === 0 && d.zeroLine ? 'stroke-dasharray="5 4"' : ""}/>`;
    const tLbl = key === "llama8b" ? `${t}%` : (t > 0 && d.zeroLine ? "+" + t : `${t}`);
    out += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#94A3B8" font-size="11.5" font-family="Inter, sans-serif">${tLbl}</text>`;
  });

  d.xLabels.forEach((lbl, i) => {
    const x = xPos(i);
    out += `<text x="${x.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#E2E8F0" font-size="${nX > 3 ? 10.5 : 12}" font-weight="600" font-family="Inter, sans-serif">${lbl}</text>`;
  });

  d.series.forEach((s) => {
    const coords = s.pts.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
    out += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.dash ? 1.7 : 2.8}" ${s.dash ? 'stroke-dasharray="5 4"' : ""} points="${coords}"/>`;
    s.pts.forEach((v, i) => {
      const cx = xPos(i);
      const cy = yPos(v);
      out += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${s.dash ? 4 : 5.2}" fill="${s.color}" stroke="#0B1324" stroke-width="1.5"/>`;
      if (!s.dash) {
        let dy = -11;
        if (key === "deepseek" && s.color === "#60A5FA" && i >= 1) dy = 18;
        else if (key === "qwen35" && s.color === "#60A5FA" && i === 1) dy = 18;
        else if (key === "llama8b" && s.color === "#60A5FA") dy = 17;
        else if (v < 0) dy = 17;
        const labelVal = key === "llama8b" ? `${v.toFixed(1)}%` : (d.zeroLine && v > 0 ? `+${v}` : `${v}`);
        out += `<text x="${cx.toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="middle" fill="${s.color}" font-size="11" font-weight="700" font-family="Inter, sans-serif">${labelVal}</text>`;
      }
    });
  });

  svg.innerHTML = out;
}

/* ---------- 6. Evidence Ledger Tables ---------- */
function renderLedger(key) {
  const t = LEDGER_TABLES[key];
  const thead = t.headers.map((h) => `<th class="${h.num ? "num" : ""}">${h.text}</th>`).join("");
  const tbody = t.rows
    .map((r) => {
      const tds = r.cells
        .map((c, i) => `<td class="${t.headers[i].num ? "num" : ""}">${c}</td>`)
        .join("");
      return `<tr class="${r.cls || ""}">${tds}</tr>`;
    })
    .join("");
  document.getElementById("ledger-table-wrap").innerHTML = `
    <table class="data-table">
      <thead><tr>${thead}</tr></thead>
      <tbody>${tbody}</tbody>
    </table>
  `;
}

/* ---------- 7. Figure Gallery & Lightbox ---------- */
function openLightbox(src, title) {
  const lb = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-img").alt = title;
  document.getElementById("lightbox-title").textContent = title;
  lb.hidden = false;
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  document.getElementById("lightbox").hidden = true;
  document.body.style.overflow = "";
}

function initGallery() {
  const grid = document.getElementById("figure-gallery");
  grid.innerHTML = GALLERY_FIGURES.map(
    (f) => `
      <button class="gallery-item" type="button" data-fig="${f.src}" data-title="${f.title}">
        <img src="${f.src}" alt="${f.title}" loading="lazy">
        <span class="gallery-item-title">${f.title}</span>
      </button>
    `
  ).join("");

  document.querySelectorAll("[data-fig]").forEach((btn) => {
    btn.addEventListener("click", () => openLightbox(btn.dataset.fig, btn.dataset.title));
  });
}

/* ---------- Boot ---------- */
document.addEventListener("DOMContentLoaded", () => {
  const header = document.getElementById("site-header");
  const onScroll = () => header.classList.toggle("is-scrolled", window.scrollY > 18);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  const navToggle = document.getElementById("nav-toggle");
  const nav = document.getElementById("primary-nav");
  navToggle.addEventListener("click", () => {
    const open = nav.classList.toggle("is-open");
    navToggle.setAttribute("aria-expanded", String(open));
  });
  nav.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      nav.classList.remove("is-open");
      navToggle.setAttribute("aria-expanded", "false");
    });
  });

  const heroModelTabs = document.getElementById("hero-model-tabs");
  heroModelTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    heroModel = btn.dataset.model;
    setActiveTab(heroModelTabs, "model", heroModel);
    renderHero();
  });

  const heroPrecTabs = document.getElementById("hero-prec-tabs");
  heroPrecTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    heroPrec = btn.dataset.prec;
    setActiveTab(heroPrecTabs, "prec", heroPrec);
    renderHero();
  });

  const trapTabs = document.getElementById("trap-tabs");
  trapTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setActiveTab(trapTabs, "trap", btn.dataset.trap);
    renderTrap(btn.dataset.trap);
  });

  const anatomyTabs = document.getElementById("anatomy-tabs");
  anatomyTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setActiveTab(anatomyTabs, "anat", btn.dataset.anat);
    renderAnatomy(btn.dataset.anat);
  });

  const labModeTabs = document.getElementById("lab-mode-tabs");
  labModeTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    labMode = btn.dataset.mode;
    setActiveTab(labModeTabs, "mode", labMode);
    renderBlockLab();
  });

  const labModelTabs = document.getElementById("lab-model-tabs");
  labModelTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    labModel = btn.dataset.lmodel;
    setActiveTab(labModelTabs, "lmodel", labModel);
    renderBlockLab();
  });

  const crossTabs = document.getElementById("cross-tabs");
  crossTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setActiveTab(crossTabs, "cross", btn.dataset.cross);
    renderCrossover(btn.dataset.cross);
  });

  const ledgerTabs = document.getElementById("ledger-tabs");
  ledgerTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setActiveTab(ledgerTabs, "ledger", btn.dataset.ledger);
    renderLedger(btn.dataset.ledger);
  });

  document.getElementById("lightbox-backdrop").addEventListener("click", closeLightbox);
  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      const orig = btn.textContent;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Select text to copy";
      }
      setTimeout(() => {
        btn.textContent = orig;
      }, 1600);
    });
  });

  renderHero();
  renderTrap("greedy");
  renderAnatomy("qwen3");
  renderBlockLab();
  renderCrossover("qwen35");
  renderLedger("p1");
  initGallery();
});
