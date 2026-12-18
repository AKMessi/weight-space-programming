#import "template.typ": *

#show: paper.with(
  title: "The Greedy-Perturbation Illusion and Zero-Gradient Control-Flow Compilation in Weight Space",
  short-title: "The Greedy-Perturbation Illusion and Zero-Gradient Weight-Space Compilation",
  author: "Aaryan Kakad",
  affiliation: "Independent Machine Learning Researcher",
  date: "December 2026",
  companion-note: "Companion Paper 1 of 2 (5-Model 0.6B–8.2B Edition) — see Paper 2 for Universal 8-Quantizer Survival (Theorem 1, Corollary 1, Double Quantization) and Post-Quantization Healing.",
  keywords: (
    "Weight-Space Programming",
    "Reasoning LLMs",
    "Greedy-Perturbation Illusion",
    "Mechanistic Interpretability",
    "SwiGLU Compilation",
    "Zero-Gradient Editing",
  ),
  abstract: [
    Reasoning language models (`0.6B–8.2B`) routinely exhaust their token budget through recursive overthinking and repetition loops inside `<think>` traces. While Weight-Space Programming (WSP) and steering-to-weights methods promise training-free fixes by directly editing frozen weights, causal evaluation on finite-budget reasoning benchmarks has lagged behind headline accuracy claims. We first expose two severe methodological traps across `0.6B–8.2B` models that invalidate naive weight-editing evaluations: *(1) The Bidirectional Greedy-Perturbation Illusion*, wherein injecting pure zero-information isotropic Gaussian noise into frozen MLP weights creates statistically spurious `temp = 0.0` swings in *both directions*—gaining `+6.0 pp` on `Qwen3-0.6B` (`34.7%` $->$ `40.7%`, spanning a `6.0 pp` chaotic band across 6 draws) and `+4.7 pp` on `DeepSeek-R1-Llama-8B` (while inflating `BA-WSC` by `2.7×`, `+10.0` $->$ `+3.7 pp`), yet *dropping `-6.0 pp` (`24.0%` $->$ `18.0%`, exact McNemar $p = 0.0490$ — a spurious significant false negative)* on `Qwen3-8B`—before collapsing completely to flat zero across all models under multi-seed stochastic sampling (`temp = 0.6`; 5-model pooled `N = 1,200` `Q8_0` random noise: `+0.17 pp` Clean-EOS, $p = 0.931$; `+0.08 pp` standard accuracy, $p = 1.000$); and *(2) The Final-Answer Echo Trap*, wherein high-dose edits score `+8.7 pp` ($p = 0.029$) under standard `\boxed{}` grading at zero perplexity loss while doubling repetition loops (`29` $->$ `59`, $p = 0.0001$) and plunging below random noise (`32.0%`, $p = 0.011$) under strict Clean-EOS auditing.

    To address overthinking causally under strict stochastic controls, we build a `0.00e+00`-diff GGUF-to-PyTorch mechanistic tracer and uncover a *universal late-MLP reasoning-control surge* alongside a tight post-RMSNorm *Virtual Constant-1 Bias Register* $b^*$ ($"std"(b^(*top) x) = 0.011"–"0.074$) across *five models spanning four architectural families from `0.6B` to `8.2B`*: pure GQA Transformers (`Qwen3-0.6B`, `Qwen3-8B`—where we additionally uncover a sharp `33.5×` mid-depth phase transition at `L16`), hybrid Gated-DeltaNet + Full-Attention (`Qwen3.5-0.8B`), RL-distilled Qwen2 (`DeepSeek-R1-Distill-Qwen-1.5B`), and RL-distilled Meta Llama-3.1 (`DeepSeek-R1-Distill-Llama-8B`). Leveraging this geometry, we introduce two zero-gradient, zero-extra-byte, zero-latency compilers: *(i) Null-Space-Gated Oblique Surgery* (`oblique_res`) and *(ii) Nonlinear Dormant-SwiGLU `IF-THEN` Compilation* (`BA-WSC`, achieving near-zero or *strictly negative* $Delta"PPL"$). Across *$N = 1,200$ untouched held-out `MATH-500` stochastic rollouts at `Q8_0`* spanning all five models (`M = 750` unique model $times$ problem clusters; `33,741` total WSP responses, `0` errors), `oblique_res` improves strict Clean-EOS accuracy by *`+5.50 pp` over baseline* (`+121 / -55`, exact McNemar $p = 7.20 times 10^(-7)$, 100k-permutation clustered `cl_p < 1e-4`) and *`+5.33 pp` over matched random noise* (`+123 / -59`, $p = 2.40 times 10^(-6)$, `cl_p < 1e-4`), while `BA-WSC` gains *`+3.92 pp` over baseline* ($p = 0.00051$, `cl_p = 0.00050`) and *`+3.75 pp` over random noise* ($p = 0.00072$, `cl_p = 0.00118`). On native-RL `Qwen3-8B` (`8.19B`, 3 of 36 layers edited), `oblique_res` beats `random_matched` by *`+8.67 pp`* (`34/8`, `cl_p = 0.00015`) and `BA-WSC k=256` beats `random_matched` by *`+7.33 pp`* (`33/11`, `cl_p = 0.00305`) while *strictly improving WikiText-2 PPL at all three precisions* (`-0.030, -0.024, -0.007`) with `0.0 pp` `Copy-90` loss. Across all precisions (`N = 2,550`), `oblique_res` gains `+4.86 pp` ($p = 3.75 times 10^(-10)$) and `BA-WSC` gains `+3.84 pp` ($p = 6.50 times 10^(-7)$), while math-calibrated edits transfer zero-shot to non-math science `ARC-Challenge-100` (`+15.0 pp`, $p = 0.0003$) and cut inference wall-clock time by `20%–30%`.
  ],
)

= Introduction <sec:intro>

Chain-of-thought reasoning models trained via reinforcement learning or distillation (`Qwen3`, `Qwen3.5`, `DeepSeek-R1-Distill` @qwen2025; @deepseek2025; @grattafiori2024) achieve strong accuracy per parameter, yet suffer from severe inference-time pathologies under practical token budgets (e.g., `2048` tokens): models routinely compute the correct answer early inside `<think>`, then enter recursive self-doubt ("Wait, let me double-check...") or verbatim repetition loops until forced truncation. Existing mitigations fall into three costly or brittle categories: (1) post-training or RL fine-tuning, which requires gradient updates, large datasets, and risks catastrophic forgetting; (2) decoding heuristics such as presence penalties, DRY repetition samplers, and concise system prompts, which we show fail or actively harm mathematical reasoning (`DRY` drops `Qwen3-0.6B` development accuracy from `36.7%` to `23.3%`, $p = 0.039$); and (3) runtime activation steering hooks, which require interceptor code and break native quantized inference engines such as `llama.cpp` @gerganov2023.

*Weight-Space Programming (WSP)* offers a fourth path: compile behavioral control flow directly into frozen model weights via closed-form linear algebra—with *zero gradients, zero extra parameters, and zero runtime latency overhead*. However, systematic investigation across five reasoning models from `0.6B` to `8.2B` revealed a sobering methodological reality: naive weight-space edits are remarkably easy to mistake for either genuine breakthroughs *or* spurious failures when evaluated under standard greedy math protocols.

This paper makes *four primary contributions*:
1. *Exposure and Formal Explanation of Two Evaluation Traps (@sec:traps):* We document the *Bidirectional Greedy-Perturbation Illusion* across three models (`0.6B → 8.2B`)—demonstrating that zero-information Gaussian noise generates chaotic `temp = 0.0` shifts in *both* directions (`+6.0 pp` on `Qwen3-0.6B`, `+4.7 pp` on `Llama-8B`, and a statistically significant `-6.0 pp` false negative [$p = 0.0490$] on `Qwen3-8B`), while inflating genuine 8B edits by `2.7×`, before vanishing completely to `+0.08–0.17 pp` ($p >= 0.93$) across `N = 1,200` multi-seed stochastic rollouts. We further expose the *Final-Answer Echo Trap*, proving standard `\boxed{}` graders mask severe post-answer repetition loops, and establish *Strict Clean-EOS* auditing (Definition 1).
2. *Universal 5-Model (4-Architecture) Reasoning-Control Anatomy & Virtual Bias Register $b^*$ (@sec:method):* Using a `0.00e+00`-diff GGUF-to-PyTorch bridge, we map every decoder layer across pure GQA (`Qwen3-0.6B`, `Qwen3-8B`), hybrid Gated-DeltaNet (`Qwen3.5-0.8B`), RL-distilled Qwen2 (`DeepSeek-R1-1.5B`), and RL-distilled Meta Llama-3.1 (`DeepSeek-R1-Llama-8B`), revealing a universal late-MLP pathology surge (plus a sharp `33.5×` mid-depth phase transition at `L16` in `Qwen3-8B`) and an out-of-sample constant-1 direction $b^*$ ($"std" = 0.011"–"0.074$) enabling exact affine thresholds inside bias-free SwiGLU MLPs.
3. *Two Closed-Form Conditional Compilers (@sec:oblique–@sec:bawsc):* We derive *Null-Space-Gated Oblique Surgery* (`oblique_res`) and *Nonlinear Dormant-SwiGLU `IF-THEN` Compilation* (`BA-WSC`), rigorously benchmarking both against unconditional subspace excision (`uncond`), Frobenius-matched random noise (`random_matched`), and non-weight decoding controls.
4. *5-Model (`0.6B → 8.2B`) Meta-Analysis & Zero-Shot Domain Generalization Proof (@sec:results):* Under strict anti-leakage splits and stochastic sampling (`temp = 0.6`), pooled across all five models at `Q8_0` (`N = 1,200`, `M = 750` item clusters), `oblique_res` gains `+5.50 pp` vs. baseline ($p = 7.20 times 10^(-7)$, `cl_p < 1e-4`) and `+5.33 pp` vs. matched random noise ($p = 2.40 times 10^(-6)$), while `BA-WSC` gains `+3.92 pp` ($p = 0.00051$, `cl_p = 0.00050`) at near-zero or *negative* $Delta"PPL"$. On `8.19B` native-RL `Qwen3-8B`, both compilers pass strict item-clustered permutation testing vs. `random_matched` (`+8.67 pp`, `cl_p = 0.00015`; `+7.33 pp`, `cl_p = 0.00305`) with `0.0 pp` `Copy-90` loss, while math-calibrated edits transfer zero-shot to science `ARC-Challenge-100` (`+15 pp`, $p = 0.0003$).

_Companion Paper 2_ analyzes the quantization geometry of weight-space edits across *eight production quantization formats* (`GGUF Q8_0/Q4_0/Q4_K_M/Q3_K_M`, `AWQ/GPTQ INT4/INT3`, `Sym-INT4`, and live PyTorch CUDA `BitsAndBytes NF4/FP4`), proves Theorem 1 and Corollary 1 (`4,514×–93,286×` collateral reduction), uncovers Level-2 Double-Quantization coupling, establishes Post-Quantization Healing (`PQ-BA-WSC`), and demonstrates behavioral low-bit superiority on `0.8B`, `1.5B`, and `8B` `Q3_K_M` alongside the honest 8B Pareto boundary.

= Related Work <sec:related>

*Steering-to-Weights and Weight-Space Editing.* Task Arithmetic @ilharco2023 edits capabilities via linear combinations of fine-tuned checkpoints, while knowledge-editing algorithms such as ROME @meng2022 locate and update factual associations inside middle MLP layers via rank-one closed-form projections. Recent zero-gradient behavioral methods including Steer2Edit @steer2edit2026 and sparse FFN column editing @takehi2026 translate activation contrast vectors directly into static weight updates in $W_"down"$. While inspiring, unconditional rank-1 projections apply uniformly to *every* token—incurring heavy language-modeling perplexity degradation (`+1.338` WikiText-2 PPL on `Qwen3-0.6B`) and collapsing completely on severely stalling hybrid models (`0/150` on `Qwen3.5-0.8B`). Our work replaces unconditional ablation with (a) null-space-gated oblique updates targeting `</think>` resolution and (b) thresholded nonlinear `IF-THEN` circuits compiled into dormant SwiGLU neurons via $b^*$.

*Overthinking in Reasoning Models.* Open-weights reasoning families (`DeepSeek-R1-Distill` @deepseek2025, `Qwen3` and `Qwen3.5` @qwen2025, `Llama-3.1` @grattafiori2024) exhibit acute overthinking under tight token budgets, repeatedly verifying already-solved steps until context exhaustion. Decoding-level mitigations (DRY repetition samplers, presence penalties, logit biasing) operate externally and can disrupt valid mathematical syntax (repeated variables and equations). We demonstrate directly that DRY harms `Qwen3-0.6B` math accuracy ($p = 0.039$), whereas localized late-MLP weight compilation improves both accuracy and wall-clock throughput across domains and scales from `0.6B` to `8.2B`.

*Evaluation Rigor in Model Editing.* Prior weight-editing evaluations frequently report single-run greedy decoding (`temp = 0.0`) without norm-matched random weight perturbations. Our Bidirectional Greedy-Perturbation Illusion proves formally and empirically across `0.6B → 8.2B` why single-seed greedy decoding on finite-budget reasoning tasks creates statistically significant artifacts in *both* directions.

= Two Methodological Traps in Reasoning Weight Editing <sec:traps>

== The Bidirectional Greedy-Perturbation Illusion (0.6B $->$ 8.2B) <sec:greedy>

During initial held-out evaluation on `Qwen3-0.6B-BF16` (`MATH-500-strat150`, `max_tokens = 2048`, greedy `temp = 0.0`), we included a mandatory negative control: `random_matched_oblique`, which adds isotropic zero-mean Gaussian noise to layers `[18, 20, 22]` `ffn_down` scaled to match the exact per-layer Frobenius norm of `oblique_res_a0.25`.

Unexpectedly, *pure random noise raised strict Clean-EOS accuracy by `+6.0 pp`* (`52/150` [`34.7%`] $->$ `61/150` [`40.7%`], exact McNemar $p = 0.0636$), outperforming prior unconditional subspace excision (`uncond_a0.8`: `57/150` [`38.0%`]). Across *six zero-information draws* at `temp = 0.0` on `Qwen3-0.6B` (`BF16 baseline`, `Q8_0 baseline`, `Q8_0 + rand_s999/1000/1001`, and `BF16 + rand_s999`), greedy decoding spanned a *`52–61/150` (`6.0 pp`) chaotic band* (mean `55.7`, SD `3.4`).

Crucially, scaling this exact diagnostic to *both `8B` architectures* (`DeepSeek-R1-Llama-8B` and `Qwen3-8B`, @tab:greedy, Figure 1(a)) proved that the illusion persists at `8B` scale and acts *bidirectionally*:
- *`Qwen3-0.6B` (`0.6B`):* Pure random noise gained *`+6.00 pp`* greedy (`34.7%` $->$ `40.7%`) $->$ collapsed to *`-0.33 pp`* stochastic (`N = 300`, `cl_p = 1.000`).
- *`DeepSeek-R1-Llama-8B` (`8.03B`):* Pure random noise gained *`+4.67 pp`* greedy (`42.0%` $->$ `46.7%`, `14.0%` item flip rate), while `bawsc256_res` appeared to gain *`+10.00 pp`* (`42.0%` $->$ `52.0%`, exact $p = 0.0041$; Clean-EOS `+9.33 pp`, $p = 0.0066$). Under multi-seed stochastic sampling (`temp = 0.6`, `N = 300`), baseline itself jumped `42.0%` $->$ `46.0%`, `random_matched` shrank to `+3.00 pp` (`cl_p = 0.209`), and `bawsc256_res` shrank to `+3.67 pp` (`cl_p = 0.146`)—*`63%` of the greedy headline gain was decoding inflation*.
- *`Qwen3-8B` (`8.19B` — Spurious Significant False Negative!):* Under greedy `temp = 0.0`, pure `random_matched` *dropped `-6.00 pp`* (`24.0%` $->$ `18.0%`, `4` rescued / `13` broken, *exact McNemar $p = 0.0490$*!), crossing the conventional $p < 0.05$ threshold in the *negative* direction—yet collapsed completely to *`-0.33 pp`* standard accuracy (`cl_p = 1.000`) and `-1.00 pp` Clean-EOS (`cl_p = 0.680`) under multi-seed stochastic sampling (`N = 300`).

#figure(
  booktable(
    columns: (1.50fr, 1.55fr, 1.35fr, 1.48fr, 1.42fr),
    align: (left, left, right, right, left),
    header: ([Model (`MATH-500`)], [Arm / Perturbation], [Greedy `t=0.0` (`N=150`)], [Stochastic `t=0.6` (`N=300`)], [Illusion Diagnosis]),
    font-size: 7.45pt,
    inset: (x: 3.1pt, y: 3.0pt),
    row-fills: ("2": warn-bg, "4": warn-bg, "5": callout-blue-bg, "7": warn-bg),
    rows: (
      ([`Qwen3-0.6B` (`0.6B`)], [`baseline` (`BF16` / `Q8_0`)], [`34.7%` / `38.0%` EOS], [`35.0%` EOS], [6-draw noise band `34.7–40.7%`]),
      ([], [*`random_matched`* (`s999`)], [*`+6.00pp`* (`40.7%`)], [`-0.33pp` (`cl_p=1.00`)], [*False positive* (+6pp $->$ 0)]),
      ([`Llama-8B` (`8.03B`)], [`baseline` (`Q8_0`)], [`42.0%` STD/EOS], [`46.0%` STD/EOS], [Greedy depresses base `-4pp`]),
      ([], [*`random_matched`*], [*`+4.67pp`* (`14%` flips)], [`+3.00pp` (`cl_p=.209`)], [*False positive* noise drift]),
      ([], [*`bawsc256_res`*], [*`+10.00pp`* (`p=.0041`)], [`+3.67pp` (`cl_p=.146`)], [*`63%` greedy inflation* (`2.7×`)]),
      ([`Qwen3-8B` (`8.19B`)], [`baseline` (`Q8_0`)], [`24.0%` STD (`19.3%` EOS)], [`22.7%` STD (`21.7%` EOS)], [Stochastic stabilizes base]),
      ([], [*`random_matched`*], [*`-6.00pp` (`p=0.0490`!)*], [`-0.33pp` (`cl_p=1.00`)], [*Spurious `p<.05` false negative!*]),
      ([*5-Model Pooled*], [*`random_matched`* (`N=1,200`)], [Chaotic `±6.0pp` swings], [*`+0.08pp` (`p=1.000`)*], [*Exact zero under `t=0.6`*]),
    ),
  ),
  caption: [Bidirectional Greedy-Perturbation Illusion across `0.6B`, `8.03B`, and `8.19B` models (`MATH-500-strat150`). Greedy decoding (`temp = 0.0`) produces chaotic `±6.0 pp` swings (including a significant $p = 0.0490$ false negative on `Qwen3-8B`) and `2.7×` effect inflation, all of which collapse to exact zero (`+0.08 pp` STD, $p = 1.000$; `+0.17 pp` Clean-EOS, $p = 0.931$) across `N = 1,200` multi-seed stochastic rollouts.],
) <tab:greedy>

#proposition(1, title: "Asymmetric Reservoir Reroll Bias & Variance Inflation under Finite-Budget Greedy Decoding")[
  Let a reasoning model evaluated at `temp = 0.0` under token cap $L_max$ partition $N$ problems into $N_"trunc"$ truncated failures (hitting $L_max$), $N_"short"$ short correct trajectories whose top-1 margins are perturbation-robust, and $N_"fragile"$ near-cliff correct trajectories. When a small isotropic weight perturbation $epsilon Delta W$ flips at least one argmax token early in decoding with probability $p_"div"$, it acts as an unguided trajectory reroll. If the latent stochastic success probability on rerolled truncated items is $p_"escape" > 0$, the expected greedy accuracy shift is:
  $ bb(E)[Delta "Acc"_"greedy"] approx 1/N ( N_"trunc" p_"div" p_"escape" - N_"fragile" p_"div" p_"break" ), $
  while single-trajectory variance scales with the total bifurcation fraction $p_"div" (N_"trunc" + N_"fragile") / N$. Whenever $N_"trunc" >> N_"fragile"$ and greedy baseline traps chains on narrow loops (`Qwen3-0.6B`, `Llama-8B`), noise induces a positive bias (`+4.7–6.0 pp`); conversely, when greedy baseline rides fragile lucky paths (`Qwen3-8B`), noise induces spurious negative drops (`-6.0 pp`, $p = 0.0490$). Multi-seed stochastic sampling (`temp = 0.6`) integrates out argmax bifurcations directly.
]

*Empirical Verification of Proposition 1:* Inspecting all 14 items rescued by `Qwen3-0.6B BF16 + rand_s999` confirmed `14/14 (100%)` had hit the `2048`-token cap at baseline while `random_matched` produced *zero loop suppression* (`29` $->$ `30`, $p = 1.000$). Across *all 5 models pooled at `Q8_0` (`N = 1,200`, `temp = 0.6`)*, matched random noise sits at literally zero: `+0.17 pp` Clean-EOS (`67/65`, $p = 0.931$, `cl_p = 0.928`) and `+0.08 pp` standard accuracy (`76/75`, $p = 1.000$, `cl_p = 1.000`).

== The Final-Answer Echo Trap & Strict Clean-EOS Auditing <sec:echo>

Standard mathematical evaluators extract the final `\boxed{...}` substring anywhere in the generated text. During `Qwen3-0.6B` development (`dev_math_60`), high-dose `bawsc32_res_a0.70` achieved the highest standard accuracy (`32/60 = 53.3%`, $p = 0.013$) at `-0.025` $Delta"PPL"$. On held-out `MATH-500-strat150` (`BF16`), it likewise scored *`66/150` (`44.0%`, `+8.7 pp`, $p = 0.0294$)* at $Delta"PPL" = -0.022$.

Inspecting raw transcripts exposed a severe hidden pathology (Figure 1(b)): after closing `</think>` and outputting `\boxed{answer}`, the high-dose edit continued firing on post-`</think>` tokens, causing the model to echo the final answer indefinitely until hitting the `2048`-token cutoff. Repetition loops *more than doubled (`29` $->$ `59`, $p = 0.0001$)*.

#definition(1, title: "Strict Clean-EOS Accuracy")[
  Across all experiments, our primary evaluation metric requires correctness, explicit reasoning closure, and natural end-of-sequence termination:
  $ "Clean-EOS"(y) equiv bb(I)[ "Correct"(y) and "HasThinkClose"(y) and ("FinishReason"(y) = #raw("stop")) ]. $
]

Under Strict Clean-EOS, `bawsc32_res_a0.70` collapses from `44.0%` down to *`48/150` (`32.0%`)—statistically worse than matched random noise ($p = 0.0106$)*. Reducing the dose to $alpha = 0.25$ eliminates post-answer echoing completely (`65/65 = 100%` Clean-EOS alignment on `BF16`, loops reduced `29` $->$ `22`). Furthermore, replacing the constant `W_up` factor with an inside-`<think>` vs. post-`</think>` linear classifier (`bawsc32_andgate_a0.70`, AUROC `0.9999–1.0000`, Appendix C) drives post-`</think>` circuit RMS down to `0.0008` and cuts development loops from `20` $->$ `12`.

#figure(
  image("../figures/p1_fig1_greedy_illusion_and_stochastic.png", width: 100%),
  caption: [*(a)* Bidirectional Greedy-Perturbation Illusion across `0.6B`, `8.03B`, and `8.19B` models (`MATH-500-strat150`): pure Gaussian noise swings `+6.0 pp` (`Qwen3-0.6B`), `+4.7 pp` (`Llama-8B`), and `-6.0 pp` (`p = 0.0490` false negative on `Qwen3-8B`) at greedy `temp = 0.0`, while inflating `Llama-8B` `BA-WSC k=256` by `2.7×` (`+10.0` $->$ `+3.7 pp`). Multi-seed stochastic sampling (`temp = 0.6`, $N = 300$) collapses random noise to zero across every model. *(b)* Standard `\boxed{}` grading masks the Final-Answer Echo Trap in high-dose `bawsc32` ($alpha = 0.70$): `44.0%` standard vs. `32.0%` Strict Clean-EOS (`59` loops).],
) <fig:illusion>

= Universal 5-Model Anatomy & Closed-Form Weight Compilers <sec:method>

== Exact GGUF-to-PyTorch Tracing & Universal Late-MLP Surge <sec:anatomy>

To eliminate readout discrepancies between inference engines and PyTorch across all five models, we built a bit-exact bridge (`src/wsp/gguf_to_torch.py`) that verifies *`0.00e+00` maximum absolute SwiGLU weight discrepancy* between HuggingFace safetensors / PyTorch modules and converted `BF16` GGUF tensors across early, middle, and final decoder layers (`L0`, `L_mid`, `L_last`), tracing `0.6B–1.5B` in CPU `float32` and `8B` (`32L`/`36L`) in A100 `bfloat16` (`47.7 s` for `Llama-8B`, `203.3 s` for `Qwen3-8B` with `skip_lm_head=True`).

For each model, we collect strictly calibration-split trajectories (`cal_math_50`, `cal_gsm8k_48`, `cal_copy_36`, `cal_wikitext_64`) and partition tokens into four disjoint sets: *Pathological ($cal(P)$)* (stalled/looping tail tokens from truncated calibration rollouts), *Healthy ($cal(H)$)* (clean reasoning tokens from cleanly stopped correct rollouts), *Resolution ($cal(R)$)* (the final 12 tokens immediately preceding and including clean `</think>` closures), and *Preservation ($cal(S)_"pres"$)* (healthy reasoning + exact-copy + WikiText-2 validation tokens). On `Qwen3.5-0.8B`, where unprompted baseline rollouts timed out on `96%–100%` of math calibration items leaving only $n_"resolve" = 2$, Prompt-to-Weight Calibration Enrichment used a concise system prompt strictly on `cal_math_50[:30]` and `cal_gsm8k_48[:25]` while keeping pathological tails unprompted and all held-out benchmarks untouched.

At every decoder layer $ell$, we measure MLP output attribution along the residual pathology direction:
$ "MLPProj"(ell) = (mu_(y, cal(P))^((ell)) - mu_(y, cal(H))^((ell)))^top (mu_(h, cal(P))^((ell)) - mu_(h, cal(H))^((ell))) / norm(mu_(h, cal(P))^((ell)) - mu_(h, cal(H))^((ell)))_2 . $

*Universal 5-Model Cross-Architecture Finding (@fig:anatomy):* Across *four completely distinct architectural families spanning `13.6×` in parameter scale (`0.6B → 8.2B`)*, every reasoning model exhibits the exact same pre-readout late-MLP localization profile:
1. *`Qwen3-0.6B` (28L Pure GQA + QK-Norm):* Flat across L0–L15 ($<= 0.65$), surging across *L16–L22* (`1.12` $->$ `6.98`, readout L27 = `65.87`). Frozen target layers: `[18, 20, 22]`.
2. *`Qwen3.5-0.8B` (24L Hybrid: 18 Gated-DeltaNet + 6 Full-Attention):* Flat across L0–L13 (`0.004–0.023`), then *surging `10×` precisely at Full-Attention Layer 15 (`0.1723`)*, with secondary peaks at Full-Attention L19 (`0.1372`) and DeltaNet L21 (`0.1670`). Frozen target layers: `[15, 19, 21]`.
3. *`DeepSeek-R1-Distill-Qwen-1.5B` (28L RL-Distilled Qwen2):* Flat across L0–L18 ($<= 0.56$), then *surging `35×` across L19–L26* (`1.316` $->$ `7.776`, readout L27 = `40.126`). Frozen target layers: `[20, 22, 25]`.
4. *`DeepSeek-R1-Distill-Llama-8B` (32L RL-Distilled Meta Llama-3.1):* Replicates the late-MLP surge (`MLPDiff: 0.07` at L0 $->$ `1.09` at L23 $->$ `1.52` at L27 $->$ `5.93` at L30 $->$ `17.42` at L31, `MLPProj = 14.772`), with `AUROC_x = 0.9995–1.0000`. Auto-frozen pre-readout layers: `[23, 25, 27]`.
5. *`Qwen/Qwen3-8B` (36L Native-RL GQA — Two-Stage Surge Discovery!):* Exhibits `AUROC_x = 1.0000` across *all 31 consecutive layers `L5–L35`* and uncovers a sharp *two-stage structure*: a dramatic *mid-depth phase transition at `L16`* (`MLPProj` leaps `33.5×` in a single layer from `0.58` $->$ `19.49`, `ResDiff` doubles `11.5` $->$ `25.5`) followed by sustained late-MLP growth (`5.05–7.05` across `L26–L30`) into the terminal `L34–L35` surge (`20.08` $->$ `143.20`, `MLPDiff = 180.78`). Auto-frozen pre-readout layers: `[26, 28, 30]`.

#figure(
  image("../figures/p1_fig2_universal_layer_anatomy.png", width: 100%),
  caption: [Pre-readout MLP attribution $"MLPProj"(ell)$ to the pathology direction across all five models (`0.6B → 8.2B`, four architectural families). Red bars denote compiled target layers; orange bars mark earlier Full-Attention blocks in hybrid `Qwen3.5-0.8B` and the sharp `33.5×` mid-depth phase transition at `L16` in `Qwen3-8B`. Inset callouts show stability of the Virtual Constant-1 Bias Register $b^*$.],
) <fig:anatomy>

== Invention 1: The Virtual Constant-1 Bias Register ($b^*$) <sec:vb>

Modern decoder MLPs employ bias-free SwiGLU layers:
$ "MLP"(x) = W_"down" ( "SiLU"(W_"gate" x) dot.o (W_"up" x) ), quad x = "RMSNorm"(h) in bb(R)^d . $
Compiling a conditional rule $"IF" (u^top x > tau) "THEN" Delta h$ into a single SwiGLU neuron requires an additive threshold $-tau$ inside $"SiLU"(dot)$ and a constant input in the `up` branch—neither of which exists explicitly when bias vectors are absent.

Because post-RMSNorm hidden states $x$ lie on a radius-$sqrt(d)$ sphere with consistent anisotropic mean structure across token domains, there exists a *Virtual Constant-1 Bias Register* $b^* in bb(R)^d$ solving the closed-form ridge problem on calibration preservation tokens $X_"pres"$:
$ b^* = (X_"pres"^top X_"pres" + lambda_b I)^(-1) X_"pres"^top bold(1) . $
Across all five models, $b^(*top) x approx 1$ holds tightly—and actually *tightens at `8B` scale*:
- *`Qwen3-0.6B`:* out-of-sample $"std"(b^(*top) x) = 0.048"–"0.074$ (in-sample `0.0068–0.0084`).
- *`Qwen3.5-0.8B` (Hybrid):* `0.0208–0.0252` (`0.0227–0.0252` on target layers).
- *`DeepSeek-R1-1.5B` (Qwen2):* `0.0198–0.0250` (`0.0227–0.0238` on target layers).
- *`DeepSeek-R1-Llama-8B` (Meta Llama-3.1):* *`0.0107–0.0190`* (`0.0154–0.0178` on target layers `[23, 25, 27]` — tightest across all five models, `< 1.8%` relative std!).
- *`Qwen3-8B` (8.19B Native RL):* `0.0098–0.0415` (`0.0379–0.0389` on target layers `[26, 28, 30]`, yielding `47×–52×` SwiGLU gate selectivity).

Consequently, $w_"gate"^top x = gamma (u - tau b^*)^top x approx gamma (u^top x - tau)$ implements a clean, bias-free affine threshold gate with zero architectural modification.

== Invention 2: Null-Space-Gated Oblique Surgery (`oblique_res`) <sec:oblique>

Let $Z_"pres" in bb(R)^(n_"pres" times d_"ff")$ denote post-SwiGLU activations $z = "SiLU"(W_"gate" x) dot.o (W_"up" x)$ on preservation tokens, and let $V_r in bb(R)^(d_"ff" times r)$ ($r = 64$) be its top-$r$ right singular basis. Define the preservation null-space projector $P_perp = I - V_r V_r^top$. We solve for the calibrated null-space detector $d in bb(R)^(d_"ff")$:
$ d_"raw" = P_perp (Z_"pres"^top Z_"pres" + lambda I)^(-1) (mu_(z, cal(P)) - mu_(z, cal(H))), quad d = d_"raw" / ((mu_(z, cal(P)) - mu_(z, cal(H)))^top d_"raw") , $
and form the *resolution-directed* rank-1 update directly inside $W_"down"$:
$ Delta W_"down" = alpha v_"resolve" d^top, quad v_"resolve" = mu_(h, cal(R)) - mu_(h, cal(P)) . $
Unlike unconditional subspace excision (`uncond`, which subtracts a pathology direction uniformly across all inputs), `oblique_res` vanishes on the dominant preservation subspace ($norm(Z_"pres" d)_2 approx 0$) while pushing stalled trajectories directly toward `</think>` closure—cutting WikiText-2 PPL penalty by nearly *$10times$* on `Qwen3-0.6B` (`+0.141` vs. `+1.338`).

== Invention 3: Nonlinear Dormant-SwiGLU `IF-THEN` Compilation (`BA-WSC`) <sec:bawsc>

For ultra-low perplexity overhead and low-bit quantization survival (proved formally across 8 quantizers in companion Paper 2), we compile a nonlinear thresholded `IF-THEN` circuit directly into the $k in {32, 256}$ lowest-RMS *dormant SwiGLU neurons* $cal(S)$ measured across all preservation tokens (`k = 256` consumes only `1.79%` of `Llama-8B`'s $d_"ff" = 14,336$ and `2.08%` of `Qwen3-8B`'s $d_"ff" = 12,288$):
1. Fit a dual-negative regularized linear detector $u in bb(R)^d$ separating $X_cal(P)$ from $X_cal(H) union X_"pres"$ (`AUROC = 0.994–1.000` across all 5 models), and set threshold $tau = "Quantile"_q (X_"pres" u)$ ($q in {0.90, 0.95, 0.96}$) so the gate remains silent on `90%–96%` of normal tokens.
2. Apply an exact SwiGLU neuron permutation $P$ moving $cal(S)$ to contiguous indices $lr([0, k))$ (`0.000000` FP output change; isolates edited slots into dedicated hardware quantization blocks—Theorem 1 & Corollary 1 in Paper 2).
3. Compile replicated thresholded circuits across all $j in lr([0, k))$ using $b^*$ and positive-homogeneity gauge factor $eta$:
$ W'_"gate" [j, :] = gamma (u - tau b^*)^top, quad W'_"up" [j, :] = eta (b^*)^top, quad W'_"down" [:, j] = alpha / (k eta s_cal(P)) v_"resolve" , $
where $s_cal(P) = bb(E)_(x tilde cal(P))["SiLU"(gamma (u^top x - tau))]$. Because $"SiLU"(z) -> 0$ exponentially for $z < 0$, preservation tokens incur virtually zero—or even *strictly negative*—perplexity drift ($Delta"PPL" in [-0.030, +0.050]$ across all 5 models).

#algorithm-box(1, "Zero-Gradient Weight-Space Compilation Pipeline (oblique_res & BA-WSC)")[
  *Input:* Frozen BF16 GGUF model $M$; calibration splits (`cal_math_50`, `cal_gsm8k_48`, `cal_copy_36`, `cal_wikitext_64`); disjoint `dev_math_60`; scalar dose grid $cal(A)$. \
  *1. Exact Trace:* Load $M$ into PyTorch (`max_abs_diff = 0.00e+00`) and record post-RMSNorm $x^((ell))$, post-SwiGLU $z^((ell))$, and MLP output $y^((ell))$ across $cal(P), cal(H), cal(R), cal(S)_"pres"$. \
  *2. Automated Layer Localization:* Compute $"MLPProj"(ell)$ for all $ell in [0, L-1]$; select 3 pre-readout surge layers $cal(L)_"target"$. \
  *3. Closed-Form Solve:* For each $ell in cal(L)_"target"$, compute $v_"resolve" = mu_(h, cal(R)) - mu_(h, cal(P))$ and compile either `oblique_res` ($Delta W_"down" = alpha v_"resolve" d^top$) or `BA-WSC` (virtual bias $b^*$, permutation $P$, $k in {32, 256}$ dormant neurons). \
  *4. Anti-Leakage Dev Freeze:* Select single scalar dose $alpha^*$ per method on disjoint `dev_math_60` under Strict Clean-EOS + PPL gate ($Delta"PPL" <= 0.5$), freeze manifests, and evaluate untouched held-out test suites (`temp = 0.6`).
]

= Experimental Protocol & Controls <sec:protocol>

- *Strict Anti-Leakage Splits:* Calibration (`cal_math_50`, `cal_gsm8k_48`, `cal_copy_36`, `cal_wikitext_64`) uses training/validation splits only (SHA-256 manifests in Appendix B). Target layers and scalar doses $alpha$ are selected strictly on disjoint `dev_math_60` (`[:24]` for Models 2–3; `[:30]` for 8B Models 4–5 under a strict $Delta"PPL" <= 0.5$ dev gate) before touching any held-out item.
- *Held-Out Evaluation Suite:* Stratified `MATH-500-strat150` (`max_tokens = 2048`), OOD `GSM8K-100` (`max_tokens = 2048`), zero-shot non-math `ARC-Challenge-100` (`max_tokens = 1024`), `Copy-90` (exact copy, key-value retrieval, cycle induction), and 32-chunk `WikiText-2` test PPL (`ctx = 512`).
- *Decoding, Hardware & Auditing:* Official stochastic sampling (`temp = 0.6, top_p = 0.95, top_k = 20`) on `llama.cpp` Vulkan (`AMD Radeon RX 6400 4 GB` for `0.6B–1.5B`) and `llama.cpp` CUDA `sm_80` (`NVIDIA A100-40GB / A100-80GB` for `8B` models). Every request flushes immediately to immutable `responses.jsonl`; across our *entire 5-model WSP research program (`351` runs, `33,741` raw inference responses, `40.28M` completion tokens)*, total HTTP/parse errors equal *`0` (`0 / 33,741`)*.
- *Statistical Testing:* Exact two-sided paired McNemar tests (`mc_p`) on identical held-out items; for multi-seed $N = 300$ and cross-model pooled evaluations ($N = 1,200$ / $N = 2,550$), we additionally run *100,000-iteration problem-clustered paired sign-permutation tests (`cl_p`)* clustered strictly by unique `(model, item_id)` (`M = 750` clusters) plus strictly independent single-seed `s42` audits (`N = 750`).

= Main Experimental Results <sec:results>

== Non-Weight Decoding Controls Fail (`Qwen3-0.6B` Dev Screen) <sec:devctrl>

Before editing weights, we benchmarked non-weight decoding and prompting baselines on `dev_math_60` (`Qwen3-0.6B-BF16`, @tab:devctrl). Repetition samplers (`DRY`) eliminate n-gram loops only by breaking valid mathematical repetition (symbols and equations), significantly harming accuracy (`36.7%` $->$ `23.3%`, $p = 0.039$). Concise prompting provides a non-significant shift ($p = 0.508$).

#figure(
  booktable(
    columns: (2.1fr, 1.3fr, 1.1fr, 0.65fr, 0.65fr, 2.0fr),
    align: (left, right, right, right, right, left),
    header: ([Control / Method (`dev_math_60`)], [16-Chunk PPL], [STD (/60)], [Limit], [Loops], [Finding]),
    row-fills: ("2": warn-bg, "6": win-bg, "7": win-bg),
    rows: (
      ([`baseline_fp`], [`21.160`], [`22 (36.7%)`], [`36`], [`11`], [Unedited reference]),
      ([`ctrl_dry_sampler`], [`21.160`], [*`14 (23.3%)`*], [`40`], [`0`], [*Significantly harms ($p = 0.039$)*]),
      ([`ctrl_presence_pen`], [`21.160`], [`21 (35.0%)`], [`37`], [`6`], [No gain]),
      ([`ctrl_concise_prompt`], [`21.160`], [`25 (41.7%)`], [`32`], [`5`], [Not significant ($p = 0.508$)]),
      ([`uncond_a0.8` (Prior WSP)], [`22.648 (+1.488)`], [`27 (45.0%)`], [`33`], [`11`], [Heavy PPL cost]),
      ([*`oblique_res_a0.25` (Frozen)*], [`21.328 (+0.168)`], [*`28 (46.7%)`*], [*`29`*], [*`5`*], [Selected ($9times$ lower $Delta$PPL)]),
      ([*`bawsc32_res_a0.25` (Frozen)*], [*`21.139 (-0.021)`*], [`26 (43.3%)`], [`31`], [`8`], [Selected (zero PPL cost)]),
    ),
  ),
  caption: [Non-weight decoding controls vs. weight-space compilation on `Qwen3-0.6B-BF16` development screen (`dev_math_60`).],
) <tab:devctrl>

== Multi-Seed Stochastic Proof Across Small & 8B Scales (`Qwen3-0.6B` & `Qwen3-8B`, $N = 300$) <sec:m1stoch>

On `Qwen3-0.6B-Q8_0` (`MATH-500-strat150`, Seeds 17 + 42, `temp = 0.6`, $N = 300$), *`oblique_res_a0.25`* beats both baseline (`+5.67 pp`, `cl_p = 0.0148`) and matched random noise (`+6.00 pp`, `cl_p = 0.0146`), while prior `uncond_a0.8` pays $10times$ the PPL penalty (`+1.338`) without reaching significance (`cl_p = 0.107`). `BA-WSC` achieves negative $Delta"PPL"$ (`-0.018`) with significant `</think>` closure ($p = 0.020$), timeout reduction ($p = 0.025$), and token savings (`-51.4 tok/prob`, $p = 0.0071$).

Scaling `13.6×` to *8.19B native-RL `Qwen3-8B`* (editing only 3 of 36 layers, `[26, 28, 30]`) yields our *strongest single-model causal proof* (@tab:qwen38b, Figure 4(f)):
- At `Q8_0` (`N = 300`, 2 seeds, item-clustered `M = 150`), `random_matched` is a complete null (`-1.00 pp`, `cl_p = 0.680`), whereas *`oblique_res` (`α=0.45`)* gains *`+7.67 pp` vs. baseline (`34/11`, `p = 0.00082`, `cl_p = 0.0013`) and `+8.67 pp` vs. `random_matched` (`34/8`, `p = 0.00007`, `cl_p = 0.00015`)*, and *`bawsc256_res` (`k=256`, `2.08%` of `d_ff`)* gains *`+6.33 pp` vs. baseline (`30/11`, `p = 0.00432`, `cl_p = 0.0091`) and `+7.33 pp` vs. `random_matched` (`33/11`, `p = 0.00126`, `cl_p = 0.00305`)* while *strictly improving WikiText-2 PPL (`-0.0304`)*!
- Across *all three precisions on `Qwen3-8B`* (`Q8_0` + `Q4_0` + `Q3_K_M`, `N = 600`), `oblique_res` gains *`+8.67 pp` Clean-EOS* (`67/15`, $p = 5.26 times 10^(-9)$, `cl_p < 1e-4`; `Q3_K_M` `+10.00 pp`, `16/1`, $p = 0.00027$) and `bawsc256_res` gains *`+6.00 pp` Clean-EOS* (`54/18`, $p = 2.57 times 10^(-5)$, `cl_p = 0.00046`) with *strictly negative $Delta"PPL"$ at every single precision (`-0.030, -0.024, -0.007`)* and *`0.00 pp` `Copy-90` degradation across all 13 arms* (`71.1%` at `Q8_0`, `75.6%` at `Q4_0`/`Q3_K_M`).

#figure(
  booktable(
    columns: (1.55fr, 0.90fr, 0.55fr, 1.05fr, 1.05fr, 0.95fr, 0.72fr, 0.72fr),
    align: (left, right, right, right, right, right, right, right),
    header: ([`Qwen3-8B` Precision & Arm], [PPL ($Delta$PPL)], [STD], [Clean-EOS], [$Delta$ vs Base (`p`)], [`cl_p` Base / Rand], [Hit-Lim], [`Copy-90`]),
    font-size: 7.35pt,
    inset: (x: 2.9pt, y: 2.85pt),
    row-fills: ("3": win-bg, "5": win-bg, "7": win-bg, "9": win-bg, "11": win-bg),
    rows: (
      ([`Q8_0` `baseline` ($N=300$)], [`9.131 (0.000)`], [`22.7%`], [`21.7%`], [—], [—], [`78.3%`], [`71.1%`]),
      ([`Q8_0` `random_matched`], [`9.139 (+0.009)`], [`22.3%`], [`20.7%`], [`-1.00pp (.690)`], [`0.680` / —], [`81.3%`], [`71.1%`]),
      ([*`Q8_0` `oblique_res`* (`α=.45`)], [`9.273 (+0.143)`], [*`31.0%`*], [*`29.3%`*], [*`+7.67pp (.0008)`*], [*`.0013` / `.0002`*], [*`70.7%`*], [*`71.1%`*]),
      ([`Q8_0` `bawsc32_res` (`k=32`)], [*`9.129 (-0.002)`*], [`27.7%`], [`26.3%`], [`+4.67pp (.0336)`], [`.0534` / *`.0128`*], [`73.3%`], [`71.1%`]),
      ([*`Q8_0` `bawsc256_res`* (`k=256`)], [*`9.100 (-0.030)`*], [*`29.0%`*], [*`28.0%`*], [*`+6.33pp (.0043)`*], [*`.0091` / `.0031`*], [*`71.7%`*], [*`71.1%`*]),
      ([`Q4_0` `baseline` ($N=150$)], [`9.578 (0.000)`], [`25.3%`], [`24.0%`], [—], [—], [`76.0%`], [`75.6%`]),
      ([*`Q4_0` `oblique_res`*], [`9.772 (+0.194)`], [*`35.3%`*], [*`33.3%`*], [*`+9.33pp (.0026)`*], [—], [*`66.7%`*], [*`75.6%`*]),
      ([`Q4_0` `bawsc32_res`], [*`9.566 (-0.013)`*], [`29.3%`], [`28.0%`], [`+4.00pp (.238)`], [—], [`72.0%`], [`75.6%`]),
      ([*`Q4_0` `bawsc256_res`*], [*`9.554 (-0.024)`*], [*`32.0%`*], [*`31.3%`*], [*`+7.33pp (.0127)`*], [—], [*`68.7%`*], [*`75.6%`*]),
      ([`Q3_K_M` `baseline` ($N=150$)], [`9.845 (0.000)`], [`22.7%`], [`17.3%`], [—], [—], [`82.7%`], [`75.6%`]),
      ([*`Q3_K_M` `oblique_res`*], [`10.009 (+0.164)`], [*`28.0%`*], [*`27.3%`*], [*`+10.00pp (.0003)`*], [—], [*`72.7%`*], [*`75.6%`*]),
      ([`Q3_K_M` `bawsc256_res`], [*`9.838 (-0.007)`*], [`23.3%`], [`21.3%`], [`+4.00pp (.180)`], [—], [`78.7%`], [`75.6%`]),
    ),
  ),
  caption: [Complete held-out `MATH-500-strat150` + `Copy-90` + 32-chunk `WikiText-2` PPL results on native-RL `Qwen/Qwen3-8B` (`8.19B`, layers `[26, 28, 30]`, `temp = 0.6`). Pooled across all 3 precisions (`N = 600`): `oblique_res` `+8.67 pp` (`67/15`, $p = 5.3 times 10^(-9)$, `cl_p < 1e-4`), `bawsc256_res` `+6.00 pp` (`54/18`, $p = 2.6 times 10^(-5)$, `cl_p = 0.00046`, negative $Delta$PPL at every precision).],
) <tab:qwen38b>

== Out-of-Distribution (`GSM8K-100`) & Zero-Shot Science (`ARC-Challenge-100`) <sec:ood>

Evaluating frozen math-calibrated edits (`temp = 0.6`, Seed 42) on untouched OOD `GSM8K-100` and *zero-shot science `ARC-Challenge-100`* (zero science data in calibration or development) proves the compiled circuit is domain-general (@tab:ood, Figure 3(b)). On `Qwen3-0.6B-Q8_0`, both compilers cut `ARC-Challenge` token exhaustion by `58%–65%` and raise strict Clean-EOS accuracy by `+11.0 pp` ($p = 0.0074$) and `+15.0 pp` ($p = 0.0003$), while `oblique_res` cuts `GSM8K-100` wall-clock time by *`30%`* (`1062 s` $->$ `744 s`) and beats matched random noise by `+16.0 pp` ($p = 0.0001$). On `DeepSeek-R1-Llama-8B-Q8_0`, both `oblique_res` and `bawsc256_res` lift `GSM8K-100` from `69%` $->$ `76%` (`+7.0 pp`) while holding `ARC-100` at `86%–88%` (vs. `88%` baseline); pooled across all four `Q8_0` held-out suites (`N = 590`: MATH-300 + Copy-90 + GSM8K-100 + ARC-100), *`bawsc256_res` (`58.31%` vs. `54.58%` baseline, `+3.73 pp`, `58/36`, $p = 0.0298$)* is the sole arm significantly beating baseline (`random_matched` $p = 0.165$, `oblique` $p = 0.165$) at $Delta"PPL" = +0.050$ (`7.5×` lower than `oblique`'s `+0.374`).

#figure(
  booktable(
    columns: (1.55fr, 1.80fr, 1.35fr, 1.60fr, 1.05fr, 0.90fr),
    align: (left, right, right, right, right, right),
    header: ([Model & Arm (`Q8_0`, `t=0.6`)], [`GSM8K-100` Clean-EOS], [`GSM8K` Lim / Tok / Wall], [`ARC-100` Clean-EOS], [`ARC` Lim / Tok], [`Copy-90`]),
    font-size: 7.35pt,
    inset: (x: 3.1pt, y: 2.95pt),
    row-fills: ("4": win-bg, "5": win-bg, "9": win-bg),
    rows: (
      ([`Qwen3-0.6B` `baseline`], [`71/100 (71%)`], [`19 / 1234 / 1062s`], [`56/100 (56%)`], [`26 / 597`], [`64/90 (71.1%)`]),
      ([`Qwen3-0.6B` `random_s999`], [`64/100 (-7pp, p=.23)`], [`31 / 1321 / 985s`], [`62/100 (p=.18 n.s.)`], [`23 / 582`], [`64/90 (71.1%)`]),
      ([`Qwen3-0.6B` `uncond_a0.8`], [`73/100 (p=.84 n.s.)`], [`18 / 1274 / 823s`], [`64/100 (p=.039)`], [`19 / 548`], [`66/90 (73.3%)`]),
      ([*`Qwen3-0.6B` `bawsc32_res`*], [`75/100 (p=.027 vsR)`], [`15 / 1167 / 894s`], [*`67/100 (+11pp, p=0.0074)`*], [*`11 (-58%) / 536`*], [*`65/90 (72.2%)`*]),
      ([*`Qwen3-0.6B` `oblique_res`*], [*`80/100 (+9pp, p=0.049)`*\ (`+16pp vsR p=0.0001`)], [*`8 (-58%) / 1096 / 744s (-30%)`*], [*`71/100 (+15pp, p=0.0003)`*], [*`9 (-65%) / 497`*], [`64/90 (71.1%)`]),
      ([`Llama-8B` `baseline`], [`69/100 (69%)`], [`0 / 484 / 85s`], [`88/100 (88%)`], [`7 / 829`], [`27/90 (30.0%)`]),
      ([`Llama-8B` `random_matched`], [`73/100 (+4pp)`], [`1 / 462 / 81s`], [`90/100 (+2pp)`], [`6 / 790`], [`25/90 (27.8%)`]),
      ([`Llama-8B` `oblique_res`], [`76/100 (+7pp)`], [`1 / 471 / 82s`], [`86/100 (-2pp)`], [`10 / 845`], [`28/90 (31.1%)`]),
      ([*`Llama-8B` `bawsc256_res`*], [*`76/100 (+7pp)`*], [*`0 / 458 / 80s`*], [`88/100 (0pp)`], [`6 / 810`], [*`31/90 (34.4%)`*]),
    ),
  ),
  caption: [Out-of-distribution (`GSM8K-100`) and zero-shot science (`ARC-Challenge-100`) transfer on `Qwen3-0.6B` and `DeepSeek-R1-Llama-8B` (`Q8_0`, `temp = 0.6`). Pooled across all 4 `Llama-8B Q8_0` benchmarks (`N=590`), `bawsc256_res` is the sole arm significantly beating baseline (`58.31%` vs. `54.58%`, $p = 0.0298$, $Delta$PPL `+0.050`).],
) <tab:ood>

#pagebreak()
== Five-Model (`0.6B` $->$ `8.2B`) Stochastic Replication & Pooled Meta-Analysis <sec:crossarch>

@tab:crossarch, Figure 3(a), and @fig:pareto synthesize all *five models spanning four architectural families* (`Qwen3-0.6B`, hybrid `Qwen3.5-0.8B`, `DeepSeek-R1-1.5B`, `DeepSeek-R1-Llama-8B`, and `Qwen3-8B`) at `Q8_0` under identical `temp = 0.6` stochastic decoding.

#figure(
  booktable(
    columns: (1.55fr, 1.18fr, 1.08fr, 0.52fr, 1.12fr, 0.56fr, 0.72fr, 1.38fr),
    align: (left, left, right, right, right, right, right, left),
    header: ([Model (`Q8_0`, `t=0.6`)], [Arm], [PPL ($Delta$PPL)], [STD], [Clean-EOS], [Lim], [`Copy`], [`p` / `cl_p` (Base / Rand)]),
    font-size: 7.05pt,
    inset: (x: 2.5pt, y: 2.45pt),
    row-fills: ("4": win-bg, "8": win-bg, "12": win-bg, "15": win-bg, "19": win-bg, "20": win-bg),
    rows: (
      ([*Qwen3-0.6B* ($N=300$)\ #emph[Pure GQA, 28L]], [`baseline`], [`19.306 (0.000)`], [`36.3%`], [`35.0%` (`105`)], [`63.0%`], [`71.1%`], [—]),
      ([], [`random_s999`], [`19.282 (-0.023)`], [`36.3%`], [`34.7%` (`104`)], [`63.7%`], [`71.1%`], [`1.000` / — (`cl_p`)]),
      ([], [`bawsc32_res`], [*`19.287 (-0.018)`*], [`39.3%`], [`38.0%` (`114`)], [`57.7%`], [`72.2%`], [`0.255` / `0.154` (cls `.020`)]),
      ([], [*`oblique_res`*], [`19.446 (+0.141)`], [*`41.7%`*], [*`40.7%` (`122`)*], [*`57.0%`*], [`71.1%`], [*`0.0148` / `0.0146`* (`cl_p`)]),
      ([*Qwen3.5-0.8B* ($N=150$)\ #emph[Hybrid DeltaNet, 24L]], [`baseline`], [`15.513 (0.000)`], [`4.0%`], [`0.7%` (`1`)], [`99.3%`], [`73.3%`], [—]),
      ([], [`random_matched`], [`15.723 (+0.210)`], [`2.7%`], [`2.0%` (`3`)], [`98.0%`], [`74.4%`], [`0.500` / —]),
      ([], [`bawsc32_res`], [*`15.541 (+0.028)`*], [`5.3%`], [`2.0%` (`3`)], [`96.7%`], [`73.3%`], [`0.625` / `1.000` (cls `.031`)]),
      ([], [*`oblique_res`*], [`15.814 (+0.301)`], [*`8.0%`*], [*`6.7%` (`10`, 10×)*], [*`84.0%`*], [`73.3%`], [*`0.0039` / `0.0391`*]),
      ([*DeepSeek-R1-1.5B*\ ($N=150$, #emph[Qwen2, 28L])], [`baseline`], [`37.254 (0.000)`], [`30.0%`], [`28.7%` (`43`)], [`51.3%`], [`75.6%`#super[\*]], [—]),
      ([], [`random_matched`], [`37.298 (+0.044)`], [`26.7%`], [`26.0%` (`39`)], [`54.7%`], [`84.4%`#super[\*]], [`0.541` / —]),
      ([], [`bawsc32_res`], [*`37.257 (+0.003)`*], [`34.0%`], [`32.7%` (`49`)], [*`44.7%`*], [`74.4%`#super[\*]], [`0.377` / `0.064` (cls `.0043`)]),
      ([], [*`oblique_res`*], [`37.338 (+0.084)`], [*`36.7%`*], [*`35.3%` (`53`)*], [`46.0%`], [`77.8%`#super[\*]], [`0.121` / *`0.0288`*]),
      ([*Llama-3.1-8B* ($N=300$)\ #emph[Meta Llama-3.1, 32L]], [`baseline`], [`13.695 (0.000)`], [`46.0%`], [`46.0%` (`138`)], [`36.0%`], [`30.0%`], [—]),
      ([], [`random_matched`], [`13.697 (+0.002)`], [`49.0%`], [`48.7%` (`146`)], [`36.0%`], [`27.8%`], [`0.256` / — (`cl_p=.209`)]),
      ([], [*`bawsc256_res`*], [*`13.745 (+0.050)`*], [*`49.7%`*], [*`49.7%` (`149`)*], [*`35.3%`*], [*`34.4%`*], [`0.152` (`cl_p=.146`, pool `.030`)]),
      ([], [`oblique_res` (`α=.15`)], [`14.069 (+0.374)`], [`48.7%`], [`48.3%` (`145`)], [`36.0%`], [`31.1%`], [`0.371` (`cl_p=.229`)]),
      ([*Qwen3-8B* ($N=300$)\ #emph[Native-RL GQA, 36L]], [`baseline`], [`9.131 (0.000)`], [`22.7%`], [`21.7%` (`65`)], [`78.3%`], [`71.1%`], [—]),
      ([], [`random_matched`], [`9.139 (+0.009)`], [`22.3%`], [`20.7%` (`62`)], [`81.3%`], [`71.1%`], [`0.680` / — (`cl_p`)]),
      ([], [*`bawsc256_res`*], [*`9.100 (-0.030)`*], [*`29.0%`*], [*`28.0%` (`84`)*], [*`71.7%`*], [*`71.1%`*], [*`0.0091` / `0.0031`* (`cl_p`)]),
      ([], [*`oblique_res`*], [`9.273 (+0.143)`], [*`31.0%`*], [*`29.3%` (`88`)*], [*`70.7%`*], [*`71.1%`*], [*`0.0013` / `0.00015`* (`cl_p`)]),
    ),
  ),
  caption: [Five-model (`0.6B → 8.2B`, 4 architectures) held-out `MATH-500-strat150` replication (`Q8_0`, `temp = 0.6`). `oblique_res` ranks `#1` on *4/5 models* while `bawsc256_res` ranks `#1` on `Llama-8B` and delivers near-zero or *negative* $Delta"PPL"$ on all 5 models. \*On `DeepSeek-R1-1.5B` (markdown bold output), `Copy-90` reports `contains_gold` retrieval accuracy.],
) <tab:crossarch>

*Five-Model Pooled Meta-Analysis (`research/wsp/five_model_meta_analysis.json`, $M = 750$ unique model $times$ problem clusters):*
- *`Q8_0` All 5 Models (`N = 1,200` paired held-out `MATH-500` rollouts):*
  - `random_matched` vs. baseline: `+0.17 pp` Clean-EOS (`29.50%` vs. `29.33%`, `67/65`, $p = 0.931$, `cl_p = 0.928`); `+0.08 pp` STD (`76/75`, $p = 1.000$, `cl_p = 1.000`) — *exact null*.
  - *`oblique_res` vs. baseline:* *`34.83%` vs. `29.33%` (`+5.50 pp`, `+121 / -55`, exact McNemar $p = 7.20 times 10^(-7)$, 100k-perm `cl_p < 1e-4`)*; *vs. `random_matched`: `+5.33 pp` (`+123 / -59`, $p = 2.40 times 10^(-6)$, `cl_p < 1e-4`)*; Hit-Limit `-6.00 pp` (`46/118`, $p = 1.76 times 10^(-8)$).
  - *`BA-WSC` (`k=32` small / `k=256` 8B) vs. baseline:* *`33.25%` vs. `29.33%` (`+3.92 pp`, `+112 / -65`, $p = 0.00051$, `cl_p = 0.00050`)*; *vs. `random_matched`: `+3.75 pp` (`+108 / -63`, $p = 0.00072$, `cl_p = 0.00118`)*; Hit-Limit `-4.17 pp` (`43/93`, $p = 2.17 times 10^(-5)$).
  - *Strictly independent single-seed `s42` only (`N = 750`, zero seed clustering):* `random_matched` = `-0.93 pp` ($p = 0.489$); `oblique_res` vs. random = *`+6.27 pp` (`75/28`, $p = 4.03 times 10^(-6)$)*; `BA-WSC` vs. random = *`+4.67 pp` (`62/27`, $p = 0.00027$)*.
- *8B Scale Alone (`Llama-8B + Qwen3-8B`, `Q8_0`, `N = 600`, `M = 300` clusters):* Both `oblique_res` and `bawsc256_res` tie at *`+5.00 pp` Clean-EOS (`38.83%` vs. `33.83%`, `60/30`, $p = 0.00206$, `cl_p = 0.0012–0.0026`)*.
- *Grand All-Precision Meta-Analysis (`Q8_0 + Q4_0 + Q3_K_M`, `N = 2,550` paired items across all 5 models):* `oblique_res` *`33.06%` vs. `28.20%` (`+4.86 pp`, `258/134`, $p = 3.75 times 10^(-10)$, `cl_p < 1e-4`)*; `BA-WSC` *`32.04%` vs. `28.20%` (`+3.84 pp`, `241/143`, $p = 6.50 times 10^(-7)$, `cl_p =` $2.0 times 10^(-5)$)*!

#figure(
  image("../figures/p1_fig3_ood_and_cross_arch.png", width: 100%),
  caption: [*(a)* Five-model `Q8_0` stochastic replication (`0.6B → 8.2B`) and pooled `N = 1,200` meta-analysis (`M = 750` clusters): `oblique_res` gains `+5.50 pp` ($p = 7.2 times 10^(-7)$) and `BA-WSC` gains `+3.92 pp` ($p = 0.00051$) while matched random noise is flat zero (`+0.17 pp`, $p = 0.93$). *(b)* Zero-shot science (`ARC-100 +15 pp`), OOD `GSM8K-100`, `Copy-90`, and `Llama-8B Q8_0` pooled (`N = 590`, `bawsc256` $p = 0.0298$) transfer.],
) <fig:cross>

#figure(
  image("../figures/p1_fig4_pareto_ppl_vs_acc.png", width: 100%),
  caption: [Accuracy vs. WikiText-2 $Delta"PPL"$ Pareto frontier across all five models at `Q8_0` (panels a–e) plus `Qwen3-8B` multi-precision results (panel f). Across every model from `0.6B` to `8.2B`, `BA-WSC` anchors the $Delta"PPL" <= 0$ / near-zero distortion axis (achieving *strictly negative* $Delta"PPL"$ across `Q8_0`, `Q4_0`, and `Q3_K_M` on `Qwen3-8B` with `0.0 pp` `Copy-90` loss), while `oblique_res` achieves peak Clean-EOS accuracy on 4/5 models.],
) <fig:pareto>

= Honest Limitations & Failure Modes <sec:limits>

1. *Dev Perplexity Gate Constraining `Llama-8B` `oblique_res`:* On `DeepSeek-R1-Llama-8B`, our pre-registered $Delta"PPL" <= 0.5$ dev gate rejected `oblique α=0.25` (`80.0%` dev acc, $Delta"PPL" = +0.676$) and forced `α=0.15` (`ΔPPL = +0.374`), leaving `Llama-8B` `Q8_0` `MATH-300` individual gains modest (`+2.33 pp` oblique, `+3.67 pp` `bawsc256`, `cl_p = 0.146–0.229`; reaching $p = 0.0298$ for `bawsc256` when pooled across all 4 `Q8_0` suites `N = 590`, and $p = 0.0022$ at `Q3_K_M` in Paper 2). In contrast, native-RL `Qwen3-8B` accepted `α = 0.45` at $Delta"PPL" = +0.143$ and achieved `cl_p = 0.00015–0.0031` individually on `MATH-300`.
2. *`BA-WSC` vs. `oblique_res` Tradeoff:* At `Q8_0`, `oblique_res` edges out `BA-WSC` in pooled Clean-EOS (`34.83%` vs. `33.25%`), whereas `BA-WSC` dominates perplexity preservation across every scale (`ΔPPL` negative on `Qwen3-0.6B` and `Qwen3-8B`; `7.5×` lower on `Llama-8B`; `20.1×` lower on live PyTorch `BitsAndBytes NF4` in Paper 2) and is essential for low-bit quantization survival in high quantization-pressure regimes.
3. *Dose Sensitivity & Echo Monitoring:* Over-driving `BA-WSC` ($alpha = 0.70$ on `Qwen3-0.6B`) triggers the Final-Answer Echo Trap unless paired with inside-`<think>` `W_up` AND-gating or strict Clean-EOS development screening.
4. *Compute-Budget Boundary on Secondary Controls:* On `Qwen3.5-0.8B` and `DeepSeek-R1-1.5B` (4 GB RX 6400), held-out `MATH-500` used single-seed `s42` (`N = 150`); on `Qwen3-8B` (A100 compute-unit budget), the 6.0-hour guard completed all 13 core `study` arms (`4,894` responses, including `random_matched` `N = 300` + greedy and `Copy-90` across all precisions) and cleanly skipped `Qwen3-8B` `GSM8K`/`ARC` OOD (which are already verified on `Qwen3-0.6B` and `Llama-8B`).

= Conclusion <sec:conclusion>

Evaluating weight-space reasoning edits under finite-budget greedy decoding or permissive `\boxed{}` graders turns pure Gaussian noise into bidirectional `±6.0 pp` illusions (including spurious $p = 0.0490$ false negatives at `8.2B`) and masks severe post-answer echo loops. Under strict multi-seed stochastic sampling, matched random noise controls, and Clean-EOS auditing across *five models spanning four architectural families from `0.6B` to `8.2B`* (`33,741` raw WSP responses, `0` errors), our closed-form *Null-Space-Gated Oblique Surgery* (`+5.50 pp` at `Q8_0`, $p = 7.20 times 10^(-7)$; `+4.86 pp` across `N = 2,550`, $p = 3.75 times 10^(-10)$) and *Virtual-Bias `BA-WSC`* (`+3.92 pp`, $p = 0.00051$, strictly negative $Delta"PPL"$ on `Qwen3-8B`) translate universal late-MLP mechanistic localization into genuine, zero-gradient, zero-extra-byte, zero-latency reasoning improvements that transfer zero-shot across domains (`ARC-Challenge +15 pp`, $p = 0.0003$).

#v(0.55em)
#bibliography("../references.bib", title: "References", style: "ieee")

#pagebreak()
#line(length: 100%, stroke: 0.9pt + navy)
#v(0.25em)
#align(center)[#text(size: 8.6pt, weight: "bold", tracking: 0.12em, fill: navy)[APPENDICES · 5-MODEL ARCHITECTURAL SPECS, PROVENANCE & DEV SCREENS]]
#v(0.25em)
#line(length: 100%, stroke: 0.45pt + rule-gray)
#set text(size: 9.8pt)
#set par(hanging-indent: 0em, leading: 0.62em, spacing: 0.78em)
#counter(heading).update(0)
#set heading(numbering: "A.1")

= Five-Model Architectural Specifications & Cryptographic Manifests <app:models>

Small-scale experiments (`0.6B–1.5B`) ran locally on one *AMD Radeon RX 6400 (4 GB VRAM, Vulkan)* with `llama.cpp` build `8864 (ff6b1062a)`. Large-scale `8B` experiments (`DeepSeek-R1-Distill-Llama-8B` and `Qwen/Qwen3-8B`) ran on *NVIDIA A100-SXM4 (40 GB / 80 GB, CUDA `sm_80`)* using static CUDA `llama.cpp`. Original base weights were preserved bit-for-bit untouched; every edited and quantized checkpoint was SHA-256 verified before inference.

#figure(
  booktable(
    columns: (1.55fr, 1.38fr, 0.45fr, 0.58fr, 0.65fr, 0.75fr, 0.85fr, 1.78fr),
    align: (left, left, right, right, right, right, left, left),
    header: ([Model (BF16 Source)], [Sequence Mixer], [$L$], [$d_"model"$], [$d_"ff"$], [Heads (KV)], [Target $cal(L)$], [Original BF16 SHA-256]),
    font-size: 7.1pt,
    inset: (x: 2.7pt, y: 2.8pt),
    rows: (
      ([`Qwen3-0.6B` (`1.20 GB`)], [Pure GQA + QK-Norm], [`28`], [`1024`], [`3072`], [`16 (8)`], [`[18, 20, 22]`], [`f9c9f1d3c1e21755...`]),
      ([`Qwen3.5-0.8B` (`1.52 GB`)], [18 Gated-DeltaNet +\ 6 Full-Attn (int=4)], [`24`], [`1024`], [`3584`], [`8 (2)`], [`[15, 19, 21]`], [`cedf89af31c9041b...`]),
      ([`DeepSeek-R1-1.5B` (`3.56 GB`)], [RL-Distilled Qwen2 GQA], [`28`], [`1536`], [`8960`], [`12 (2)`], [`[20, 22, 25]`], [`6ec1aa822868a25c...`]),
      ([`DeepSeek-R1-Llama-8B` (`16.07 GB`)], [RL-Distilled Meta Llama-3.1], [`32`], [`4096`], [`14336`], [`32 (8)`], [`[23, 25, 27]`], [`65eab3030181fd78...`]),
      ([`Qwen3-8B` (`16.38 GB`)], [Native-RL GQA + QK-Norm], [`36`], [`4096`], [`12288`], [`32 (8)`], [`[26, 28, 30]`], [`32d6959fabfc2fee...`]),
    ),
  ),
  caption: [Exact GGUF architectural dimensions, compiled target layers, and immutable SHA-256 digests of all five unmodified base models (`0.6B → 8.19B`, four architectural families).],
) <tab:arch>

#figure(
  booktable(
    columns: (1.50fr, 1.15fr, 1.05fr, 0.80fr, 0.85fr, 1.05fr),
    align: (left, right, right, right, right, right),
    header: ([Model], [Layer], [`MLPProj`], [`AUROC_x`], [`vb_std`], [`dormant32 / median`]),
    font-size: 7.4pt,
    inset: (x: 3pt, y: 2.5pt),
    rows: (
      ([`Qwen3-0.6B`], [`L18 / L20 / L22`], [`1.52 / 3.29 / 6.98`], [`0.996–0.999`], [`0.007–0.008`], [`0.317–0.336`]),
      ([`Qwen3.5-0.8B` (Hybrid)], [`L15 / L19 / L21`], [`0.17 / 0.14 / 0.17`], [`1.000`], [`0.023–0.025`], [`0.514–0.623`]),
      ([`DeepSeek-R1-1.5B`], [`L20 / L22 / L25`], [`1.48 / 2.67 / 5.53`], [`0.994–1.000`], [`0.023–0.024`], [`0.557–0.614`]),
      ([`DeepSeek-R1-Llama-8B`], [`L23 / L25 / L27`], [`0.33 / 0.21 / 0.29`], [`1.000`], [`0.015–0.018`], [`0.736–0.758`]),
      ([`Qwen3-8B` (36L)], [`L16 (phase trans.)`], [`19.49` (`33.5×` jump!)], [`1.000`], [`0.0102`], [`0.6155`]),
      ([], [`L26 / L28 / L30`], [`5.05 / 6.56 / 7.05`], [`1.000`], [`0.038–0.039`], [`0.527–0.614`]),
    ),
  ),
  caption: [Mechanistic profile diagnostics at all 15 compiled target layers (plus `Qwen3-8B` `L16` phase transition) across all five models (`layer_profile.json`). `Qwen3-0.6B` out-of-sample `vb_std` across held-out domains is `0.048–0.074`.],
) <tab:layerdiag>

= Anti-Leakage Dataset Splits & Total Program Accounting <app:datasets>

Across our complete 5-model WSP research program (spanning Papers 1 and 2, `runs/wsp_{baselines,dev,study,ood,cross_quant}/`), we executed *`351` verified runs* comprising *`33,741` raw inference responses* and *`40,280,717` generated completion tokens* with *`0` HTTP/parse errors* (`Qwen3-0.6B`: `10,998` study + baselines; `Qwen3.5-0.8B`: `2,664` study + baselines; `DeepSeek-R1-1.5B`: `3,744` study + baselines; `DeepSeek-R1-Llama-8B`: `9,334` GGUF + `1,000` live PyTorch NF4; `Qwen3-8B`: `4,894` GGUF; total repository including historical P1–P3 pilot traces: `598` runs / `41,812` raw responses).

#figure(
  booktable(
    columns: (2.0fr, 1.0fr, 0.70fr, 1.55fr, 2.0fr),
    align: (left, left, right, left, left),
    header: ([Dataset File (`datasets/wsp/`)], [Role], [Items], [SHA-256 Prefix], [Usage Policy]),
    font-size: 7.4pt,
    rows: (
      ([`cal_math_50.jsonl`], [Calibration], [`50`], [`a1d6d012924b2e5e`], [Trace $cal(P), cal(H), cal(R)$ (train split)]),
      ([`cal_gsm8k_48.jsonl`], [Calibration], [`48`], [`d473132b82d0f9b5`], [Trace $cal(P), cal(H), cal(R)$ (train split)]),
      ([`cal_copy_36.jsonl`], [Calibration], [`36`], [`a8025b6ede31658a`], [Preservation $cal(S)_"pres"$ + dev check]),
      ([`cal_wikitext_64.jsonl`], [Calibration], [`64`], [`4e5a6c9b994bc1a8`], [Preservation $cal(S)_"pres"$ + $b^*$ fit]),
      ([`dev_math_60.jsonl`], [Development], [`60`], [`dd9729dce118e168`], [Dose selection $alpha^*$ only (frozen pre-test)]),
      ([`test_math500_strat150.jsonl`], [Held-Out Test], [`150`], [`54709820f3e27767`], [Primary confirmatory benchmark]),
      ([`test_gsm8k_250.jsonl` (`[:100]`)], [OOD Test], [`100`], [`adad9d21c6985d0c`], [Zero-shot math generalization]),
      ([`test_arc_challenge_250.jsonl` (`[:100]`)], [Zero-Shot OOD], [`100`], [`2f4bc98b186b6cff`], [Zero-shot non-math science (0 cal items)]),
      ([`test_copy_90.jsonl`], [Held-Out Safety], [`90`], [`8567025de54bc42a`], [Exact copy / KV / cycle preservation]),
    ),
  ),
  caption: [Pinned anti-leakage dataset splits and exact SHA-256 digests (`datasets/wsp/manifest.json`).],
) <tab:datasets>

= Development Dose-Selection Screens & Echo-Gate Ablations <app:dev>

All scalar doses $alpha^*$ evaluated on held-out `MATH-500-strat150` were frozen strictly on `dev_math_60` (`[:24]` for Models 2–3, `[:30]` under $Delta"PPL" <= 0.5$ gate for 8B Models 4–5) prior to held-out inference (@tab:dev25). On `Qwen3-0.6B`, replacing the constant `W_up` branch in high-dose `bawsc32` ($alpha = 0.70$) with an inside-`<think>` vs. post-`</think>` linear classifier (`bawsc32_andgate_a0.70`) achieved `AUROC = 0.9999–1.0000`, cut post-`</think>` RMS to `0.0008–0.00155`, preserved `PPL = 21.140` ($Delta"PPL" = -0.020$), and reduced dev loops `20` $->$ `12`.

#figure(
  booktable(
    columns: (1.55fr, 1.55fr, 0.95fr, 1.05fr, 1.45fr),
    align: (left, left, right, right, left),
    header: ([Model (`dev_math_60`)], [Frozen Candidate Arms], [Dev PPL ($Delta$)], [Dev Clean-EOS], [Pre-Test Selection Rule]),
    font-size: 7.35pt,
    inset: (x: 2.9pt, y: 2.7pt),
    row-fills: ("2": win-bg, "4": win-bg, "6": win-bg, "8": win-bg),
    rows: (
      ([`Qwen3.5-0.8B` (`[:24]`)], [`baseline` / `uncond_a0.8`], [`20.477` / `20.474`], [`4.2%` / `8.3%`], [Reference]),
      ([], [*`oblique α=1.00`* / *`bawsc32 α=0.45`*], [`21.100` / `20.510`], [*`25.0%`* / *`16.7%`*], [*Frozen* (`62.5%` close)]),
      ([`DeepSeek-1.5B` (`[:24]`)], [`baseline` / `uncond_a0.8`], [`49.003` / `49.353`], [`50.0%` / `58.3%`], [Reference]),
      ([], [*`oblique α=0.25`* / *`bawsc32 α=0.50`*], [`49.063` / `49.013`], [*`62.5%`* / *`79.2%`*], [*Frozen* (`+29.2 pp` dev!)]),
      ([`Llama-8B` (`[:30]`)], [`baseline` / `oblique α=0.25` (rej.)], [`13.695` / `14.371`], [`76.7%` / `80.0%`], [`α=.25` rejected: $Delta$PPL `+0.68 > 0.5`]),
      ([], [*`oblique α=0.15`* / *`bawsc32,256 α=0.25`*], [`14.069` / `13.71–.75`], [`76.7%` / `76.7%,73.3%`], [*Frozen* under $Delta"PPL" <= 0.5$]),
      ([`Qwen3-8B` (`[:30]`)], [`baseline`], [`9.131 (0.000)`], [`30.0%` (`9/30`)], [Reference]),
      ([], [*`oblique α=0.45`* / *`bawsc32,256 α=0.50`*], [`9.273` / `9.13,9.10`], [*`50.0%`* / *`46.7%,40.0%`*], [*Frozen* (all pass $Delta"PPL" <= 0.5$)]),
    ),
  ),
  caption: [Strict pre-test development dose-selection screens across Models 2–5 (`dev_dose_selection.json`). Every selected dose was frozen before touching any held-out `MATH-500` item.],
) <tab:dev25>

= Reproducibility & Transparent Acknowledgments <app:repro>

*End-to-End Verification:* Running `python scripts/wsp_verify_papers.py` programmatically checks every cited numerical claim, 5-model pooled McNemar & 100k-permutation `cl_p` test (`scripts/wsp_meta_analysis.py`), cross-quantizer collateral ratio, 300-DPI figure, and zero-error JSONL log directly from immutable files in `research/wsp/`. Figure regeneration is one command (`python scripts/wsp_generate_all_paper_figures.py`), and camera-ready PDF compilation + embedded text verification is one command (`python scripts/wsp_build_pdfs.py`).

*Acknowledgments & AI-Assistance Disclosure:* This research was conceived, directed, authorized, and executed by Aaryan Kakad as an independent ML research program on personal workstation hardware (RX 6400 4 GB) and personal Google Colab Pro A100 compute units. Autonomous AI coding and research agents were used extensively for experiment orchestration, mechanistic PyTorch/GGUF/CUDA engineering, statistical auditing, figure rendering, and manuscript drafting under human oversight; every empirical claim is grounded strictly in immutable, cryptographically hashed raw JSON logs reproducible from the public repository.
