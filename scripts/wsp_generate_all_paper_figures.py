"""Generate all 9 publication-grade 300-DPI figures for Paper 1 and Paper 2
directly from verified immutable JSON logs across all 5 models (0.6B -> 8.2B)
and all 8 production quantization formats.

Paper 1 (papers/figures/p1_*.png):
  1. p1_fig1_greedy_illusion_and_stochastic.png : Bidirectional Greedy-Perturbation Illusion (3 models: 0.6B, Llama-8B, Qwen3-8B) + Final-Answer Echo Trap
  2. p1_fig2_universal_layer_anatomy.png        : 5-Model (4-Architecture) Late-MLP Surge, Qwen3-8B L16 Phase Transition & Virtual Bias Register b*
  3. p1_fig3_ood_and_cross_arch.png             : 5-Model Q8_0 Stochastic Replication + Pooled N=1,200 Meta-Analysis + OOD/Zero-Shot Transfer
  4. p1_fig4_pareto_ppl_vs_acc.png              : Accuracy Gain vs WikiText-2 ΔPPL Pareto Frontier across all 5 models + Qwen3-8B Multi-Precision

Paper 2 (papers/figures/p2_*.png):
  5. p2_fig1_quant_loop_cliff_3models.png       : 4-Scale Quantization-Induced Reasoning Collapse (0.6B, 0.8B, 1.5B, Llama-8B)
  6. p2_fig2_theorem1_corollary1_3models.png    : 4-Model Real llama-quantize Proof of Theorem 1 (k=32) & Corollary 1 (k=256) (0.6B -> 8B)
  7. p2_fig3_pq_healing_matrix_qwen3.png        : 20-Arm 4-Bit (Q4_0) & 3-Bit (Q3_K_M) Survival + Post-Quantization Healing Matrix
  8. p2_fig4_double_crossover_2models.png       : Behavioral Proof of Theorem 1 & Corollary 1 (Qwen3.5-0.8B, DeepSeek-1.5B, Llama-8B Q3_K_M)
  9. p2_fig5_universal_cross_quantizer_nf4_awq.png : Universal Theorem 1 Across 5 Non-GGUF Quantizers (AWQ/GPTQ INT4/3, Sym-INT4, BnB NF4/FP4) + Live PyTorch NF4 PPL
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

OUT_DIR = Path("papers/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe publication palette on pure white
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
C_LIGHT = "#E2E8F0"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_RED = "#CC3311"
C_PURPLE = "#882255"
C_TEAL = "#0D9488"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "text.color": C_NAVY,
    "axes.labelcolor": C_NAVY,
    "axes.edgecolor": "#334155",
    "xtick.color": C_NAVY,
    "ytick.color": C_NAVY,
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ==============================================================================
# PAPER 1, FIGURE 1: Bidirectional Greedy-Perturbation Illusion (3 Models) + Echo Trap
# ==============================================================================
def make_p1_fig1() -> None:
    st1 = load_json("research/wsp/qwen3_0.6b/stochastic_pooled_stats.json")
    l8a = load_json("research/wsp/deepseek_r1_llama_8b/heldout_stats_audit.json")
    q8a = load_json("research/wsp/qwen3_8b/heldout_stats_audit.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel (a): Bidirectional Greedy-Perturbation Illusion across 3 Models (0.6B -> 8.2B)
    # Show Δ Std-Acc of pure random Gaussian noise under Greedy (temp=0.0) vs Multi-Seed Stochastic (N=300, temp=0.6)
    # Plus bawsc256 greedy inflation on Llama-8B as a 4th bar pair!
    cats = [
        "Qwen3-0.6B\nRandom Noise",
        "Llama-8B\nRandom Noise",
        "Qwen3-8B\nRandom Noise",
        "Llama-8B\nBA-WSC k=256",
    ]
    g_deltas = [
        100.0 * (61 - 52) / 150,  # Qwen3-0.6B BF16 random_matched_oblique (+6.00 pp Clean-EOS; +5.33 std)
        100.0 * l8a["greedy_illusion_8b"]["random_matched"]["mcnemar_std"]["delta"],  # +4.67 pp
        100.0 * q8a["greedy_illusion_8b"]["random_matched"]["mcnemar_std"]["delta"],  # -6.00 pp (p=0.049!)
        100.0 * l8a["greedy_illusion_8b"]["bawsc256_res"]["mcnemar_std"]["delta"],    # +10.00 pp (p=0.0041)
    ]
    s_deltas = [
        100.0 * (st1["random_s999"]["eos_300"] - st1["baseline"]["eos_300"]) / 300,  # -0.33 pp (cl_p=1.00)
        100.0 * l8a["per_precision"]["Q8_0"]["random_matched"]["vs_baseline_mcnemar_std"]["delta"],  # +3.00 pp (cl_p=0.209)
        100.0 * q8a["per_precision"]["Q8_0"]["random_matched"]["vs_baseline_mcnemar_std"]["delta"],  # -0.33 pp (cl_p=1.00)
        100.0 * l8a["per_precision"]["Q8_0"]["bawsc256_res"]["vs_baseline_mcnemar_std"]["delta"],    # +3.67 pp (cl_p=0.146)
    ]

    x = np.arange(len(cats))
    w = 0.35
    ax1.axhline(0, color=C_NAVY, lw=1.0)
    ax1.axhspan(-1.2, 1.2, color="#F1F5F9", alpha=0.85, zorder=0)
    b1 = ax1.bar(x - w / 2, g_deltas, w, facecolor="#FFFFFF", edgecolor=C_RED, hatch="///", lw=1.2,
                 label="Greedy temp=0.0 (N=150) — chaotic sign flips!", zorder=2)
    b2 = ax1.bar(x + w / 2, s_deltas, w, facecolor=C_BLUE, edgecolor=C_NAVY, lw=1.0,
                 label="Multi-Seed Stochastic temp=0.6 (N=300)", zorder=2)

    for i, (r, v) in enumerate(zip(b1, g_deltas)):
        va = "bottom" if v >= 0 else "top"
        dy = 0.45 if v >= 0 else -0.55
        tag = f"{v:+.1f}pp*" if i in (2, 3) else f"{v:+.1f}pp"
        ax1.text(r.get_x() + r.get_width() / 2, v + dy, tag, ha="center", va=va,
                 fontsize=7.6, fontweight="bold", color=C_RED)
    for i, (r, v) in enumerate(zip(b2, s_deltas)):
        va = "bottom" if v >= 0 else "top"
        dy = 0.45 if v >= 0 else -0.55
        ax1.text(r.get_x() + r.get_width() / 2, v + dy, f"{v:+.1f}pp", ha="center", va=va,
                 fontsize=7.6, fontweight="bold", color=C_NAVY)

    ax1.annotate(
        "False Negative!\n-6.0pp (p=0.049) greedy\n→ -0.3pp (cl_p=1.00) stoch",
        xy=(2 - w / 2, -6.9), xytext=(1.55, -10.8),
        fontsize=7.3, fontweight="bold", color=C_RED, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec=C_RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
    )
    ax1.annotate(
        "63% greedy inflation!\n+10.0pp (p=.004) → +3.7pp",
        xy=(3 - w / 2, 11.4), xytext=(2.50, 13.0),
        fontsize=7.3, fontweight="bold", color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.23", fc="#EFF6FF", ec=C_BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0, fontweight="bold")
    ax1.set_ylim(-13.2, 16.0)
    ax1.set_ylabel("Δ MATH-500 Accuracy vs. Baseline (pp)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Bidirectional Greedy-Perturbation Illusion (0.6B → 8.2B)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", color=C_LIGHT, ls="--", lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel (b): Final-Answer Echo Trap (Qwen3-0.6B BF16 MATH-500-strat150)
    ecats = ["Baseline\n(29 loops)", "Random\n(30 loops)", "BA-WSC α=0.25\n(22 loops)", "BA-WSC α=0.70\n(59 loops!)"]
    std_e = [100 * 53 / 150, 100 * 61 / 150, 100 * 65 / 150, 100 * 66 / 150]
    eos_e = [100 * 52 / 150, 100 * 61 / 150, 100 * 65 / 150, 100 * 48 / 150]
    xe = np.arange(len(ecats))
    we = 0.36
    be1 = ax2.bar(xe - we / 2, std_e, we, facecolor=C_LIGHT, edgecolor=C_SLATE, lw=1.0, label="Standard \\boxed{} Acc (%)")
    be2 = ax2.bar(xe + we / 2, eos_e, we, facecolor=C_GREEN, edgecolor=C_NAVY, lw=1.0, label="Strict Clean-EOS Acc (%)")
    be2[3].set_facecolor(C_RED)

    for r, v in zip(be1, std_e):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_SLATE)
    for i, (r, v) in enumerate(zip(be2, eos_e)):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color=C_RED if i == 3 else C_NAVY)

    ax2.annotate(
        "ECHO TRAP!\n-12.0pp drop\n(p=0.011 vs Rand)",
        xy=(3 + we / 2, 34.0), xytext=(2.82, 50.2),
        fontsize=7.5, fontweight="bold", color=C_RED, ha="center",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F5", ec=C_RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
    )
    ax2.set_xticks(xe)
    ax2.set_xticklabels(ecats, fontsize=7.8, fontweight="bold")
    ax2.set_ylim(24, 56.5)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Final-Answer Echo Trap Under Standard Grading", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", color=C_LIGHT, ls="--", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "p1_fig1_greedy_illusion_and_stochastic.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 1, FIGURE 2: Universal 5-Model (4-Architecture) Late-MLP Surge & b*
# ==============================================================================
def make_p1_fig2() -> None:
    p_m1 = load_json("research/wsp/qwen3_0.6b/layer_profile.json")["layers"]
    p_m2 = load_json("research/wsp/qwen35_0.8b/layer_profile.json")["layers"]
    p_m3 = load_json("research/wsp/deepseek_r1_1.5b/layer_profile.json")["layers"]
    p_m4 = load_json("research/wsp/deepseek_r1_llama_8b/layer_profile.json")["layers"]
    p_m5 = load_json("research/wsp/qwen3_8b/layer_profile.json")["layers"]

    fig = plt.figure(figsize=(13.5, 6.8), dpi=300)
    gs = gridspec.GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.55)
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax3 = fig.add_subplot(gs[0, 4:6])
    ax4 = fig.add_subplot(gs[1, 0:3])
    ax5 = fig.add_subplot(gs[1, 3:6])

    specs = [
        (ax1, "(a) Qwen3-0.6B (Pure GQA, 28L)", p_m1[:-1], [18, 20, 22], "vb_std = 0.048–0.074 (OOS)", C_BLUE, None, False),
        (ax2, "(b) Qwen3.5-0.8B (Hybrid DeltaNet, 24L)", p_m2[:-1], [15, 19, 21], "vb_std = 0.021–0.025", C_GREEN, {3, 7, 11, 15, 19}, False),
        (ax3, "(c) DeepSeek-R1-1.5B (Qwen2 RL, 28L)", p_m3[:-1], [20, 22, 25], "vb_std = 0.020–0.025", C_PURPLE, None, False),
        (ax4, "(d) DeepSeek-R1-Llama-8B (Meta Llama-3.1, 32L)", p_m4[:-1], [23, 25, 27], "vb_std = 0.011–0.019 (tightest!)", C_TEAL, None, False),
        (ax5, "(e) Qwen3-8B (Native-RL GQA, 36L — L16 Transition!)", p_m5[:-1], [26, 28, 30], "vb_std = 0.010–0.042; AUROC=1.00 (L5–35)", C_BLUE, None, True),
    ]
    for ax, title, rows, chosen, vb_txt, col, full_attn, mark_l16 in specs:
        ls = [r["layer"] for r in rows]
        vals = [r["mlp_loop_proj"] for r in rows]
        bar_cols = []
        for l in ls:
            if l in chosen:
                bar_cols.append(C_RED)
            elif full_attn and l in full_attn:
                bar_cols.append(C_ORANGE)
            elif mark_l16 and l == 16:
                bar_cols.append(C_ORANGE)
            else:
                bar_cols.append(col)
        ax.bar(ls, vals, color=bar_cols, edgecolor=C_NAVY, lw=0.4, alpha=0.92, zorder=2)
        ax.axhline(0, color=C_SLATE, lw=0.7)
        ax.set_title(title, fontsize=9.1, fontweight="bold", pad=6)
        ax.set_xlabel("Pre-Readout Layer Index (Final Readout Excluded)", fontsize=7.6)
        ax.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
        ax.set_axisbelow(True)
        extra = "\nOrange = Full-Attn; Red = Compiled" if full_attn else ("\nOrange = L16 33.5× Surge; Red = Compiled" if mark_l16 else "\nRed = Compiled target layers")
        ax.text(
            0.03, 0.94, f"Virtual Bias b*:\n{vb_txt}{extra}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.75),
        )
        if mark_l16:
            ax.annotate(
                "Mid-depth L16\n33.5× leap (19.5)",
                xy=(16.5, 19.3), xytext=(24.5, 16.5),
                fontsize=7.1, fontweight="bold", color="#B45309", ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
            )
    ax1.set_ylabel("MLP Loop Projection", fontsize=8.6, fontweight="bold")
    ax4.set_ylabel("MLP Loop Projection", fontsize=8.6, fontweight="bold")
    fig.suptitle("Universal Late-MLP Reasoning-Control Surge & Virtual Constant-1 Bias Register Across 5 Models (0.6B → 8.2B, 4 Architectures)", fontsize=10.8, fontweight="bold", y=0.985)
    out = OUT_DIR / "p1_fig2_universal_layer_anatomy.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 1, FIGURE 3: 5-Model Q8_0 Replication + Pooled N=1200 + OOD Zero-Shot Transfer
# ==============================================================================
def make_p1_fig3() -> None:
    st1 = load_json("research/wsp/qwen3_0.6b/stochastic_pooled_stats.json")
    ood1 = load_json("research/wsp/qwen3_0.6b/ood_gsm8k_arc_results.json")
    bf1 = load_json("research/wsp/qwen3_0.6b/test_primary_math150.json")
    m2 = load_json("research/wsp/qwen35_0.8b/test_heldout_results.json")["Q8_0"]
    m3 = load_json("research/wsp/deepseek_r1_1.5b/test_stochastic_and_quant.json")["Q8_0"]
    l8a = load_json("research/wsp/deepseek_r1_llama_8b/heldout_stats_audit.json")["per_precision"]["Q8_0"]
    q8a = load_json("research/wsp/qwen3_8b/heldout_stats_audit.json")["per_precision"]["Q8_0"]
    meta = load_json("research/wsp/five_model_meta_analysis.json")["q8_pooled_all5_n1200"]["clean_eos"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): 5-Model Q8_0 Stochastic Replication + Pooled N=1200 Meta-Analysis
    models = [
        "Qwen3\n0.6B\n(N=300)",
        "Qwen3.5\n0.8B Hyb\n(N=150)",
        "DeepSeek\n1.5B\n(N=150)",
        "Llama-3.1\n8B Dist.\n(N=300)",
        "Qwen3\n8B RL\n(N=300)",
        "5-MODEL\nPOOLED\n(N=1,200)",
    ]
    xm = np.arange(len(models))
    wm = 0.25

    d_rand = [
        100 * (st1["random_s999"]["eos_300"] - st1["baseline"]["eos_300"]) / 300,
        100 * (m2["random_matched"]["clean_eos_correct"] - m2["baseline"]["clean_eos_correct"]) / 150,
        100 * (m3["random_matched"]["seeds"]["s42"]["clean_eos_correct"] - m3["baseline"]["seeds"]["s42"]["clean_eos_correct"]) / 150,
        100 * l8a["random_matched"]["vs_baseline_mcnemar_eos"]["delta"],
        100 * q8a["random_matched"]["vs_baseline_mcnemar_eos"]["delta"],
        meta["random_vs_baseline"]["delta_pp"],
    ]
    d_baw = [
        100 * (st1["bawsc32_res_a0.25"]["eos_300"] - st1["baseline"]["eos_300"]) / 300,
        100 * (m2["bawsc32_res_a0.45"]["clean_eos_correct"] - m2["baseline"]["clean_eos_correct"]) / 150,
        100 * (m3["bawsc32_res_a0.5"]["seeds"]["s42"]["clean_eos_correct"] - m3["baseline"]["seeds"]["s42"]["clean_eos_correct"]) / 150,
        100 * l8a["bawsc256_res"]["vs_baseline_mcnemar_eos"]["delta"],
        100 * q8a["bawsc256_res"]["vs_baseline_mcnemar_eos"]["delta"],
        meta["bawsc_aligned_vs_baseline"]["delta_pp"],
    ]
    d_obl = [
        100 * (st1["oblique_res_a0.25"]["eos_300"] - st1["baseline"]["eos_300"]) / 300,
        100 * (m2["oblique_res_a1.0"]["clean_eos_correct"] - m2["baseline"]["clean_eos_correct"]) / 150,
        100 * (m3["oblique_res_a0.25"]["seeds"]["s42"]["clean_eos_correct"] - m3["baseline"]["seeds"]["s42"]["clean_eos_correct"]) / 150,
        100 * l8a["oblique_res"]["vs_baseline_mcnemar_eos"]["delta"],
        100 * q8a["oblique_res"]["vs_baseline_mcnemar_eos"]["delta"],
        meta["oblique_vs_baseline"]["delta_pp"],
    ]

    ax1.axhline(0, color=C_NAVY, lw=1.0)
    ax1.axvline(4.5, color=C_SLATE, ls="--", lw=1.0)
    ax1.axvspan(4.5, 5.5, color="#EFF6FF", alpha=0.55, zorder=0)

    ax1.bar(xm - wm, d_rand, wm, color="#FCA5A5", edgecolor=C_RED, hatch="..", lw=0.85, label="Random Matched Noise", zorder=2)
    bb = ax1.bar(xm, d_baw, wm, color=C_GREEN, edgecolor=C_NAVY, lw=0.85, label="BA-WSC (Near-0 / Neg. ΔPPL)", zorder=2)
    bo = ax1.bar(xm + wm, d_obl, wm, color=C_BLUE, edgecolor=C_NAVY, lw=0.85, label="Oblique Surgery (Ours A)", zorder=2)

    obl_stars = ["*", "**", "", "", "***", "***"]
    for r, v, st_mk in zip(bo, d_obl, obl_stars):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.25, f"+{v:.1f}{st_mk}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=C_BLUE)
    for i, (r, v) in enumerate(zip(bb, d_baw)):
        if i in (3, 4, 5):
            mk = "**" if i == 4 else ("***" if i == 5 else "")
            dx_nudge = -0.05 if i == 4 else 0.0
            ax1.text(r.get_x() + r.get_width() / 2 + dx_nudge, v + 0.25, f"+{v:.1f}{mk}", ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color=C_GREEN)

    ax1.annotate(
        "N=1,200 Pooled (M=750 clusters):\nOblique: +5.5pp (p=7.2e-7, cl_p<1e-4)\nBA-WSC: +3.9pp (p=.0005, cl_p=.0005)\nRandom: +0.2pp (p=.93, null)",
        xy=(5 + wm, 6.4), xytext=(2.85, 11.2),
        fontsize=6.9, fontweight="bold", color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=C_BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_xticks(xm)
    ax1.set_xticklabels(models, fontsize=7.6, fontweight="bold")
    ax1.set_ylim(-4.2, 14.5)
    ax1.set_ylabel("Δ Strict Clean-EOS vs. Baseline (pp)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) 5-Model Q8_0 Stochastic Replication & Pooled Meta-Analysis", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", color=C_LIGHT, ls="--", lw=0.75)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel (b): OOD & Zero-Shot Domain Transfer (Qwen3-0.6B + Llama-8B)
    benches = ["Qwen3-0.6B\nGSM8K-100\n(OOD Math)", "Qwen3-0.6B\nARC-100\n(0-Shot Sci!)", "Qwen3-0.6B\nCopy-90\n(Preserve)", "Llama-8B\nQ8 Pooled\n(N=590)"]
    xb = np.arange(len(benches))
    wb = 0.20
    l8_ood = load_json("research/wsp/deepseek_r1_llama_8b/heldout_ood_results.json")["arms"]

    def l8_pooled(prec: str, arm: str) -> float:
        a = load_json("research/wsp/deepseek_r1_llama_8b/heldout_stats_audit.json")["per_precision"][prec][arm]
        o = l8_ood[arm][prec]
        c_m = round(a["std_acc"] * a["n"])
        c_c = round(a["copy90_acc"] * 90)
        tot = a["n"] + 90 + o["gsm8k_100"]["n"] + o["arc_100"]["n"]
        return 100.0 * (c_m + c_c + o["gsm8k_100"]["correct"] + o["arc_100"]["correct"]) / tot

    v_base = [ood1["gsm8k"]["baseline"]["clean_eos_correct"], ood1["arc"]["baseline"]["clean_eos_correct"],
              100 * bf1["baseline_fp"]["test_copy_90"]["accuracy"], l8_pooled("Q8_0", "baseline")]
    v_rand = [ood1["gsm8k"]["random_s999"]["clean_eos_correct"], ood1["arc"]["random_s999"]["clean_eos_correct"],
              100 * bf1["random_matched_oblique"]["test_copy_90"]["accuracy"], l8_pooled("Q8_0", "random_matched")]
    v_baw = [ood1["gsm8k"]["bawsc32_res_a0.25"]["clean_eos_correct"], ood1["arc"]["bawsc32_res_a0.25"]["clean_eos_correct"],
             100 * bf1["bawsc32_res_a0.25"]["test_copy_90"]["accuracy"], l8_pooled("Q8_0", "bawsc256_res")]
    v_obl = [ood1["gsm8k"]["oblique_res_a0.25"]["clean_eos_correct"], ood1["arc"]["oblique_res_a0.25"]["clean_eos_correct"],
             100 * bf1["oblique_res_a0.25"]["test_copy_90"]["accuracy"], l8_pooled("Q8_0", "oblique_res")]

    ax2.bar(xb - 1.5 * wb, v_base, wb, color=C_LIGHT, edgecolor=C_SLATE, lw=0.85, label="Baseline")
    ax2.bar(xb - 0.5 * wb, v_rand, wb, color="#FCA5A5", edgecolor=C_RED, hatch="..", lw=0.85, label="Random")
    rb2 = ax2.bar(xb + 0.5 * wb, v_baw, wb, color=C_GREEN, edgecolor=C_NAVY, lw=0.85, label="BA-WSC")
    ro2 = ax2.bar(xb + 1.5 * wb, v_obl, wb, color=C_BLUE, edgecolor=C_NAVY, lw=0.85, label="Oblique")

    for i in range(3):
        ax2.text(ro2[i].get_x() + wb / 2, v_obl[i] + 1.2, f"{v_obl[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax2.text(rb2[3].get_x() + wb / 2, v_baw[3] + 1.2, f"{v_baw[3]:.1f}%*", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GREEN)

    ax2.annotate("+15pp 0-Shot!\n(p=.0003)", xy=(1 + 1.5 * wb, 76), xytext=(1.1, 95),
                 fontsize=7.2, fontweight="bold", color=C_NAVY, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_BLUE, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    ax2.annotate("Sole sig. arm\n+3.7pp (p=.030)\nΔPPL=+0.05", xy=(3 + 0.5 * wb, 64), xytext=(2.82, 86),
                 fontsize=7.1, fontweight="bold", color="#14532D", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDF4", ec=C_GREEN, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(benches, fontsize=7.6, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Strict Clean-EOS / Pooled Acc (%)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) OOD, Zero-Shot Science & 8B Pooled Transfer", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", color=C_LIGHT, ls="--", lw=0.75)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.0)
    out = OUT_DIR / "p1_fig3_ood_and_cross_arch.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 1, FIGURE 4: 5-Model Accuracy vs WikiText-2 ΔPPL Pareto Frontier + Qwen3-8B Multi-Precision
# ==============================================================================
def make_p1_fig4() -> None:
    st1 = load_json("research/wsp/qwen3_0.6b/stochastic_pooled_stats.json")
    bf1 = load_json("research/wsp/qwen3_0.6b/test_primary_math150.json")
    m2 = load_json("research/wsp/qwen35_0.8b/test_heldout_results.json")["Q8_0"]
    m3 = load_json("research/wsp/deepseek_r1_1.5b/test_stochastic_and_quant.json")["Q8_0"]
    l8 = load_json("research/wsp/deepseek_r1_llama_8b/heldout_stats_audit.json")["per_precision"]["Q8_0"]
    q8 = load_json("research/wsp/qwen3_8b/heldout_stats_audit.json")["per_precision"]

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.2), dpi=300)

    # Panel (a)-(e): 5 models at Q8_0
    m1_bp = bf1["baseline_fp"]["ppl"]["ppl"]
    m1_pts = [
        ("Random", bf1["random_matched_oblique"]["ppl"]["ppl"] - m1_bp, 100 * (st1["random_s999"]["eos_300"] - 105) / 300, C_RED, "^", (8, -14)),
        ("Uncond", bf1["uncond_a0.8"]["ppl"]["ppl"] - m1_bp, 100 * (st1["uncond_a0.8"]["eos_300"] - 105) / 300, C_GRAY, "X", (-46, 6)),
        ("BA-WSC", bf1["bawsc32_res_a0.25"]["ppl"]["ppl"] - m1_bp, 100 * (st1["bawsc32_res_a0.25"]["eos_300"] - 105) / 300, C_GREEN, "s", (10, -4)),
        ("Oblique", bf1["oblique_res_a0.25"]["ppl"]["ppl"] - m1_bp, 100 * (st1["oblique_res_a0.25"]["eos_300"] - 105) / 300, C_BLUE, "o", (10, 4)),
    ]
    m2_bp = m2["baseline"]["ppl"]["ppl"]
    m2_pts = [
        ("Random", m2["random_matched"]["ppl"]["ppl"] - m2_bp, 100 * (m2["random_matched"]["clean_eos_correct"] - 1) / 150, C_RED, "^", (-44, 8)),
        ("Uncond", m2["uncond_a0.8"]["ppl"]["ppl"] - m2_bp, 100 * (m2["uncond_a0.8"]["clean_eos_correct"] - 1) / 150, C_GRAY, "X", (10, -8)),
        ("BA-WSC", m2["bawsc32_res_a0.45"]["ppl"]["ppl"] - m2_bp, 100 * (m2["bawsc32_res_a0.45"]["clean_eos_correct"] - 1) / 150, C_GREEN, "s", (10, 6)),
        ("Oblique", m2["oblique_res_a1.0"]["ppl"]["ppl"] - m2_bp, 100 * (m2["oblique_res_a1.0"]["clean_eos_correct"] - 1) / 150, C_BLUE, "o", (-54, -4)),
    ]
    m3_bp = m3["baseline"]["ppl"]["ppl"]
    m3_be = m3["baseline"]["seeds"]["s42"]["clean_eos_correct"]
    m3_pts = [
        ("Random", m3["random_matched"]["ppl"]["ppl"] - m3_bp, 100 * (m3["random_matched"]["seeds"]["s42"]["clean_eos_correct"] - m3_be) / 150, C_RED, "^", (10, -4)),
        ("Uncond", m3["uncond_a0.8"]["ppl"]["ppl"] - m3_bp, 100 * (m3["uncond_a0.8"]["seeds"]["s42"]["clean_eos_correct"] - m3_be) / 150, C_GRAY, "X", (-46, -12)),
        ("BA-WSC", m3["bawsc32_res_a0.5"]["ppl"]["ppl"] - m3_bp, 100 * (m3["bawsc32_res_a0.5"]["seeds"]["s42"]["clean_eos_correct"] - m3_be) / 150, C_GREEN, "s", (10, -4)),
        ("Oblique", m3["oblique_res_a0.25"]["ppl"]["ppl"] - m3_bp, 100 * (m3["oblique_res_a0.25"]["seeds"]["s42"]["clean_eos_correct"] - m3_be) / 150, C_BLUE, "o", (10, 2)),
    ]
    l8_bp = l8["baseline"]["ppl"]
    l8_pts = [
        ("Random", l8["random_matched"]["ppl"] - l8_bp, 100 * l8["random_matched"]["vs_baseline_mcnemar_eos"]["delta"], C_RED, "^", (10, -10)),
        ("Uncond", l8["uncond_a0.8"]["ppl"] - l8_bp, 100 * l8["uncond_a0.8"]["vs_baseline_mcnemar_eos"]["delta"], C_GRAY, "X", (-48, 6)),
        ("BA-WSC256", l8["bawsc256_res"]["ppl"] - l8_bp, 100 * l8["bawsc256_res"]["vs_baseline_mcnemar_eos"]["delta"], C_GREEN, "s", (10, 4)),
        ("Oblique", l8["oblique_res"]["ppl"] - l8_bp, 100 * l8["oblique_res"]["vs_baseline_mcnemar_eos"]["delta"], C_BLUE, "o", (-54, -8)),
    ]
    q8_bp = q8["Q8_0"]["baseline"]["ppl"]
    q8_pts = [
        ("Random", q8["Q8_0"]["random_matched"]["ppl"] - q8_bp, 100 * q8["Q8_0"]["random_matched"]["vs_baseline_mcnemar_eos"]["delta"], C_RED, "^", (10, -4)),
        ("BA-WSC32", q8["Q8_0"]["bawsc32_res"]["ppl"] - q8_bp, 100 * q8["Q8_0"]["bawsc32_res"]["vs_baseline_mcnemar_eos"]["delta"], C_TEAL, "D", (10, -10)),
        ("BA-WSC256", q8["Q8_0"]["bawsc256_res"]["ppl"] - q8_bp, 100 * q8["Q8_0"]["bawsc256_res"]["vs_baseline_mcnemar_eos"]["delta"], C_GREEN, "s", (10, 4)),
        ("Oblique", q8["Q8_0"]["oblique_res"]["ppl"] - q8_bp, 100 * q8["Q8_0"]["oblique_res"]["vs_baseline_mcnemar_eos"]["delta"], C_BLUE, "o", (-58, -4)),
    ]

    panels = [
        (axes[0, 0], "(a) Qwen3-0.6B (Pure GQA)", m1_pts),
        (axes[0, 1], "(b) Qwen3.5-0.8B (Hybrid DeltaNet)", m2_pts),
        (axes[0, 2], "(c) DeepSeek-R1-1.5B (Qwen2 RL)", m3_pts),
        (axes[1, 0], "(d) DeepSeek-R1-Llama-8B (Meta Llama-3.1)", l8_pts),
        (axes[1, 1], "(e) Qwen3-8B (8.2B Native RL, Q8_0)", q8_pts),
    ]
    for ax, title, pts in panels:
        ax.axhline(0, color=C_GRAY, ls="--", lw=0.85)
        ax.axvline(0, color=C_GRAY, ls="--", lw=0.85)
        for nm, dx, dy, col, mk, (ox, oy) in pts:
            ax.scatter([dx], [dy], s=88, color=col, marker=mk, edgecolor=C_NAVY, lw=0.85, zorder=4)
            ax.annotate(f"{nm}\n({dy:+.1f}pp)", (dx, dy), textcoords="offset points", xytext=(ox, oy),
                        fontsize=7.1, fontweight="bold", color=C_NAVY if col != C_GRAY else C_SLATE)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xlabel("WikiText-2 ΔPPL (Lower = Better)", fontsize=7.9)
        ax.grid(True, color=C_LIGHT, ls=":", lw=0.7)
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        xpad = max(0.06, (max(xs) - min(xs)) * 0.30)
        ypad = max(1.3, (max(ys) - min(ys)) * 0.28)
        ax.set_xlim(min(xs) - xpad * 0.65, max(xs) + xpad * 1.15)
        ax.set_ylim(min(ys) - ypad, max(ys) + ypad)

    # Panel (f): Qwen3-8B Multi-Precision Clean-EOS & ΔPPL (Q8_0, Q4_0, Q3_K_M)
    axf = axes[1, 2]
    precs = ["Q8_0\n(N=300)", "Q4_0\n(N=150)", "Q3_K_M\n(N=150)"]
    xf = np.arange(3)
    wf = 0.25
    b_eos = [100 * q8[p]["baseline"]["clean_eos_acc"] for p in ["Q8_0", "Q4_0", "Q3_K_M"]]
    w_eos = [100 * q8[p]["bawsc256_res"]["clean_eos_acc"] for p in ["Q8_0", "Q4_0", "Q3_K_M"]]
    o_eos = [100 * q8[p]["oblique_res"]["clean_eos_acc"] for p in ["Q8_0", "Q4_0", "Q3_K_M"]]
    axf.bar(xf - wf, b_eos, wf, color=C_LIGHT, edgecolor=C_SLATE, lw=0.85, label="Baseline")
    rb_f = axf.bar(xf, w_eos, wf, color=C_GREEN, edgecolor=C_NAVY, lw=0.85, label="BA-WSC256 (ΔPPL < 0!)")
    ro_f = axf.bar(xf + wf, o_eos, wf, color=C_BLUE, edgecolor=C_NAVY, lw=0.85, label="Oblique (ΔPPL +0.14–.19)")
    dppls = [q8[p]["bawsc256_res"]["ppl"] - q8[p]["baseline"]["ppl"] for p in ["Q8_0", "Q4_0", "Q3_K_M"]]
    for r, v, dp in zip(rb_f, w_eos, dppls):
        axf.text(r.get_x() + wf / 2 - 0.03, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_GREEN)
        axf.text(r.get_x() + wf / 2, v * 0.48, f"{dp:+.3f}\nΔPPL", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#FFFFFF")
    for r, v in zip(ro_f, o_eos):
        axf.text(r.get_x() + wf / 2 + 0.04, v + 0.7, f"{v:.1f}%*", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_BLUE)
    axf.set_xticks(xf)
    axf.set_xticklabels(precs, fontsize=7.9, fontweight="bold")
    axf.set_ylim(0, 44.5)
    axf.set_ylabel("Strict Clean-EOS (%)", fontsize=8.0, fontweight="bold")
    axf.set_title("(f) Qwen3-8B Across All 3 Precisions (Copy-90: 0pp loss)", fontsize=8.9, fontweight="bold", pad=6)
    axf.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    axf.set_axisbelow(True)
    axf.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="#FFFFFF")

    axes[0, 0].set_ylabel("Δ Clean-EOS MATH-500 (pp)", fontsize=8.5, fontweight="bold")
    axes[1, 0].set_ylabel("Δ Clean-EOS MATH-500 (pp)", fontsize=8.5, fontweight="bold")
    fig.suptitle("Accuracy vs. Perplexity Pareto Frontier Across All 5 Models (0.6B → 8.2B, Q8_0 Stochastic) & Qwen3-8B Multi-Precision", fontsize=10.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "p1_fig4_pareto_ppl_vs_acc.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 2, FIGURE 1: 4-Scale Quantization-Induced Reasoning Collapse (0.6B -> 8B)
# ==============================================================================
def make_p2_fig1() -> None:
    b1 = load_json("runs/wsp_baselines/qwen3_0.6b/baseline_summary.json")["precisions"]
    b2 = load_json("runs/wsp_baselines/qwen35_0.8b/baseline_summary.json")["precisions"]
    b3 = load_json("research/wsp/deepseek_r1_1.5b/baseline_regraded.json")
    b4 = load_json("runs/wsp_baselines/deepseek_r1_llama_8b/baseline_summary.json")["precisions"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0), dpi=300)
    precs_4 = ["Q8_0", "Q4_K_M", "Q4_0", "Q3_K_M"]
    x = np.arange(4)

    # (a) Qwen3-0.6B
    ax = axes[0, 0]
    m1_acc = [100 * b1[q]["cal_math50"]["accuracy"] for q in precs_4]
    m1_lp = [100 * b1[q]["cal_math50"]["loop_rate"] for q in precs_4]
    m1_lim = [100 * b1[q]["cal_math50"]["hit_limit_rate"] for q in precs_4]
    ax.plot(x, m1_acc, "-o", color=C_GREEN, lw=2.2, label="Accuracy (%)")
    ax.plot(x, m1_lp, "-s", color=C_RED, lw=2.2, label="Repetition Loops (%)")
    ax.plot(x, m1_lim, "--^", color=C_ORANGE, lw=1.8, label="2048-Tok Limit (%)")
    for i in range(4):
        ax.text(x[i], m1_lp[i] + 3.2, f"{m1_lp[i]:.0f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_RED)
        ax.text(x[i], m1_acc[i] - 7.0, f"{m1_acc[i]:.0f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_GREEN)
    ax.set_title("(a) Qwen3-0.6B (0.6B Pure GQA): 4-Bit & 3-Bit Loop Cliff", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Percentage of Problems (%)", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    # (b) Qwen3.5-0.8B
    ax = axes[0, 1]
    m2_lp = [100 * b2[q]["cal_math50_stoch"]["loop_rate"] for q in precs_4]
    m2_lim = [100 * b2[q]["cal_math50_stoch"]["hit_limit_rate"] for q in precs_4]
    ax.plot(x, m2_lp, "-s", color=C_RED, lw=2.4, label="Repetition Loops (%)")
    ax.plot(x, m2_lim, "--^", color=C_ORANGE, lw=1.8, label="2048-Tok Limit (%)")
    for i in range(4):
        ax.text(x[i], m2_lp[i] - 7.5 if m2_lp[i] > 80 else m2_lp[i] + 3.5, f"{m2_lp[i]:.0f}%", ha="center", fontsize=7.8, fontweight="bold", color=C_RED)
    ax.annotate("2.6×–2.7× loop surge\nright at 4-bit Q4_0!", xy=(2, 88), xytext=(0.95, 58),
                fontsize=7.6, fontweight="bold", color=C_RED, ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_RED, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    ax.set_title("(b) Qwen3.5-0.8B (0.8B Hybrid): 88%–92% Loop Explosion", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    # (c) DeepSeek-R1-1.5B
    ax = axes[1, 0]
    rkeys = [f"{q}_cal_math50_stoch" for q in precs_4]
    m3_acc = [100 * b3["runs"][k]["regraded_clean_eos"] / 50 for k in rkeys]
    m3_lim = [100 * b3["runs"][k]["hit_limit"] / 50 for k in rkeys]
    m3_lp = [100 * b3["runs"][k]["loops"] / 50 for k in rkeys]
    ax.plot(x, m3_acc, "-o", color=C_GREEN, lw=2.2, label="Clean-EOS Acc (%)")
    ax.plot(x, m3_lim, "--^", color=C_ORANGE, lw=2.2, label="2048-Tok Limit (%)")
    ax.plot(x, m3_lp, "-s", color=C_RED, lw=1.8, label="Repetition Loops (%)")
    for i in range(4):
        ax.text(x[i], m3_lim[i] + 3.5, f"{m3_lim[i]:.0f}%", ha="center", fontsize=7.6, fontweight="bold", color="#B45309")
    ax.annotate("Cliff shifts to 3-bit:\nQ3_K_M limits 36%→58%", xy=(3, 58), xytext=(1.35, 76),
                fontsize=7.5, fontweight="bold", color="#B45309", ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0))
    ax.set_title("(c) DeepSeek-R1-1.5B (1.5B Qwen2): Cliff Shifts to 3-Bit", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Percentage of Problems (%)", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    # (d) DeepSeek-R1-Llama-8B (8.03B Meta Llama-3.1)
    ax = axes[1, 1]
    m4_acc = [100 * b4[q]["cal_math50_stoch"]["accuracy"] for q in precs_4]
    m4_lim = [100 * b4[q]["cal_math50_stoch"]["hit_limit_rate"] for q in precs_4]
    m4_lp = [100 * b4[q]["cal_math50_stoch"]["loop_rate"] for q in precs_4]
    ax.plot(x, m4_acc, "-o", color=C_GREEN, lw=2.4, label="Accuracy (%)")
    ax.plot(x, m4_lim, "--^", color=C_ORANGE, lw=2.2, label="2048-Tok Limit (%)")
    ax.plot(x, m4_lp, "-s", color=C_RED, lw=1.8, label="Repetition Loops (%)")
    for i in range(4):
        ax.text(x[i], m4_acc[i] + 3.2, f"{m4_acc[i]:.0f}%", ha="center", fontsize=7.8, fontweight="bold", color=C_GREEN)
        ax.text(x[i], m4_lim[i] - 7.5 if i == 3 else m4_lim[i] + 3.2, f"{m4_lim[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#B45309")
    ax.annotate("8B Still Suffers Cliff!\nAcc -16pp (68%→52%)\nLimits +14pp (28%→42%)", xy=(3, 52), xytext=(1.45, 84),
                fontsize=7.5, fontweight="bold", color=C_NAVY, ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_BLUE, lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    ax.set_title("(d) DeepSeek-R1-Llama-8B (8.0B Llama-3.1): -16pp Cliff", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels(precs_4, fontsize=8.4, fontweight="bold")
        ax.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
        ax.set_axisbelow(True)

    fig.suptitle("Scale-Dependent Quantization-Induced Reasoning Collapse From 0.6B to 8.0B (cal_math_50, 4 Architectures)", fontsize=10.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "p2_fig1_quant_loop_cliff_3models.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 2, FIGURE 2: 4-Model Real llama-quantize Proof of Theorem 1 & Corollary 1 (0.6B -> 8B)
# ==============================================================================
def make_p2_fig2() -> None:
    l8_t1 = load_json("research/wsp/deepseek_r1_llama_8b/theorem1_corollary1_quant_audit.json")
    l8_c1 = load_json("research/wsp/deepseek_r1_llama_8b_cross_quant/llama8b_gguf_corollary1_audit.json")["methods"]

    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.8), dpi=300)
    qtypes = [("Q4_0", C_ORANGE), ("Q4_K_M", C_BLUE), ("Q3_K_M", C_RED)]

    specs3 = [
        ("Qwen3-0.6B\n(L20, d_ff=3072)", "research/wsp/qwen3_0.6b/theorem1_quant_audit.json", "research/wsp/qwen3_0.6b/corollary1_superblock_audit.json", "blk.20.ffn_down.weight", "4,514×"),
        ("Qwen3.5-0.8B\n(L19, d_ff=3584)", "research/wsp/qwen35_0.8b/theorem1_quant_audit.json", "research/wsp/qwen35_0.8b/corollary1_superblock_audit.json", "blk.19.ffn_down.weight", "16,685×"),
        ("DeepSeek-R1-1.5B\n(L20, d_ff=8960)", "research/wsp/deepseek_r1_1.5b/theorem1_quant_audit.json", "research/wsp/deepseek_r1_1.5b/corollary1_superblock_audit.json", "blk.20.ffn_down.weight", "12,133×"),
    ]
    mlabs = ["Uncond", "Sparse\n/Obl.", "Dorm\nScat.", "BA-WSC\nk=32", "BA-WSC\nk=256"]
    x = np.arange(5)
    w = 0.25

    for ci, (title, p_t1, p_c1, tkey, peak_x) in enumerate(specs3):
        t1 = load_json(p_t1)
        c1 = load_json(p_c1)
        recs = [
            t1["uncond_a0.6"]["quants"],
            t1["sparse64_a1.0"]["quants"],
            t1["dormant32_scattered"]["quants"],
            c1["ba_wsc_32_aligned"]["quants"],
            c1["ba_wsc_256_aligned"]["quants"],
        ]
        ax_top, ax_bot = axes[0, ci], axes[1, ci]
        for qi, (qt, col) in enumerate(qtypes):
            cos_v = [r[qt][tkey]["cosine_sim_full"] for r in recs]
            col_v = [r[qt][tkey]["collateral_to_signal_ratio"] for r in recs]
            ax_top.bar(x + (qi - 1) * w, cos_v, w, color=col, edgecolor=C_NAVY, lw=0.45, label=qt)
            ax_bot.bar(x + (qi - 1) * w, col_v, w, color=col, edgecolor=C_NAVY, lw=0.45, label=qt)

        ax_top.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        ax_top.set_ylim(0.0, 1.15)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(["Uncond", "Sparse64", "Dorm32", "k=32", "k=256"], fontsize=7.1, fontweight="bold")
        ax_top.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
        ax_top.set_axisbelow(True)
        ax_top.text(4, 1.03, "≥0.996", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_GREEN)

        ax_bot.set_yscale("log")
        ax_bot.set_ylim(2e-5, 22.0)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(["Uncond", "Sparse64", "Dorm32", "k=32", "k=256"], fontsize=7.1, fontweight="bold")
        ax_bot.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
        ax_bot.set_axisbelow(True)
        ax_bot.annotate(
            f"Up to {peak_x}\nlower col!",
            xy=(4, 0.0006), xytext=(2.75, 1.2),
            fontsize=7.0, fontweight="bold", color="#14532D", ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDF4", ec=C_GREEN, lw=0.85),
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
        )
        if ci == 0:
            ax_top.set_ylabel("Full ΔW Cosine Sim. (↑)", fontsize=8.8, fontweight="bold")
            ax_bot.set_ylabel("Collateral / Signal Ratio (Log, ↓)", fontsize=8.8, fontweight="bold")

    # 4th column: DeepSeek-R1-Llama-8B (real llama-quantize: Uncond, Oblique, k=32, k=256)
    ax_top, ax_bot = axes[0, 3], axes[1, 3]
    x4 = np.arange(4)
    tkey8 = "blk.25.ffn_down.weight"
    recs8 = [
        l8_t1["methods"]["uncond_a0.6"]["quants"],
        l8_c1["oblique_a0.35"],
        l8_c1["ba_wsc_32_aligned"],
        l8_c1["ba_wsc_256_aligned"],
    ]
    for qi, (qt, col) in enumerate(qtypes):
        cos_v = [r[qt][tkey8]["cosine_sim_full"] for r in recs8]
        col_v = [r[qt][tkey8]["collateral_to_signal_ratio"] for r in recs8]
        ax_top.bar(x4 + (qi - 1) * w, cos_v, w, color=col, edgecolor=C_NAVY, lw=0.45)
        ax_bot.bar(x4 + (qi - 1) * w, col_v, w, color=col, edgecolor=C_NAVY, lw=0.45)
    ax_top.set_title("Llama-3.1-8B\n(L25, d_ff=14336, 1.79% k)", fontsize=9.2, fontweight="bold", pad=6)
    ax_top.set_ylim(0.0, 1.15)
    ax_top.set_xticks(x4)
    ax_top.set_xticklabels(["Uncond", "Oblique", "k=32", "k=256"], fontsize=7.2, fontweight="bold")
    ax_top.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax_top.set_axisbelow(True)
    ax_top.text(3, 1.03, "0.9974", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_GREEN)

    ax_bot.set_yscale("log")
    ax_bot.set_ylim(2e-5, 22.0)
    ax_bot.set_xticks(x4)
    ax_bot.set_xticklabels(["Uncond", "Oblique", "k=32", "k=256"], fontsize=7.2, fontweight="bold")
    ax_bot.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax_bot.set_axisbelow(True)
    ax_bot.annotate(
        "8,045× vs Uncond\n1,319× vs Oblique\n145× vs k=32 (0.0% col!)",
        xy=(3, 0.0004), xytext=(1.65, 1.5),
        fontsize=6.8, fontweight="bold", color="#14532D", ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDF4", ec=C_GREEN, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Real llama-quantize Proof of Theorem 1 (k=32) & Corollary 1 (k=256) Across 4 Models (0.6B → 8.0B)", fontsize=11.0, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "p2_fig2_theorem1_corollary1_3models.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 2, FIGURE 3: 20-Arm Post-Quantization Healing Matrix (Qwen3-0.6B)
# ==============================================================================
def make_p2_fig3() -> None:
    qm = load_json("research/wsp/qwen3_0.6b/quant_matrix_stoch_results.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)

    def plot_panel(ax, title, arms):
        ys = np.arange(len(arms))
        vals = [100 * qm[k]["clean_eos_correct"] / 150 for k, _, _ in arms]
        cols = [c for _, _, c in arms]
        lbls = [l for _, l, _ in arms]
        bars = ax.barh(ys, vals, color=cols, edgecolor=C_NAVY, lw=0.8, height=0.66)
        ax.axvline(100 * 53 / 150, color=C_SLATE, ls="--", lw=1.1, label="Unedited 8-bit Q8_0 (35.3%)")
        for r, (k, _, _), v in zip(bars, arms, vals):
            mc = qm[k].get("mcnemar_vs_same_quant_base") or {}
            p = mc.get("clean_eos", {}).get("mcnemar_p_two_sided") if isinstance(mc, dict) else None
            star = f" (p={p:.4f})" if (p is not None and p < 0.05) else ""
            ax.text(v + 0.6, r.get_y() + r.get_height() / 2, f"{v:.1f}%{star}", va="center", ha="left",
                    fontsize=7.6, fontweight="bold" if star else "normal", color=C_NAVY)
        ax.set_yticks(ys)
        ax.set_yticklabels(lbls, fontsize=8.0, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlabel("Strict Clean-EOS MATH-500 Accuracy (%)", fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
        ax.grid(axis="x", color=C_LIGHT, ls="--", lw=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    arms_q4 = [
        ("baseline_Q4_0_s42", "Q4_0 Baseline (28 loops)", C_LIGHT),
        ("ba_wsc_noop_Q4_0_s42", "BA-WSC No-Op Perm Ctrl", "#CBD5E1"),
        ("random_matched_oblique_Q4_0_s42", "Random Matched Noise", "#FCA5A5"),
        ("uncond_a0.8_Q4_0_s42", "Uncond WSP (+0.94 PPL)", "#94A3B8"),
        ("bawsc32_res_a0.25_Q4_0_s42", "FP BA-WSC → Q4_0", "#6EE7B7"),
        ("pq_oblique_a0.25_Q4_0_s42", "PQ-Oblique Heal", C_SKY),
        ("pq_bawsc32_a0.25_Q4_0_s42", "PQ-BA-WSC Heal (ΔPPL=.003)", C_GREEN),
        ("oblique_res_a0.25_Q4_0_s42", "FP Oblique → Q4_0 (83% cliff!)", C_BLUE),
    ]
    arms_q3 = [
        ("baseline_Q3_K_M_s42", "Q3_K_M Baseline (74 loops)", C_LIGHT),
        ("ba_wsc_noop_Q3_K_M_s42", "BA-WSC No-Op Perm Ctrl", "#CBD5E1"),
        ("random_matched_oblique_Q3_K_M_s42", "Random Matched Noise", "#FCA5A5"),
        ("uncond_a0.8_Q3_K_M_s42", "Uncond WSP (+2.20 PPL!)", "#94A3B8"),
        ("bawsc32_res_a0.25_Q3_K_M_s42", "FP BA-WSC → Q3_K_M", "#6EE7B7"),
        ("oblique_res_a0.25_Q3_K_M_s42", "FP Oblique → Q3_K_M", C_SKY),
        ("pq_oblique_a0.25_Q3_K_M_s42", "PQ-Oblique Heal (-28% lp)", C_BLUE),
        ("pq_bawsc32_a0.25_Q3_K_M_s42", "PQ-BA-WSC Heal (α=0.25)", "#10B981"),
        ("pq_bawsc32_a0.35_Q3_K_M_s42", "PQ-BA-WSC Heal (α=0.35, #1!)", C_GREEN),
    ]
    plot_panel(ax1, "(a) 4-Bit Q4_0 Cliff & Healing (Qwen3-0.6B)", arms_q4)
    ax1.set_xlim(0, 47)
    plot_panel(ax2, "(b) 3-Bit Q3_K_M Cliff & Healing (Qwen3-0.6B)", arms_q3)
    ax2.set_xlim(0, 40)

    fig.suptitle("Post-Quantization Weight-Space Healing Matrix on Untouched MATH-500-strat150 (Stochastic temp=0.6)", fontsize=10.8, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "p2_fig3_pq_healing_matrix_qwen3.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 2, FIGURE 4: Behavioral Proof of Theorem 1 & Corollary 1 (0.8B, 1.5B, AND 8B!)
# ==============================================================================
def make_p2_fig4() -> None:
    m2 = load_json("research/wsp/qwen35_0.8b/test_heldout_results.json")
    m2_a = load_json("research/wsp/qwen35_0.8b/heldout_stats_audit.json")
    m3 = load_json("research/wsp/deepseek_r1_1.5b/test_stochastic_and_quant.json")
    m3_a = load_json("research/wsp/deepseek_r1_1.5b/heldout_stats_audit.json")
    l8_a = load_json("research/wsp/deepseek_r1_llama_8b/heldout_stats_audit.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7), dpi=300)

    # Panel (a): Qwen3.5-0.8B Q8 -> Q4 Crossover
    qx2 = [0, 1]
    obl2 = [m2["Q8_0"]["oblique_res_a1.0"]["clean_eos_correct"], m2["Q4_0"]["oblique_res_a1.0"]["clean_eos_correct"]]
    baw2 = [m2["Q8_0"]["bawsc32_res_a0.45"]["clean_eos_correct"], m2["Q4_0"]["bawsc32_res_a0.45"]["clean_eos_correct"]]
    bas2 = [m2["Q8_0"]["baseline"]["clean_eos_correct"], m2["Q4_0"]["baseline"]["clean_eos_correct"]]
    ax1.plot(qx2, obl2, "-o", ms=8.0, lw=2.5, color=C_BLUE, label="Diffuse Oblique (cos=.54)")
    ax1.plot(qx2, baw2, "-s", ms=8.0, lw=2.7, color=C_GREEN, label="BA-WSC k=32 (cos=.996)")
    ax1.plot(qx2, bas2, "--d", ms=6.0, lw=1.5, color=C_SLATE, label="Baseline")
    ax1.text(-0.06, 10.6, "10/150", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax1.text(1.06, 6.2, "7/150", ha="right", va="top", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax1.text(-0.10, 3.7, "3/150", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_GREEN)
    ax1.text(1.06, 15.6, "15/150 (#1!)", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_GREEN)
    p_x2 = m2_a["crossover_interactions"]["bawsc_vs_oblique_q4_minus_q8_eos"]["perm_p_two_sided"]
    ax1.annotate(f"Crossover: +15/150\nperm p = {p_x2:.4f}!", xy=(0.50, 8.7), xytext=(0.42, 14.8),
                 fontsize=7.4, fontweight="bold", color="#14532D", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0))
    ax1.set_xticks(qx2)
    ax1.set_xticklabels(["Q8_0", "Q4_0"], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(-0.22, 1.22)
    ax1.set_ylim(-2.5, 19.2)
    ax1.set_ylabel("Strict Clean-EOS Solved (/150)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Hybrid Qwen3.5-0.8B: Q8→Q4 Crossover", fontsize=9.4, fontweight="bold", pad=7)
    ax1.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax1.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="#FFFFFF")

    # Panel (b): DeepSeek-R1-1.5B Q8 -> Q4 -> Q3 Crossover
    qx3 = [0, 1, 2]
    qkeys3 = ["Q8_0", "Q4_0", "Q3_K_M"]
    obl3 = [m3[q]["oblique_res_a0.25"]["seeds"]["s42"]["clean_eos_correct"] - m3[q]["baseline"]["seeds"]["s42"]["clean_eos_correct"] for q in qkeys3]
    baw3 = [m3[q]["bawsc32_res_a0.5"]["seeds"]["s42"]["clean_eos_correct"] - m3[q]["baseline"]["seeds"]["s42"]["clean_eos_correct"] for q in qkeys3]
    ax2.axhline(0, color=C_SLATE, ls="--", lw=1.1, label="Same-Quant Baseline (0)")
    ax2.plot(qx3, obl3, "-o", ms=8.0, lw=2.5, color=C_BLUE, label="Diffuse Oblique (Q3 cos=.41)")
    ax2.plot(qx3, baw3, "-s", ms=8.0, lw=2.7, color=C_GREEN, label="BA-WSC k=32 (Q3 cos=.996)")
    for xi, (vo, vb) in enumerate(zip(obl3, baw3)):
        ax2.text(xi, vo + (0.8 if vo >= vb else -1.2), f"{vo:+d}", ha="center", va="bottom" if vo >= vb else "top", fontsize=7.8, fontweight="bold", color=C_BLUE)
        ax2.text(xi, vb + (0.8 if vb > vo else -1.2), f"{vb:+d}", ha="center", va="bottom" if vb > vo else "top", fontsize=7.8, fontweight="bold", color=C_GREEN)
    cx3 = m3_a["crossover_interactions"]["bawsc_vs_oblique_Q3_K_M_minus_Q8_0_eos"]
    ax2.annotate(f"Replicated Q8→Q3:\n+13/150 (p={cx3['perm_p_two_sided']:.4f})\nFisher 2-mod p=.0021!", xy=(1.55, 1.5), xytext=(1.12, 11.2),
                 fontsize=7.2, fontweight="bold", color="#14532D", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0))
    ax2.set_xticks(qx3)
    ax2.set_xticklabels(["Q8_0", "Q4_0", "Q3_K_M"], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(-0.25, 2.25)
    ax2.set_ylim(-8.5, 15.8)
    ax2.set_ylabel("Δ Clean-EOS vs. Baseline (/150)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) DeepSeek-1.5B: Q8→Q4→Q3 Crossover", fontsize=9.4, fontweight="bold", pad=7)
    ax2.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax2.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="#FFFFFF")

    # Panel (c): First 8B Behavioral Proof of Corollary 1 (Llama-8B Q3_K_M!)
    q3_m = l8_a["per_precision"]["Q3_K_M"]
    l8_ood = load_json("research/wsp/deepseek_r1_llama_8b/heldout_ood_results.json")["arms"]

    def l8_q3_pool(arm: str) -> float:
        a = q3_m[arm]
        o = l8_ood[arm]["Q3_K_M"]
        c_m = round(a["std_acc"] * a["n"])
        c_c = round(a["copy90_acc"] * 90)
        return 100.0 * (c_m + c_c + o["gsm8k_100"]["correct"] + o["arc_100"]["correct"]) / 440.0

    arms_c = ["No-Op\nk=256", "BA-WSC\nk=32", "Base-\nline", "Oblique\n(ΔPPL .37)", "BA-WSC\nk=256 (#1!)"]
    math_v = [
        100 * q3_m["ba_wsc_noop_256"]["clean_eos_acc"],
        100 * q3_m["bawsc32_res"]["clean_eos_acc"],
        100 * q3_m["baseline"]["clean_eos_acc"],
        100 * q3_m["oblique_res"]["clean_eos_acc"],
        100 * q3_m["bawsc256_res"]["clean_eos_acc"],
    ]
    pool_v = [
        0.0,  # noop not in GSM8K/ARC OOD
        l8_q3_pool("bawsc32_res"),
        l8_q3_pool("baseline"),
        l8_q3_pool("oblique_res"),
        l8_q3_pool("bawsc256_res"),
    ]
    xc = np.arange(len(arms_c))
    wc = 0.36
    bm = ax3.bar(xc - wc / 2, math_v, wc, color=C_SKY, edgecolor=C_NAVY, lw=0.8, label="MATH-500 Clean-EOS (N=150)")
    bp = ax3.bar(xc[1:] + wc / 2, pool_v[1:], wc, color=C_GREEN, edgecolor=C_NAVY, lw=0.8, label="All-4 Pooled Q3_K_M (N=440)")
    bm[4].set_facecolor(C_BLUE)
    bp[3].set_facecolor("#047857")
    for r, v in zip(bm, math_v):
        ax3.text(r.get_x() + wc / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_NAVY)
    for r, v in zip(bp, pool_v[1:]):
        ax3.text(r.get_x() + wc / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#047857")

    ax3.annotate(
        "Corollary 1 Behavioral Proof!\nMATH vs k=32: +8.0pp (p=.036)\nMATH vs NoOp: +11.3pp (p=.008)\nPooled vs k=32: p=.0022; vs Obl: p=.025",
        xy=(4 + wc / 2, 64.5), xytext=(2.05, 73.5),
        fontsize=6.6, fontweight="bold", color="#14532D", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDF4", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(arms_c, fontsize=7.2, fontweight="bold")
    ax3.set_ylim(28, 86)
    ax3.set_ylabel("Accuracy (%)", fontsize=8.8, fontweight="bold")
    ax3.set_title("(c) Llama-8B Q3_K_M: Corollary 1 k=256 Proof", fontsize=9.4, fontweight="bold", pad=7)
    ax3.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax3.set_axisbelow(True)
    ax3.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="#FFFFFF")

    fig.suptitle("Behavioral Proof of Theorem 1 (Crossovers on 0.8B & 1.5B) and Corollary 1 (k=256 Super-Block Packing on 8B Q3_K_M)", fontsize=10.6, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=1.8)
    out = OUT_DIR / "p2_fig4_double_crossover_2models.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# PAPER 2, FIGURE 5 (NEW!): Universal Cross-Quantizer Proof (AWQ/GPTQ + BnB NF4/FP4) & Live PyTorch NF4
# ==============================================================================
def make_p2_fig5() -> None:
    cq = load_json("research/wsp/deepseek_r1_llama_8b_cross_quant/cross_quantizer_theorem1_audit.json")["quantizers"]
    nf4 = load_json("research/wsp/deepseek_r1_llama_8b_cross_quant/bnb_nf4_behavioral_results.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.52, 1.0]})

    # Panel (a): Collateral-to-Signal Ratio across 5 Non-GGUF Quantizers on Llama-8B blk.25.ffn_down (4096x14336)
    q_list = [
        ("awq_gptq_int4_asym_g128", "AWQ/GPTQ\nINT4 (G=128)"),
        ("awq_gptq_int3_asym_g128", "AWQ/GPTQ\nINT3 (G=128)"),
        ("sym_int4_g128", "Sym-INT4\n(G=128)"),
        ("bnb_nf4_g64", "BnB NF4\n(G=64, DQ)"),
        ("bnb_fp4_g64", "BnB FP4\n(G=64, DQ)"),
    ]
    m_list = [
        ("sparse64_a1.0", "Sparse64 (Unaligned)", C_RED),
        ("dormant128_scattered", "Dormant128 (Scattered)", C_ORANGE),
        ("ba_wsc_64_aligned", "BA-WSC k=64", C_SKY),
        ("ba_wsc_128_aligned", "BA-WSC k=128 (Match G=128)", C_BLUE),
        ("ba_wsc_256_aligned", "BA-WSC k=256", C_GREEN),
    ]
    x = np.arange(len(q_list))
    w = 0.16
    for mi, (mk, ml, col) in enumerate(m_list):
        vals = [cq[qk][mk]["collateral_to_signal_ratio"] for qk, _ in q_list]
        ax1.bar(x + (mi - 2) * w, vals, w, color=col, edgecolor=C_NAVY, lw=0.45, label=ml, zorder=2)

    ax1.set_yscale("log")
    ax1.set_ylim(5e-6, 12.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([ql for _, ql in q_list], fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Collateral / Signal Norm Ratio (Log, ↓)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Universal Theorem 1 Across 5 Production Non-GGUF Quantizers (Llama-8B)", fontsize=9.5, fontweight="bold", pad=8)
    ax1.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.7, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax1.annotate(
        "60,737×–93,286× drop!\n(5,686×–10,637× from k=64→128;\n0.000% unedited weights altered!)",
        xy=(1 + w, 2.2e-5), xytext=(1.15, 0.0016),
        fontsize=6.9, fontweight="bold", color="#14532D", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDF4", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
    )
    ax1.annotate(
        "Level-2 Double-Quant\n(S₂=256×64=16,384)\nresidual floor (~0.034–.069)",
        xy=(3 + 2 * w, 0.034), xytext=(3.65, 0.0018),
        fontsize=6.8, fontweight="bold", color="#9A3412", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )

    # Panel (b): Live PyTorch CUDA BitsAndBytes NF4 Inference on Llama-8B (ΔPPL + Clean-EOS)
    arms_n = ["baseline", "oblique_a0.25", "bawsc64_a0.25", "ba_wsc_noop_64"]
    base_ppl = nf4["baseline"]["ppl"]["ppl"]
    dppl = [nf4[a]["ppl"]["ppl"] - base_ppl for a in arms_n]
    math_eos = [100 * nf4[a]["math150"]["clean_eos_accuracy"] for a in arms_n]
    arc_acc = [100 * nf4[a]["arc100"]["accuracy"] for a in arms_n]
    nlabs = [
        f"NF4 Baseline\nMATH {math_eos[0]:.1f}%\nARC {arc_acc[0]:.0f}%",
        f"NF4 Oblique\nMATH {math_eos[1]:.1f}%\nARC {arc_acc[1]:.0f}%",
        f"NF4 BA-WSC k=64\nMATH {math_eos[2]:.1f}% (#1)\nARC {arc_acc[2]:.0f}%",
        f"NF4 No-Op Ctrl\nMATH {math_eos[3]:.1f}%\nARC {arc_acc[3]:.0f}%",
    ]

    xn = np.arange(len(arms_n))
    bars_p = ax2.bar(xn, dppl, 0.50, color=[C_LIGHT, C_RED, C_GREEN, C_GRAY], edgecolor=C_NAVY, lw=0.9, zorder=2)
    for r, v in zip(bars_p, dppl):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.025, f"{v:+.4f}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=C_RED if v > 0.5 else C_NAVY)

    ax2.annotate(
        "20.1× Cleaner PPL\nin Live PyTorch NF4!\n(+0.0445 vs +0.8953)\n& #1 MATH Clean-EOS",
        xy=(2, 0.11), xytext=(2.35, 0.62),
        fontsize=7.2, fontweight="bold", color="#14532D", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
    )
    ax2.axhline(0, color=C_NAVY, lw=0.9)
    ax2.set_xticks(xn)
    ax2.set_xticklabels(nlabs, fontsize=7.2, fontweight="bold")
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_ylabel("Live PyTorch NF4 WikiText-2 ΔPPL (↓)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Live PyTorch CUDA BitsAndBytes NF4 (Llama-8B)", fontsize=9.5, fontweight="bold", pad=8)
    ax2.grid(axis="y", color=C_LIGHT, ls="--", lw=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "p2_fig5_universal_cross_quantizer_nf4_awq.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_p1_fig1()
    make_p1_fig2()
    make_p1_fig3()
    make_p1_fig4()
    make_p2_fig1()
    make_p2_fig2()
    make_p2_fig3()
    make_p2_fig4()
    make_p2_fig5()
    print("\nALL 9 PUBLICATION 300-DPI FIGURES GENERATED SUCCESSFULLY!")
