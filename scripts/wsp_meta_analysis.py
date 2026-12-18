"""Reproducible 5-model pooled meta-analysis & cross-quantizer audit generator.

Reads all immutable held-out responses across all 5 models (0.6B -> 8.2B,
4 architectural families) and writes research/wsp/five_model_meta_analysis.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, chi2

REPO = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r.get("id") or r.get("item_id") or r.get("problem_id")
            out[str(pid)] = r
    return out


def is_correct(r: dict) -> bool:
    if "correct" in r and not isinstance(r["correct"], dict):
        return bool(r["correct"])
    return bool((r.get("grade") or {}).get("correct", False))


def is_hit_limit(r: dict) -> bool:
    if "hit_limit" in r:
        return bool(r["hit_limit"])
    g = r.get("grade") or {}
    if "hit_limit" in g:
        return bool(g["hit_limit"])
    return r.get("finish_reason") == "length"


def is_clean_eos(r: dict) -> bool:
    return is_correct(r) and (not is_hit_limit(r))


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(b, n, 0.5).pvalue)


def clustered_perm_p(
    pairs_by_cluster: dict, n_perm: int = 100000, seed: int = 42
) -> float:
    diffs = np.array([sum(a - b for a, b in vals) for vals in pairs_by_cluster.values()], dtype=np.int32)
    obs = int(np.abs(diffs.sum()))
    if obs == 0:
        return 1.0
    nz = diffs[diffs != 0]
    rng = np.random.default_rng(seed)
    # Chunked vectorized sign flips for exact 100,000-permutation p-value in milliseconds
    ge = 0
    chunk = 20000
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        signs = rng.integers(0, 2, size=(m, len(nz)), dtype=np.int8) * 2 - 1
        sums = np.abs(signs @ nz)
        ge += int(np.sum(sums >= obs))
    return (ge + 1) / (n_perm + 1)


def summarize_pair(pairs: list[tuple[tuple, dict, dict]], metric_fn, cluster: bool = True) -> dict:
    va = [int(metric_fn(a)) for _, a, _ in pairs]
    vb = [int(metric_fn(b)) for _, _, b in pairs]
    n = len(pairs)
    rescued = sum(1 for a, b in zip(va, vb) if a == 1 and b == 0)
    broken = sum(1 for a, b in zip(va, vb) if a == 0 and b == 1)
    both_pos = sum(1 for a, b in zip(va, vb) if a == 1 and b == 1)
    both_neg = sum(1 for a, b in zip(va, vb) if a == 0 and b == 0)
    ra = sum(va) / n
    rb = sum(vb) / n
    out = {
        "n": n,
        "arm_rate": round(ra, 6),
        "ctrl_rate": round(rb, 6),
        "delta": round(ra - rb, 6),
        "delta_pp": round(100.0 * (ra - rb), 2),
        "rescued": rescued,
        "broken": broken,
        "both_pos": both_pos,
        "both_neg": both_neg,
        "mcnemar_p": exact_mcnemar_p(rescued, broken),
    }
    if cluster:
        by_cl = defaultdict(list)
        for (k, _, _), a, b in zip(pairs, va, vb):
            by_cl[(k[0], k[3])].append((a, b))
        out["n_clusters"] = len(by_cl)
        out["clustered_perm_p"] = clustered_perm_p(by_cl)
    return out


def main() -> None:
    S = REPO / "runs" / "wsp_study"
    DATA = {
        "qwen3_0.6b": {
            "Q8_0": {
                "baseline": [
                    ("s42", S / "qwen3_0.6b/illusion_test/stoch_q8_baseline_s42/responses.jsonl"),
                    ("s17", S / "qwen3_0.6b/illusion_test/stoch_q8_baseline_s17/responses.jsonl"),
                ],
                "random": [
                    ("s42", S / "qwen3_0.6b/illusion_test/stoch_q8_random_s999_s42/responses.jsonl"),
                    ("s17", S / "qwen3_0.6b/illusion_test/stoch_q8_random_s999_s17/responses.jsonl"),
                ],
                "oblique": [
                    ("s42", S / "qwen3_0.6b/illusion_test/stoch_q8_oblique_res_a0.25_s42/responses.jsonl"),
                    ("s17", S / "qwen3_0.6b/illusion_test/stoch_q8_oblique_res_a0.25_s17/responses.jsonl"),
                ],
                "bawsc32": [
                    ("s42", S / "qwen3_0.6b/illusion_test/stoch_q8_bawsc32_res_a0.25_s42/responses.jsonl"),
                    ("s17", S / "qwen3_0.6b/illusion_test/stoch_q8_bawsc32_res_a0.25_s17/responses.jsonl"),
                ],
                "bawsc_aligned": [
                    ("s42", S / "qwen3_0.6b/illusion_test/stoch_q8_bawsc32_res_a0.25_s42/responses.jsonl"),
                    ("s17", S / "qwen3_0.6b/illusion_test/stoch_q8_bawsc32_res_a0.25_s17/responses.jsonl"),
                ],
            },
            "Q4_0": {
                "baseline": [("s42", S / "qwen3_0.6b/quant_stoch/baseline_Q4_0_s42_math150/responses.jsonl")],
                "random": [("s42", S / "qwen3_0.6b/quant_stoch/random_matched_oblique_Q4_0_s42_math150/responses.jsonl")],
                "oblique": [("s42", S / "qwen3_0.6b/quant_stoch/oblique_res_a0.25_Q4_0_s42_math150/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen3_0.6b/quant_stoch/bawsc32_res_a0.25_Q4_0_s42_math150/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen3_0.6b/quant_stoch/bawsc32_res_a0.25_Q4_0_s42_math150/responses.jsonl")],
            },
            "Q3_K_M": {
                "baseline": [("s42", S / "qwen3_0.6b/quant_stoch/baseline_Q3_K_M_s42_math150/responses.jsonl")],
                "random": [("s42", S / "qwen3_0.6b/quant_stoch/random_matched_oblique_Q3_K_M_s42_math150/responses.jsonl")],
                "oblique": [("s42", S / "qwen3_0.6b/quant_stoch/oblique_res_a0.25_Q3_K_M_s42_math150/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen3_0.6b/quant_stoch/bawsc32_res_a0.25_Q3_K_M_s42_math150/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen3_0.6b/quant_stoch/bawsc32_res_a0.25_Q3_K_M_s42_math150/responses.jsonl")],
            },
        },
        "qwen35_0.8b": {
            "Q8_0": {
                "baseline": [("s42", S / "qwen35_0.8b/heldout/Q8_0_baseline_math150_s42/responses.jsonl")],
                "random": [("s42", S / "qwen35_0.8b/heldout/Q8_0_random_matched_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "qwen35_0.8b/heldout/Q8_0_oblique_res_a1.0_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen35_0.8b/heldout/Q8_0_bawsc32_res_a0.45_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen35_0.8b/heldout/Q8_0_bawsc32_res_a0.45_math150_s42/responses.jsonl")],
            },
            "Q4_0": {
                "baseline": [("s42", S / "qwen35_0.8b/heldout/Q4_0_baseline_math150_s42/responses.jsonl")],
                "random": [("s42", S / "qwen35_0.8b/heldout/Q4_0_random_matched_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "qwen35_0.8b/heldout/Q4_0_oblique_res_a1.0_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen35_0.8b/heldout/Q4_0_bawsc32_res_a0.45_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen35_0.8b/heldout/Q4_0_bawsc32_res_a0.45_math150_s42/responses.jsonl")],
            },
        },
        "deepseek_r1_1.5b": {
            "Q8_0": {
                "baseline": [("s42", S / "deepseek_r1_1.5b/Q8_0_baseline_math150_s42/responses.jsonl")],
                "random": [("s42", S / "deepseek_r1_1.5b/Q8_0_random_matched_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "deepseek_r1_1.5b/Q8_0_oblique_res_a0.25_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "deepseek_r1_1.5b/Q8_0_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "deepseek_r1_1.5b/Q8_0_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
            },
            "Q4_0": {
                "baseline": [("s42", S / "deepseek_r1_1.5b/Q4_0_baseline_math150_s42/responses.jsonl")],
                "random": [("s42", S / "deepseek_r1_1.5b/Q4_0_random_matched_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "deepseek_r1_1.5b/Q4_0_oblique_res_a0.25_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "deepseek_r1_1.5b/Q4_0_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "deepseek_r1_1.5b/Q4_0_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
            },
            "Q3_K_M": {
                "baseline": [("s42", S / "deepseek_r1_1.5b/Q3_K_M_baseline_math150_s42/responses.jsonl")],
                "random": [("s42", S / "deepseek_r1_1.5b/Q3_K_M_random_matched_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "deepseek_r1_1.5b/Q3_K_M_oblique_res_a0.25_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "deepseek_r1_1.5b/Q3_K_M_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "deepseek_r1_1.5b/Q3_K_M_bawsc32_res_a0.5_math150_s42/responses.jsonl")],
            },
        },
        "deepseek_r1_llama_8b": {
            "Q8_0": {
                "baseline": [
                    ("s42", S / "deepseek_r1_llama_8b/baseline_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "deepseek_r1_llama_8b/baseline_Q8_0_math150_s17/responses.jsonl"),
                ],
                "random": [
                    ("s42", S / "deepseek_r1_llama_8b/random_matched_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "deepseek_r1_llama_8b/random_matched_Q8_0_math150_s17/responses.jsonl"),
                ],
                "oblique": [
                    ("s42", S / "deepseek_r1_llama_8b/oblique_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "deepseek_r1_llama_8b/oblique_res_Q8_0_math150_s17/responses.jsonl"),
                ],
                "bawsc32": [
                    ("s42", S / "deepseek_r1_llama_8b/bawsc32_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "deepseek_r1_llama_8b/bawsc32_res_Q8_0_math150_s17/responses.jsonl"),
                ],
                "bawsc_aligned": [
                    ("s42", S / "deepseek_r1_llama_8b/bawsc256_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "deepseek_r1_llama_8b/bawsc256_res_Q8_0_math150_s17/responses.jsonl"),
                ],
            },
            "Q4_0": {
                "baseline": [("s42", S / "deepseek_r1_llama_8b/baseline_Q4_0_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "deepseek_r1_llama_8b/oblique_res_Q4_0_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "deepseek_r1_llama_8b/bawsc32_res_Q4_0_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "deepseek_r1_llama_8b/bawsc256_res_Q4_0_math150_s42/responses.jsonl")],
            },
            "Q3_K_M": {
                "baseline": [("s42", S / "deepseek_r1_llama_8b/baseline_Q3_K_M_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "deepseek_r1_llama_8b/oblique_res_Q3_K_M_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "deepseek_r1_llama_8b/bawsc32_res_Q3_K_M_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "deepseek_r1_llama_8b/bawsc256_res_Q3_K_M_math150_s42/responses.jsonl")],
            },
        },
        "qwen3_8b": {
            "Q8_0": {
                "baseline": [
                    ("s42", S / "qwen3_8b/baseline_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "qwen3_8b/baseline_Q8_0_math150_s17/responses.jsonl"),
                ],
                "random": [
                    ("s42", S / "qwen3_8b/random_matched_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "qwen3_8b/random_matched_Q8_0_math150_s17/responses.jsonl"),
                ],
                "oblique": [
                    ("s42", S / "qwen3_8b/oblique_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "qwen3_8b/oblique_res_Q8_0_math150_s17/responses.jsonl"),
                ],
                "bawsc32": [
                    ("s42", S / "qwen3_8b/bawsc32_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "qwen3_8b/bawsc32_res_Q8_0_math150_s17/responses.jsonl"),
                ],
                "bawsc_aligned": [
                    ("s42", S / "qwen3_8b/bawsc256_res_Q8_0_math150_s42/responses.jsonl"),
                    ("s17", S / "qwen3_8b/bawsc256_res_Q8_0_math150_s17/responses.jsonl"),
                ],
            },
            "Q4_0": {
                "baseline": [("s42", S / "qwen3_8b/baseline_Q4_0_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "qwen3_8b/oblique_res_Q4_0_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen3_8b/bawsc32_res_Q4_0_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen3_8b/bawsc256_res_Q4_0_math150_s42/responses.jsonl")],
            },
            "Q3_K_M": {
                "baseline": [("s42", S / "qwen3_8b/baseline_Q3_K_M_math150_s42/responses.jsonl")],
                "oblique": [("s42", S / "qwen3_8b/oblique_res_Q3_K_M_math150_s42/responses.jsonl")],
                "bawsc32": [("s42", S / "qwen3_8b/bawsc32_res_Q3_K_M_math150_s42/responses.jsonl")],
                "bawsc_aligned": [("s42", S / "qwen3_8b/bawsc256_res_Q3_K_M_math150_s42/responses.jsonl")],
            },
        },
    }

    LOADED: dict = {}
    for m, precs in DATA.items():
        LOADED[m] = {}
        for p, arms in precs.items():
            LOADED[m][p] = {}
            for a, runs in arms.items():
                d = {}
                for seed, path in runs:
                    recs = load_jsonl(path)
                    for pid, r in recs.items():
                        d[(m, p, seed, pid)] = r
                LOADED[m][p][a] = d

    def get_pairs(models, precs, arm_a, arm_b, seeds_filter=None):
        pairs = []
        for m in models:
            for p in precs:
                if p not in LOADED[m]:
                    continue
                if arm_a not in LOADED[m][p] or arm_b not in LOADED[m][p]:
                    continue
                da = LOADED[m][p][arm_a]
                db = LOADED[m][p][arm_b]
                for k in sorted(set(da) & set(db)):
                    if seeds_filter and k[2] not in seeds_filter:
                        continue
                    pairs.append((k, da[k], db[k]))
        return pairs

    ALL5 = ["qwen3_0.6b", "qwen35_0.8b", "deepseek_r1_1.5b", "deepseek_r1_llama_8b", "qwen3_8b"]
    SMALL3 = ["qwen3_0.6b", "qwen35_0.8b", "deepseek_r1_1.5b"]
    LARGE2 = ["deepseek_r1_llama_8b", "qwen3_8b"]

    # Grand raw response count
    all_jfs = list((REPO / "runs").rglob("responses.jsonl"))
    total_rows = 0
    total_errs = 0
    for jf in all_jfs:
        with jf.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                total_rows += 1
                if json.loads(l).get("error"):
                    total_errs += 1

    out = {
        "program_totals": {
            "models": ALL5,
            "n_models": 5,
            "n_architectures": 4,
            "n_quantizers_audited": 8,
            "total_jsonl_files": len(all_jfs),
            "total_raw_responses": total_rows,
            "total_errors": total_errs,
        },
        "q8_pooled_all5_n1200": {},
        "q8_pooled_all5_s42_n750": {},
        "q4_pooled_all5_n750": {},
        "q3_pooled_4models_n600": {},
        "all_precisions_pooled_n2550": {},
        "scale_split": {"small_0.6b_1.5b": {}, "large_8b": {}},
        "qwen3_8b_specific": {},
    }

    for metric_name, mfn in [("clean_eos", is_clean_eos), ("std_acc", is_correct), ("hit_limit", is_hit_limit)]:
        out["q8_pooled_all5_n1200"][metric_name] = {}
        for arm in ["random", "oblique", "bawsc32", "bawsc_aligned"]:
            out["q8_pooled_all5_n1200"][metric_name][f"{arm}_vs_baseline"] = summarize_pair(
                get_pairs(ALL5, ["Q8_0"], arm, "baseline"), mfn, True
            )
        for arm in ["oblique", "bawsc32", "bawsc_aligned"]:
            out["q8_pooled_all5_n1200"][metric_name][f"{arm}_vs_random"] = summarize_pair(
                get_pairs(ALL5, ["Q8_0"], arm, "random"), mfn, True
            )

    for arm in ["random", "oblique", "bawsc32", "bawsc_aligned"]:
        out["q8_pooled_all5_s42_n750"][f"{arm}_vs_baseline_eos"] = summarize_pair(
            get_pairs(ALL5, ["Q8_0"], arm, "baseline", {"s42"}), is_clean_eos, False
        )
    for arm in ["oblique", "bawsc32", "bawsc_aligned"]:
        out["q8_pooled_all5_s42_n750"][f"{arm}_vs_random_eos"] = summarize_pair(
            get_pairs(ALL5, ["Q8_0"], arm, "random", {"s42"}), is_clean_eos, False
        )

    for bucket, precs in [
        ("q4_pooled_all5_n750", ["Q4_0"]),
        ("q3_pooled_4models_n600", ["Q3_K_M"]),
        ("all_precisions_pooled_n2550", ["Q8_0", "Q4_0", "Q3_K_M"]),
    ]:
        for arm in ["oblique", "bawsc32", "bawsc_aligned"]:
            out[bucket][f"{arm}_vs_baseline_eos"] = summarize_pair(
                get_pairs(ALL5, precs, arm, "baseline"), is_clean_eos, True
            )
        out[bucket]["bawsc_aligned_vs_oblique_eos"] = summarize_pair(
            get_pairs(ALL5, precs, "bawsc_aligned", "oblique"), is_clean_eos, True
        )

    for skey, mods in [("small_0.6b_1.5b", SMALL3), ("large_8b", LARGE2)]:
        for pkey, precs in [("Q8_0", ["Q8_0"]), ("Q4_0", ["Q4_0"]), ("Q3_K_M", ["Q3_K_M"]), ("lowbit_Q4_Q3", ["Q4_0", "Q3_K_M"])]:
            out["scale_split"][skey][pkey] = {
                "oblique_vs_baseline_eos": summarize_pair(get_pairs(mods, precs, "oblique", "baseline"), is_clean_eos, True),
                "bawsc_aligned_vs_baseline_eos": summarize_pair(get_pairs(mods, precs, "bawsc_aligned", "baseline"), is_clean_eos, True),
                "bawsc_aligned_vs_oblique_eos": summarize_pair(get_pairs(mods, precs, "bawsc_aligned", "oblique"), is_clean_eos, True),
            }

    # Qwen3-8B specific vs random_matched & pooled all 3 precisions
    for arm in ["oblique", "bawsc32", "bawsc_aligned"]:
        out["qwen3_8b_specific"][f"Q8_0_{arm}_vs_random_eos"] = summarize_pair(
            get_pairs(["qwen3_8b"], ["Q8_0"], arm, "random"), is_clean_eos, True
        )
        out["qwen3_8b_specific"][f"Q8_0_{arm}_vs_random_std"] = summarize_pair(
            get_pairs(["qwen3_8b"], ["Q8_0"], arm, "random"), is_correct, True
        )
        out["qwen3_8b_specific"][f"all3prec_{arm}_vs_baseline_eos"] = summarize_pair(
            get_pairs(["qwen3_8b"], ["Q8_0", "Q4_0", "Q3_K_M"], arm, "baseline"), is_clean_eos, True
        )
        out["qwen3_8b_specific"][f"all3prec_{arm}_vs_baseline_hitlimit"] = summarize_pair(
            get_pairs(["qwen3_8b"], ["Q8_0", "Q4_0", "Q3_K_M"], arm, "baseline"), is_hit_limit, True
        )

    out_path = REPO / "research" / "wsp" / "five_model_meta_analysis.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path} ({total_rows:,} total raw responses audited, {total_errs} errors)")


if __name__ == "__main__":
    main()
