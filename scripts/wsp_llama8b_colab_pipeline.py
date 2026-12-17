"""Day 1 Colab Scale-Up Pipeline: DeepSeek-R1-Distill-Llama-8B (Meta Llama-3.1-8B architecture).

Scales Papers 1 & 2 to a 5.3x larger (8.03B, 32 layers, d_model=4096, d_ff=14336) non-Qwen
architecture on Google Colab A100/L4 CUDA, with strict Drive checkpointing, automatic disk
cleanup, bit-exact HF<->GGUF weight parity checks, and zero-leakage dev->held-out gating.

Key scientific tests executed in this pipeline:
  1. 8B Quantization Cliff (BF16, Q8_0, Q4_K_M, Q4_0, Q3_K_M on WikiText-2 PPL + cal_math_50).
  2. 32-Layer Mechanistic Anatomy (late-MLP surge, Virtual Constant-1 Bias b*, loop separability).
  3. Theorem 1 (k=32) & Corollary 1 (k=256 = 1.79% of d_ff=14336) Real llama-quantize Tensor Audit
     across Q4_K_M, Q4_0, and Q3_K_M (verifying 0.00% super-block collateral for BA-WSC-256).
  4. Strict Anti-Leakage Dev Dose Selection on dev_math_60[:30] (Clean-EOS + dPPL <= 0.5 gate).
  5. Held-Out MATH-500-strat150 + Copy-90 + WikiText-2 PPL across Q8_0 (2 seeds, N=300), Q4_K_M,
     Q4_0, and Q3_K_M comparing baseline, random_matched, uncond_a0.8, oblique_res, bawsc32_res,
     bawsc256_res (FIRST behavioral proof of Corollary 1!), and ba_wsc_noop_256 control.
  6. Greedy-Perturbation Illusion Replication at 8B (Q8_0 temp=0.0 vs. multi-seed temp=0.6).
  7. Held-Out OOD Transfer & Preservation on GSM8K-100 + ARC-Challenge-100 (Q8_0 & Q3_K_M).
  8. Full Statistical Audit (exact McNemar, 100k clustered permutation cl_p, 100k Precision x Method
     double-crossover interaction tests, and zero-error audit).

Usage:
  python -m scripts.wsp_llama8b_colab_pipeline \\
      --stage smoke \\
      --base-gguf /content/wsp_work/DeepSeek-R1-Distill-Llama-8B-BF16.gguf \\
      --hf-dir /content/wsp_work/hf_llama8b \\
      --work-dir /content/wsp_work \\
      --drive-dir /content/drive/MyDrive/wsp_day1_llama8b
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Prefer llama.cpp's newest bundled gguf-py on Colab so Q4_K/Q3_K/Q6_K dequant always matches llama-quantize!
_LLAMA_GGUF_PY = Path("/content/llama.cpp/gguf-py")
if _LLAMA_GGUF_PY.is_dir() and str(_LLAMA_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_LLAMA_GGUF_PY))

import numpy as np
import torch
from gguf import GGUFReader
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.wsp_diagnose_and_compile import load_cal_trajectories
from scripts.wsp_quant_audit import audit_quant_pair
from src.wsp.compiler import (
    analyze_layers,
    collect_layer_activations,
    compile_ba_wsc_noop,
    compile_dormant_if_then,
    compile_oblique_nullspace,
    compile_random_matched,
    compile_sparse_cols,
    compile_uncond_subspace,
)
from src.wsp.gguf_patch import file_sha256, patch_gguf_tensors, quantize_gguf, read_gguf_tensor_f32
from src.wsp.llama_eval import format_messages, mcnemar_exact, measure_perplexity, run_benchmark, wilson_ci


MODEL_NAME = "deepseek_r1_llama_8b"


def detect_gpu_profile() -> dict[str, Any]:
    """Detect CUDA GPU model and VRAM to pick safe, fast batch parallelism."""
    if not torch.cuda.is_available():
        return {"name": "CPU", "vram_gb": 0.0, "par_q8": 2, "par_q4": 2, "ngl_bf16": 0}
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024 ** 3), 2)
    name = props.name
    if vram_gb >= 70.0:
        # A100 80 GB / H100 80 GB
        par_q8, par_q4, ngl_bf16 = 20, 24, 99
    elif vram_gb >= 36.0:
        # A100 40 GB
        par_q8, par_q4, ngl_bf16 = 16, 16, 99
    elif vram_gb >= 20.0:
        # L4 24 GB / A10G 24 GB
        par_q8, par_q4, ngl_bf16 = 8, 12, 99
    else:
        # T4 16 GB
        par_q8, par_q4, ngl_bf16 = 4, 6, 18
    return {
        "name": name,
        "vram_gb": vram_gb,
        "par_q8": par_q8,
        "par_q4": par_q4,
        "ngl_bf16": ngl_bf16,
    }


def ensure_wikitext2_raw(path: Path = Path("datasets/wsp/test_wikitext2_raw.txt")) -> Path:
    """Regenerate gitignored WikiText-2 test text identically to src/wsp/datasets_prep.py if missing."""
    if path.exists() and path.stat().st_size > 100_000:
        return path
    print(f"[setup] Regenerating {path} from Salesforce/wikitext (wikitext-2-raw-v1:test)...", flush=True)
    from datasets import load_dataset

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n".join(x["text"] for x in wt_test)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(test_text, encoding="utf-8", newline="\n")
    print(f"[setup] Wrote {path} ({path.stat().st_size:,} bytes, sha256={file_sha256(path)[:12]})", flush=True)
    return path


def verify_hf_gguf_ffn_parity(hf_dir: Path, base_gguf: Path, check_layers: tuple[int, ...] = (0, 15, 31)) -> dict[str, Any]:
    """Verify bit-exact 0.00e+00 parity on SwiGLU MLP tensors between HF safetensors and BF16 GGUF."""
    from safetensors import safe_open

    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = None

    reader = GGUFReader(str(base_gguf), mode="r")
    gmap = {t.name: t for t in reader.tensors}
    checks = []
    for l_idx in check_layers:
        for hf_suffix, gguf_suffix in [
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ]:
            hf_key = f"model.layers.{l_idx}.{hf_suffix}"
            gguf_key = f"blk.{l_idx}.{gguf_suffix}"
            shard_file = hf_dir / (weight_map[hf_key] if weight_map else "model.safetensors")
            with safe_open(str(shard_file), framework="pt", device="cpu") as sf:
                w_hf = sf.get_tensor(hf_key).float().numpy()
            w_gg = read_gguf_tensor_f32(gmap[gguf_key])
            if w_hf.shape != w_gg.shape:
                raise RuntimeError(f"Shape mismatch on {gguf_key}: HF={w_hf.shape} vs GGUF={w_gg.shape}")
            max_diff = float(np.max(np.abs(w_hf - w_gg)))
            checks.append({"layer": l_idx, "tensor": gguf_key, "shape": list(w_gg.shape), "max_abs_diff": max_diff})
            if max_diff > 1e-6:
                raise RuntimeError(f"HF<->GGUF weight mismatch on {gguf_key}: max_abs_diff={max_diff}")
    del gmap, reader
    return {"verified": True, "max_abs_diff_all": max(c["max_abs_diff"] for c in checks), "checks": checks}


def _safe_unlink(path: Path | None) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _extract_flags(run_dir: Path, ids: list[str]) -> tuple[list[bool], list[bool], list[bool], list[dict[str, Any]]]:
    mp = {
        json.loads(l)["id"]: json.loads(l)
        for l in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    recs = [mp[i] for i in ids]
    std = [bool(r["grade"]["correct"]) for r in recs]
    eos = [
        bool(r["grade"]["correct"])
        and r["finish_reason"] == "stop"
        and bool(r["grade"]["has_think_close"])
        for r in recs
    ]
    cls = [bool(r["grade"]["correct"]) and bool(r["grade"]["has_think_close"]) for r in recs]
    return std, eos, cls, recs


def clustered_sign_flip_p(
    a_by_seed: list[list[bool]],
    b_by_seed: list[list[bool]],
    *,
    n_perm: int = 100_000,
    seed: int = 202601,
) -> dict[str, Any]:
    """Exact problem-clustered paired sign-flip permutation test across multiple seeds."""
    n_seeds = len(a_by_seed)
    n_items = len(a_by_seed[0])
    a_arr = np.array(a_by_seed, dtype=np.float64)  # (S, N)
    b_arr = np.array(b_by_seed, dtype=np.float64)  # (S, N)
    # Per-problem mean difference across seeds
    d_i = np.mean(b_arr - a_arr, axis=0)  # (N,)
    obs = float(np.mean(d_i))
    nonzero = d_i[np.abs(d_i) > 1e-12]
    if len(nonzero) == 0:
        return {"n_seeds": n_seeds, "n_items": n_items, "n_total": n_seeds * n_items, "delta": obs, "cl_p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    # Vectorized in chunks so memory stays tiny
    ge = 0
    chunk = 10_000
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(m, len(nonzero)))
        perm_means = (signs @ nonzero) / n_items
        ge += int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
        done += m
    pval = (ge + 1) / (n_perm + 1)
    return {
        "n_seeds": n_seeds,
        "n_items": n_items,
        "n_total": n_seeds * n_items,
        "a_acc": float(np.mean(a_arr)),
        "b_acc": float(np.mean(b_arr)),
        "delta": obs,
        "cl_p_two_sided": float(pval),
    }


def precision_method_interaction_p(
    hi_m1: list[bool],
    hi_m2: list[bool],
    lo_m1: list[bool],
    lo_m2: list[bool],
    *,
    n_perm: int = 100_000,
    seed: int = 202602,
) -> dict[str, Any]:
    """Paired permutation test for Precision x Method double-crossover interaction.

    Tests H0: E[(lo_m2 - hi_m2) - (lo_m1 - hi_m1)] = 0 on identical items.
    Equivalently: D_i = (lo_m2_i - lo_m1_i) - (hi_m2_i - hi_m1_i).
    Positive D means method 2 (e.g. BA-WSC) degrades LESS (or gains MORE) than method 1 (e.g. Oblique)
    when moving from high precision (Q8_0) to low precision (Q4_0 / Q4_K_M / Q3_K_M).
    """
    a1 = np.array(hi_m1, dtype=np.float64)
    a2 = np.array(hi_m2, dtype=np.float64)
    b1 = np.array(lo_m1, dtype=np.float64)
    b2 = np.array(lo_m2, dtype=np.float64)
    d_i = (b2 - b1) - (a2 - a1)
    n = len(d_i)
    obs = float(np.mean(d_i))
    nz = d_i[np.abs(d_i) > 1e-12]
    if len(nz) == 0:
        return {
            "n": n,
            "hi_m1_acc": float(np.mean(a1)),
            "hi_m2_acc": float(np.mean(a2)),
            "lo_m1_acc": float(np.mean(b1)),
            "lo_m2_acc": float(np.mean(b2)),
            "m1_drop": float(np.mean(b1 - a1)),
            "m2_drop": float(np.mean(b2 - a2)),
            "interaction_delta": obs,
            "p_two_sided": 1.0,
        }
    rng = np.random.default_rng(seed)
    ge = 0
    chunk = 10_000
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(m, len(nz)))
        perm_means = (signs @ nz) / n
        ge += int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
        done += m
    pval = (ge + 1) / (n_perm + 1)
    return {
        "n": n,
        "hi_m1_acc": float(np.mean(a1)),
        "hi_m2_acc": float(np.mean(a2)),
        "lo_m1_acc": float(np.mean(b1)),
        "lo_m2_acc": float(np.mean(b2)),
        "m1_drop": float(np.mean(b1 - a1)),
        "m2_drop": float(np.mean(b2 - a2)),
        "interaction_delta": obs,
        "p_two_sided": float(pval),
    }


def load_cal_trajectories_augmented(
    tokenizer,
    base_out: Path,
    *,
    min_path: int = 10,
    max_path: int = 18,
    max_healthy: int = 18,
    max_preserve: int = 24,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]], list[str], dict[str, Any]]:
    """Load strictly calibration-only trajectories, falling back to extra cal runs if Q8_0 has few loops."""
    path_t, healthy_t, resolve_t, preserve_t, counts = load_cal_trajectories(
        tokenizer,
        base_out / "Q8_0_cal_math50_stoch",
        base_out / "Q8_0_cal_gsm48",
        base_out / "Q8_0_cal_copy36",
        Path("datasets/wsp/cal_wikitext_64.jsonl"),
        max_path=max_path,
        max_healthy=max_healthy,
        max_preserve=max_preserve,
    )
    counts_out: dict[str, Any] = dict(counts)
    counts_out["augmented_sources"] = []

    # Strictly calibration-only fallback if strong 8B model has < min_path pathological trajectories at Q8_0
    if len(path_t) < min_path:
        math_items = {
            json.loads(l)["id"]: json.loads(l)
            for l in Path("datasets/wsp/cal_math_50.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        seen_texts = {t for t, _ in path_t}
        for extra_name in ("Q8_0_cal_math50_greedy", "Q3_K_M_cal_math50_stoch", "Q4_0_cal_math50_stoch"):
            if len(path_t) >= max_path:
                break
            resp_file = base_out / extra_name / "responses.jsonl"
            if not resp_file.exists():
                continue
            added = 0
            for line in resp_file.read_text(encoding="utf-8").splitlines():
                if len(path_t) >= max_path:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line)
                it = math_items.get(rec["id"])
                if not it or rec.get("error"):
                    continue
                g = rec["grade"]
                if not ((g.get("loop_detected") or g.get("hit_limit")) and not g.get("correct")):
                    continue
                raw = rec["raw_response"]
                msgs = format_messages(it, "math")
                try:
                    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                except TypeError:
                    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                full = prompt_str + raw
                p_len = len(prompt_str)
                onset_w = g.get("loop_onset_word", -1)
                if onset_w is not None and onset_w > 0:
                    words = raw.split()
                    onset_char = p_len + len(" ".join(words[: min(onset_w, len(words))]))
                else:
                    onset_char = p_len + int(len(raw) * 0.55)
                if len(full) > 1200:
                    raw_onset = max(0, onset_char - p_len)
                    tail_slice = raw[max(0, raw_onset - 120) : raw_onset + 900]
                    full_trim = prompt_str[:300] + "\n...\n" + tail_slice
                    onset_trim = min(300, len(prompt_str)) + 5 + min(120, raw_onset)
                    cand = (full_trim, onset_trim)
                else:
                    cand = (full, onset_char)
                if cand[0] not in seen_texts:
                    path_t.append(cand)
                    seen_texts.add(cand[0])
                    added += 1
            if added > 0:
                counts_out["augmented_sources"].append({"source": extra_name, "added": added})
        counts_out["path_seqs"] = len(path_t)

    if len(path_t) < 2:
        raise RuntimeError(f"Insufficient pathological calibration trajectories ({len(path_t)}) — inspect baseline cal_math_50 runs!")
    return path_t, healthy_t, resolve_t, preserve_t, counts_out


def select_study_layers(profile: list[dict[str, Any]], override: str = "auto") -> list[int]:
    """Select 3 late pre-readout surge layers strictly from calibration profile (excluding final readout layer)."""
    if override.strip().lower() != "auto":
        return [int(x.strip()) for x in override.split(",") if x.strip()]
    n_layers = len(profile)
    lo = int(0.60 * n_layers)                     # L19 for 32 layers (matches L17-18 on 28-layer models)
    hi = min(n_layers - 4, int(0.85 * n_layers))  # L27 for 32 layers (keeps 4-layer pre-readout buffer before L31!)
    cands = [r for r in profile if lo <= int(r["layer"]) <= hi]
    # Score combines late-MLP pathological surge magnitude with strong loop separability (AUROC)
    cands_sorted = sorted(
        cands,
        key=lambda r: float(r["mlp_diff_norm"]) * max(float(r["auroc_x"]) - 0.5, 0.01),
        reverse=True,
    )
    # Pick top 3 preferring >= 2 layer spacing so edits don't stack solely on one bottleneck
    chosen: list[int] = []
    for r in cands_sorted:
        l = int(r["layer"])
        if all(abs(l - c) >= 2 for c in chosen):
            chosen.append(l)
            if len(chosen) == 3:
                break
    for r in cands_sorted:
        if len(chosen) == 3:
            break
        l = int(r["layer"])
        if l not in chosen:
            chosen.append(l)
    return sorted(chosen)


def _cleanup_tmp_dir(art_tmp: Path) -> None:
    """Remove any leftover transient GGUFs from interrupted runs."""
    for p in art_tmp.glob("*.gguf*"):
        _safe_unlink(p)


def _get_or_quantize_base(base_gguf: Path, art_base: Path, qt: str) -> tuple[Path, dict[str, Any]]:
    qp = art_base / f"{MODEL_NAME}-{qt}.gguf"
    if qp.exists() and qp.stat().st_size > 1_000_000_000:
        return qp, {"dst_path": str(qp), "dst_bytes": qp.stat().st_size, "qtype": qt, "reused": True}
    qm = quantize_gguf(base_gguf, qp, qt, compute_sha=False)
    return qp, qm


def _load_or_build_stats(
    stats_pkl: Path,
    profile_json: Path,
    hf_dir: Path,
    base_out: Path,
) -> tuple[dict[int, Any], list[dict[str, Any]], dict[str, Any]]:
    if stats_pkl.exists() and profile_json.exists():
        with stats_pkl.open("rb") as f:
            pl = pickle.load(f)
        prof = json.loads(profile_json.read_text(encoding="utf-8"))
        return pl["layer_stats"], prof["layers"], pl["counts"]
    raise FileNotFoundError(f"Missing {stats_pkl} or {profile_json} — run --stage profile first!")


def _compile_arm_tensors(
    arm_key: str,
    gmap: dict[str, Any],
    layer_stats: dict[int, Any],
    study_layers: list[int],
    *,
    oblique_alpha: float,
    bawsc32_alpha: float,
    bawsc256_alpha: float,
    uncond_alpha: float = 0.8,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Compile tensors for any named study arm on demand."""
    if arm_key == "baseline":
        return None, {"method": "baseline"}
    if arm_key == "uncond_a0.8":
        return compile_uncond_subspace(gmap, layer_stats, study_layers, alpha=uncond_alpha)
    if arm_key == "oblique_res":
        return compile_oblique_nullspace(gmap, layer_stats, study_layers, alpha=oblique_alpha, action_mode="resolve")
    if arm_key == "random_matched":
        t_ref, _ = compile_oblique_nullspace(gmap, layer_stats, study_layers, alpha=oblique_alpha, action_mode="resolve")
        return compile_random_matched(gmap, study_layers, t_ref, seed=999)
    if arm_key == "bawsc32_res":
        return compile_dormant_if_then(
            gmap, layer_stats, study_layers, alpha=bawsc32_alpha,
            k_neurons=32, block_size=32, block_align=True, gauge_balance=True, action_mode="resolve",
        )
    if arm_key == "bawsc256_res":
        return compile_dormant_if_then(
            gmap, layer_stats, study_layers, alpha=bawsc256_alpha,
            k_neurons=256, block_size=256, block_align=True, gauge_balance=True, action_mode="resolve",
        )
    if arm_key == "ba_wsc_noop_256":
        return compile_ba_wsc_noop(gmap, layer_stats, study_layers, k_neurons=256, block_size=256)
    raise ValueError(f"Unknown arm_key: {arm_key}")


def _pick_dev_dose(
    dev_results: dict[str, Any],
    base_ppl: float,
    candidates: list[tuple[str, float]],
    *,
    max_dppl: float = 0.5,
) -> dict[str, Any]:
    """Select best dev dose strictly under Clean-EOS + PPL gate (dPPL <= 0.5)."""
    eligible = []
    for key, alpha in candidates:
        rec = dev_results[key]
        dppl = float(rec["ppl"]["ppl"]) - base_ppl
        clean_eos = float(rec["clean_eos_acc"])
        std_acc = float(rec["std_acc"])
        row = {
            "arm": key,
            "alpha": alpha,
            "clean_eos_acc": clean_eos,
            "std_acc": std_acc,
            "dppl": round(dppl, 4),
            "passes_ppl_gate": dppl <= max_dppl,
        }
        if dppl <= max_dppl:
            eligible.append(row)
    if eligible:
        eligible.sort(key=lambda r: (r["clean_eos_acc"], r["std_acc"], -r["dppl"]), reverse=True)
        chosen = eligible[0]
    else:
        # Fallback to gentlest dose if every dose exceeded dPPL gate
        key, alpha = candidates[0]
        rec = dev_results[key]
        chosen = {
            "arm": key,
            "alpha": alpha,
            "clean_eos_acc": float(rec["clean_eos_acc"]),
            "std_acc": float(rec["std_acc"]),
            "dppl": round(float(rec["ppl"]["ppl"]) - base_ppl, 4),
            "passes_ppl_gate": False,
            "fallback": True,
        }
    return chosen


def main() -> None:
    p = argparse.ArgumentParser(description="Colab 8B Scale-Up Pipeline (Llama-8B / Qwen3-8B)")
    p.add_argument(
        "--stage",
        choices=["smoke", "baseline", "profile", "theorem1", "dev", "study", "ood", "audit", "all"],
        default="all",
    )
    p.add_argument("--model-name", default="deepseek_r1_llama_8b", help="Model tag (e.g. deepseek_r1_llama_8b, qwen3_8b)")
    p.add_argument("--parity-layers", default="0,15,31", help="Comma-separated layers for HF<->GGUF SwiGLU parity check")
    p.add_argument("--base-gguf", required=True, help="Path to BF16 GGUF")
    p.add_argument("--hf-dir", required=True, help="Path to HF model directory")
    p.add_argument("--work-dir", default="/content/wsp_work", help="Fast local SSD directory for transient GGUFs")
    p.add_argument("--drive-dir", required=True, help="Persistent Google Drive directory for all runs/research/stats")
    p.add_argument("--device", default="auto", help="llama.cpp -dev argument ('auto' omits -dev for CUDA)")
    p.add_argument("--parallel-q8", type=int, default=0, help="Override Q8_0 parallel slots (0=auto by GPU VRAM)")
    p.add_argument("--parallel-q4", type=int, default=0, help="Override Q4/Q3 parallel slots (0=auto by GPU VRAM)")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--study-layers", default="auto", help="Comma-separated layer indices or 'auto'")
    p.add_argument("--oblique-alpha", default="auto", help="Float or 'auto' (read from dev_dose_selection.json)")
    p.add_argument("--bawsc32-alpha", default="auto", help="Float or 'auto' (read from dev_dose_selection.json)")
    p.add_argument("--bawsc256-alpha", default="auto", help="Float or 'auto' (read from dev_dose_selection.json)")
    p.add_argument("--study-quants", default="Q8_0,Q4_K_M,Q4_0,Q3_K_M")
    p.add_argument("--q8-seeds", default="42,17", help="Seeds evaluated at Q8_0 (default 42,17 -> N=300)")
    p.add_argument("--ood-quants", default="Q8_0,Q3_K_M")
    p.add_argument("--skip-uncond", action="store_true", help="Skip uncond_a0.8 arm in study to save budget")
    p.add_argument("--deadline-epoch", type=float, default=0.0, help="Optional Unix timestamp hard budget cap")
    a = p.parse_args()

    global MODEL_NAME
    MODEL_NAME = a.model_name.strip()
    parity_layers = tuple(int(x.strip()) for x in a.parity_layers.split(",") if x.strip())

    def deadline_reached(context: str) -> bool:
        if a.deadline_epoch > 0 and time.time() > a.deadline_epoch:
            print(f"  [BUDGET GUARD] Hard wall-clock deadline reached before {context}; stopping stage cleanly!", flush=True)
            return True
        return False

    base_gguf = Path(a.base_gguf).resolve()
    hf_dir = Path(a.hf_dir).resolve()
    work_dir = Path(a.work_dir).resolve()
    drive_dir = Path(a.drive_dir).resolve()

    art_base = work_dir / "artifacts" / MODEL_NAME / "baselines"
    art_tmp = work_dir / "artifacts" / MODEL_NAME / "tmp"
    base_out = drive_dir / "runs" / "wsp_baselines" / MODEL_NAME
    study_out = drive_dir / "runs" / "wsp_study" / MODEL_NAME
    ood_out = drive_dir / "runs" / "wsp_ood" / MODEL_NAME
    rep_dir = drive_dir / "research" / "wsp" / MODEL_NAME
    cache_dir = drive_dir / "cache" / MODEL_NAME

    for d in (art_base, art_tmp, base_out, study_out, ood_out, rep_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    gpu = detect_gpu_profile()
    par_q8 = a.parallel_q8 if a.parallel_q8 > 0 else gpu["par_q8"]
    par_q4 = a.parallel_q4 if a.parallel_q4 > 0 else gpu["par_q4"]
    print(
        f"[env] GPU={gpu['name']} ({gpu['vram_gb']} GB) | device={a.device} | "
        f"par_q8={par_q8} | par_q4={par_q4} | ngl_bf16={gpu['ngl_bf16']}",
        flush=True,
    )
    wt_path = ensure_wikitext2_raw()

    # Cache read-only base BF16 GGUF SHA256 once so we never re-hash 15 GB across 25+ patches!
    base_sha_file = rep_dir / "base_gguf_sha256.txt"
    if base_sha_file.exists() and len(base_sha_file.read_text(encoding="utf-8").strip()) == 64:
        base_gguf_sha = base_sha_file.read_text(encoding="utf-8").strip()
    else:
        base_gguf_sha = file_sha256(base_gguf)
        base_sha_file.write_text(base_gguf_sha + "\n", encoding="utf-8")

    def fast_patch(out_fp: Path, tens: dict[str, np.ndarray], **kw: Any) -> dict[str, Any]:
        return patch_gguf_tensors(
            base_gguf, out_fp, tens,
            cached_base_sha=base_gguf_sha,
            verify_untouched=False,
            compute_file_sha=False,
            **kw,
        )

    def fast_quant(src_fp: Path, dst_q: Path, qt: str) -> dict[str, Any]:
        return quantize_gguf(src_fp, dst_q, qt, compute_sha=False)

    def par_for(qt: str) -> int:
        return par_q8 if qt == "Q8_0" else par_q4

    # =========================================================================
    # STAGE 0: SMOKE TEST (2-MINUTE SAFETY GATE BEFORE SPENDING CREDITS!)
    # =========================================================================
    if a.stage == "smoke":
        print(f"\n================ [{MODEL_NAME}] SMOKE VERIFICATION GATE ================", flush=True)
        for bin_name in ("llama-server", "llama-quantize", "llama-perplexity"):
            found = shutil.which(bin_name)
            if not found:
                raise RuntimeError(f"Missing binary on PATH: {bin_name}")
            print(f"  [bin] {bin_name} -> {found}", flush=True)
        ver = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        print("  [llama-server --version]", (ver.stdout + ver.stderr).strip().splitlines()[-1], flush=True)

        print(f"  [parity] Checking bit-exact HF safetensors <-> BF16 GGUF SwiGLU MLP parity on layers {parity_layers}...", flush=True)
        parity = verify_hf_gguf_ffn_parity(hf_dir, base_gguf, check_layers=parity_layers)
        print(f"  [parity] PASS! max_abs_diff across {3*len(parity_layers)} SwiGLU tensors = {parity['max_abs_diff_all']:.2e}", flush=True)

        q4_path, qm = _get_or_quantize_base(base_gguf, art_base, "Q4_0")
        print(f"  [quant] Q4_0 ready: {qm['dst_bytes']/1e9:.2f} GB", flush=True)

        ppl_smoke = measure_perplexity(q4_path, text_path=wt_path, chunks=2, ctx_size=512, device=a.device, ngl=99)
        print(f"  [ppl] 2-chunk WikiText-2 PPL = {ppl_smoke['ppl']:.3f} ({ppl_smoke['elapsed_sec']}s)", flush=True)

        ev_smoke = run_benchmark(
            model_path=q4_path,
            dataset_path="datasets/wsp/cal_math_50.jsonl",
            benchmark="math",
            run_dir=work_dir / f"smoke_eval_{MODEL_NAME}",
            max_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=42,
            parallel=min(3, par_q4),
            ctx_per_slot=1024,
            device=a.device,
            limit=3,
            tag=f"{MODEL_NAME}_smoke_3items",
        )
        if ev_smoke["error_count"] != 0:
            raise RuntimeError(f"Smoke test had {ev_smoke['error_count']} errors!")
        smoke_report = {
            "status": "PASS",
            "gpu": gpu,
            "parity": parity,
            "ppl_2chunk": ppl_smoke,
            "eval_3items": ev_smoke,
        }
        (rep_dir / "smoke_verification.json").write_text(json.dumps(smoke_report, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[SMOKE PASS] 0 errors | median_slot_tps={ev_smoke['median_slot_tps']} tok/s | "
            f"parity={parity['max_abs_diff_all']:.2e} | ready for full Day 1 run!",
            flush=True,
        )
        return

    # =========================================================================
    # STAGE 1: BASELINE QUANTIZATION CLIFF CHARACTERIZATION
    # =========================================================================
    if a.stage in ("baseline", "all"):
        print(f"\n================ [{MODEL_NAME}] BASELINE CHARACTERIZATION ================", flush=True)
        res_path = base_out / "baseline_summary.json"
        res = (
            json.loads(res_path.read_text(encoding="utf-8"))
            if res_path.exists()
            else {"model_name": MODEL_NAME, "gpu": gpu, "base_gguf_sha256": file_sha256(base_gguf), "precisions": {}}
        )

        if "FP" not in res["precisions"]:
            ppl_fp = measure_perplexity(base_gguf, text_path=wt_path, chunks=32, ctx_size=512, device=a.device, ngl=gpu["ngl_bf16"])
            print(f"  PPL(BF16, ngl={gpu['ngl_bf16']}): {ppl_fp['ppl']:.4f} +/- {ppl_fp['ppl_se']:.4f}", flush=True)
            res["precisions"]["FP"] = {"ppl": ppl_fp}
            res_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

        for qt in ["Q8_0", "Q4_K_M", "Q4_0", "Q3_K_M"]:
            if qt in res["precisions"]:
                print(f"  [resume] Baseline {qt} already complete.", flush=True)
                continue
            qp, qm = _get_or_quantize_base(base_gguf, art_base, qt)
            ppl_q = measure_perplexity(qp, text_path=wt_path, chunks=32, ctx_size=512, device=a.device, ngl=99)
            print(f"  PPL({qt}): {ppl_q['ppl']:.4f} +/- {ppl_q['ppl_se']:.4f} | {qm['dst_bytes']/1e9:.2f} GB", flush=True)
            par = par_for(qt)
            ev_stoch = run_benchmark(
                model_path=qp,
                dataset_path="datasets/wsp/cal_math_50.jsonl",
                benchmark="math",
                run_dir=base_out / f"{qt}_cal_math50_stoch",
                max_tokens=a.max_tokens,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                seed=42,
                parallel=par,
                ctx_per_slot=2560,
                device=a.device,
                tag=f"{MODEL_NAME}_{qt}_cal_math50_stoch",
            )
            rec: dict[str, Any] = {"quant_meta": qm, "ppl": ppl_q, "cal_math50_stoch": ev_stoch}
            if qt == "Q8_0":
                rec["cal_math50_greedy"] = run_benchmark(
                    model_path=qp,
                    dataset_path="datasets/wsp/cal_math_50.jsonl",
                    benchmark="math",
                    run_dir=base_out / "Q8_0_cal_math50_greedy",
                    max_tokens=a.max_tokens,
                    temperature=0.0,
                    parallel=par,
                    ctx_per_slot=2560,
                    device=a.device,
                    tag=f"{MODEL_NAME}_Q8_0_cal_math50_greedy",
                )
                rec["cal_gsm48_stoch"] = run_benchmark(
                    model_path=qp,
                    dataset_path="datasets/wsp/cal_gsm8k_48.jsonl",
                    benchmark="gsm8k",
                    run_dir=base_out / "Q8_0_cal_gsm48",
                    max_tokens=a.max_tokens,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    seed=42,
                    parallel=par,
                    ctx_per_slot=2560,
                    device=a.device,
                    tag=f"{MODEL_NAME}_Q8_0_cal_gsm48_stoch",
                )
                rec["cal_copy36"] = run_benchmark(
                    model_path=qp,
                    dataset_path="datasets/wsp/cal_copy_36.jsonl",
                    benchmark="copy",
                    run_dir=base_out / "Q8_0_cal_copy36",
                    max_tokens=1024,
                    temperature=0.0,
                    enable_thinking=False,
                    parallel=par,
                    ctx_per_slot=1536,
                    device=a.device,
                    tag=f"{MODEL_NAME}_Q8_0_cal_copy36",
                )
            res["precisions"][qt] = rec
            res_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # STAGE 2: 32-LAYER MECHANISTIC PROFILING ON A100/L4 CUDA (~25 SECONDS!)
    # =========================================================================
    stats_pkl = cache_dir / "layer_stats.pkl"
    profile_json = rep_dir / "layer_profile.json"
    layers_json = rep_dir / "selected_layers.json"

    if a.stage in ("profile", "all"):
        print(f"\n================ [{MODEL_NAME}] MECHANISTIC PROFILING ================", flush=True)
        if stats_pkl.exists() and profile_json.exists():
            print(f"  [resume] Using cached {stats_pkl} and {profile_json}", flush=True)
            with stats_pkl.open("rb") as f:
                pl = pickle.load(f)
            layer_stats, counts = pl["layer_stats"], pl["counts"]
            profile = json.loads(profile_json.read_text(encoding="utf-8"))["layers"]
        else:
            t0 = time.time()
            trace_device = "cuda" if torch.cuda.is_available() else "cpu"
            trace_dtype = torch.bfloat16 if trace_device == "cuda" else torch.float32
            parity = verify_hf_gguf_ffn_parity(hf_dir, base_gguf, check_layers=parity_layers)
            print(f"  [parity] Verified HF<->GGUF SwiGLU parity: max_diff={parity['max_abs_diff_all']:.2e}", flush=True)

            if stats_pkl.exists():
                print(f"  [resume] Loading already-traced activations from {stats_pkl}...", flush=True)
                with stats_pkl.open("rb") as f:
                    pl = pickle.load(f)
                layer_stats, counts = pl["layer_stats"], pl["counts"]
            else:
                tok = AutoTokenizer.from_pretrained(str(hf_dir))
                path_t, healthy_t, resolve_t, preserve_t, counts = load_cal_trajectories_augmented(tok, base_out)
                print("  Calibration trajectories:", json.dumps(counts), flush=True)

                print(f"  Loading HF {MODEL_NAME} ({trace_dtype} on {trace_device}) with Identity lm_head...", flush=True)
                model = AutoModelForCausalLM.from_pretrained(str(hf_dir), torch_dtype=trace_dtype)
                model.lm_head = torch.nn.Identity()
                model.eval()
                model.to(trace_device)

                layer_stats = collect_layer_activations(
                    model,
                    tok,
                    path_texts=path_t,
                    healthy_texts=healthy_t,
                    resolve_texts=resolve_t,
                    preserve_texts=preserve_t,
                    max_seq_len=384,
                )
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                with stats_pkl.open("wb") as f:
                    pickle.dump({"layer_stats": layer_stats, "counts": counts}, f)

            reader = GGUFReader(str(base_gguf), mode="r")
            gmap = {t.name: t for t in reader.tensors}
            profile = analyze_layers(layer_stats, gmap)
            del gmap, reader
            profile_json.write_text(
                json.dumps(
                    {
                        "model": MODEL_NAME,
                        "trace_device": trace_device,
                        "trace_dtype": str(trace_dtype),
                        "parity_max_abs_diff": parity["max_abs_diff_all"],
                        "elapsed_sec": round(time.time() - t0, 2),
                        "counts": counts,
                        "layers": profile,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"  [profile] Completed all {len(profile)} layers in {time.time() - t0:.1f}s!", flush=True)

        print("  Layer | ResDiff | MLPDiff | LoopProj | AUROC_X | VB_std | Dorm32/Med", flush=True)
        for r in profile:
            print(
                f"  L{r['layer']:02d}   | {r['res_diff_norm']:7.2f} | {r['mlp_diff_norm']:7.2f} | "
                f"{r['mlp_loop_proj']:8.3f} | {r['auroc_x']:7.4f} | {r['vb_std']:6.4f} | {r['dormant_32_to_median']:10.4f}",
                flush=True,
            )
        chosen_layers = select_study_layers(profile, a.study_layers)
        layers_json.write_text(
            json.dumps({"selected_layers": chosen_layers, "override": a.study_layers}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  [layers] Frozen study layers: {chosen_layers}", flush=True)

    # Resolve frozen study layers for all subsequent stages
    def get_frozen_layers() -> list[int]:
        if a.study_layers.strip().lower() != "auto":
            return [int(x.strip()) for x in a.study_layers.split(",") if x.strip()]
        if layers_json.exists():
            return list(json.loads(layers_json.read_text(encoding="utf-8"))["selected_layers"])
        if profile_json.exists():
            prof = json.loads(profile_json.read_text(encoding="utf-8"))["layers"]
            chosen = select_study_layers(prof, "auto")
            layers_json.write_text(json.dumps({"selected_layers": chosen, "override": "auto"}, indent=2) + "\n", encoding="utf-8")
            return chosen
        return [22, 25, 28]

    # =========================================================================
    # STAGE 3: THEOREM 1 (k=32) & COROLLARY 1 (k=256) QUANTIZATION AUDIT
    # =========================================================================
    if a.stage in ("theorem1", "all"):
        print("\n================ [DeepSeek-R1-Llama-8B] THEOREM 1 & COROLLARY 1 AUDIT ================", flush=True)
        audit_path = rep_dir / "theorem1_corollary1_quant_audit.json"
        _cleanup_tmp_dir(art_tmp)
        layer_stats, _, _ = _load_or_build_stats(stats_pkl, profile_json, hf_dir, base_out)
        study_layers = get_frozen_layers()
        audit_layer = study_layers[len(study_layers) // 2]
        tname = f"blk.{audit_layer}.ffn_down.weight"
        audit_all: dict[str, Any] = (
            json.loads(audit_path.read_text(encoding="utf-8"))
            if audit_path.exists()
            else {"audit_layer": audit_layer, "tensor": tname, "methods": {}}
        )
        all_method_names = [
            "uncond_a0.6", "sparse64_a1.0", "oblique_a0.35",
            "dormant32_scattered", "ba_wsc_32_aligned",
            "dormant256_scattered", "ba_wsc_256_aligned",
        ]
        if all(m in audit_all["methods"] for m in all_method_names):
            print(f"  [resume] Using completed {audit_path}", flush=True)
        else:
            print(f"  Auditing {tname} across Q4_K_M, Q4_0, Q3_K_M (k=32 Theorem 1 & k=256 Corollary 1)...", flush=True)
            reader = GGUFReader(str(base_gguf), mode="r")
            gmap = {t.name: t for t in reader.tensors}
            base_qs = {qt: _get_or_quantize_base(base_gguf, art_base, qt)[0] for qt in ("Q4_K_M", "Q4_0", "Q3_K_M")}

            candidates = [
                ("uncond_a0.6", lambda: compile_uncond_subspace(gmap, layer_stats, [audit_layer], alpha=0.6), None),
                ("sparse64_a1.0", lambda: compile_sparse_cols(gmap, layer_stats, [audit_layer], alpha=1.0, top_k=64), None),
                ("oblique_a0.35", lambda: compile_oblique_nullspace(gmap, layer_stats, [audit_layer], alpha=0.35, action_mode="resolve"), None),
                ("dormant32_scattered", lambda: compile_dormant_if_then(gmap, layer_stats, [audit_layer], alpha=0.40, k_neurons=32, block_size=32, block_align=False, gauge_balance=True, action_mode="resolve"), None),
                ("ba_wsc_32_aligned", lambda: compile_dormant_if_then(gmap, layer_stats, [audit_layer], alpha=0.40, k_neurons=32, block_size=32, block_align=True, gauge_balance=True, action_mode="resolve"), 32),
                ("dormant256_scattered", lambda: compile_dormant_if_then(gmap, layer_stats, [audit_layer], alpha=0.40, k_neurons=256, block_size=256, block_align=False, gauge_balance=True, action_mode="resolve"), None),
                ("ba_wsc_256_aligned", lambda: compile_dormant_if_then(gmap, layer_stats, [audit_layer], alpha=0.40, k_neurons=256, block_size=256, block_align=True, gauge_balance=True, action_mode="resolve"), 256),
            ]

            for cname, build_fn, noop_k in candidates:
                if cname in audit_all["methods"]:
                    print(f"  [resume] Theorem 1 method '{cname}' already audited.", flush=True)
                    continue
                tens, diag = build_fn()
                fp_p = art_tmp / f"t1_{cname}_fp.gguf"
                noop_files: dict[str, Path] = {}
                try:
                    fast_patch(fp_p, tens)
                    if noop_k is not None:
                        t_noop, _ = compile_ba_wsc_noop(gmap, layer_stats, [audit_layer], k_neurons=noop_k, block_size=noop_k)
                        noop_fp = art_tmp / f"t1_noop{noop_k}_fp.gguf"
                        fast_patch(noop_fp, t_noop)
                        noop_files["FP"] = noop_fp
                        ref_fp = noop_fp
                    else:
                        ref_fp = base_gguf

                    per_q = {}
                    for qt in ("Q4_K_M", "Q4_0", "Q3_K_M"):
                        qp = art_tmp / f"t1_{cname}_{qt}.gguf"
                        ref_q_tmp = None
                        try:
                            fast_quant(fp_p, qp, qt)
                            if noop_k is not None:
                                ref_q_tmp = art_tmp / f"t1_noop{noop_k}_{qt}.gguf"
                                fast_quant(noop_files["FP"], ref_q_tmp, qt)
                                ref_q = ref_q_tmp
                            else:
                                ref_q = base_qs[qt]
                            per_q[qt] = audit_quant_pair(ref_fp, fp_p, ref_q, qp, [tname])
                        finally:
                            _safe_unlink(qp)
                            _safe_unlink(ref_q_tmp)
                    audit_all["methods"][cname] = {"compile_diag": diag, "quants": per_q}
                    audit_path.write_text(json.dumps(audit_all, indent=2) + "\n", encoding="utf-8")
                    q4k = per_q["Q4_K_M"][tname]
                    q40 = per_q["Q4_0"][tname]
                    q3k = per_q["Q3_K_M"][tname]
                    print(
                        f"  {cname:22s} | Q4_0 cos={q40['cosine_sim_full']:.4f} col={q40['collateral_to_signal_ratio']:.4f} "
                        f"| Q4_K_M cos={q4k['cosine_sim_full']:.4f} col={q4k['collateral_to_signal_ratio']:.4f} "
                        f"| Q3_K_M cos={q3k['cosine_sim_full']:.4f} col={q3k['collateral_to_signal_ratio']:.4f} "
                        f"| mix32={q3k['mixed_32blocks']} mix256={q3k['mixed_256blocks']}",
                        flush=True,
                    )
                finally:
                    _safe_unlink(fp_p)
                    for pth in noop_files.values():
                        _safe_unlink(pth)
            del gmap, reader

    # =========================================================================
    # STAGE 4: STRICT ANTI-LEAKAGE DEV DOSE SELECTION (dev_math_60[:30], Q8_0)
    # =========================================================================
    dev_sel_json = rep_dir / "dev_dose_selection.json"
    if a.stage in ("dev", "all"):
        print(f"\n================ [{MODEL_NAME}] DEV DOSE SCREEN (dev_math_60[:30]) ================", flush=True)
        layer_stats, _, _ = _load_or_build_stats(stats_pkl, profile_json, hf_dir, base_out)
        study_layers = get_frozen_layers()
        dev_out = drive_dir / "runs" / "wsp_dev" / MODEL_NAME
        dev_out.mkdir(parents=True, exist_ok=True)
        dev_json = rep_dir / "dev_dose_screen.json"
        dev_res = json.loads(dev_json.read_text(encoding="utf-8")) if dev_json.exists() else {"layers": study_layers, "arms": {}}
        dev_items = [json.loads(l)["id"] for l in Path("datasets/wsp/dev_math_60.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:30]

        reader = GGUFReader(str(base_gguf), mode="r")
        gmap = {t.name: t for t in reader.tensors}

        dev_grid: list[tuple[str, dict[str, np.ndarray] | None, dict[str, Any]]] = [
            ("baseline", None, {"method": "baseline"}),
            ("oblique_a0.15", *compile_oblique_nullspace(gmap, layer_stats, study_layers, alpha=0.15, action_mode="resolve")),
            ("oblique_a0.25", *compile_oblique_nullspace(gmap, layer_stats, study_layers, alpha=0.25, action_mode="resolve")),
            ("oblique_a0.45", *compile_oblique_nullspace(gmap, layer_stats, study_layers, alpha=0.45, action_mode="resolve")),
            ("bawsc32_a0.25", *compile_dormant_if_then(gmap, layer_stats, study_layers, alpha=0.25, k_neurons=32, block_size=32, block_align=True, gauge_balance=True, action_mode="resolve")),
            ("bawsc32_a0.50", *compile_dormant_if_then(gmap, layer_stats, study_layers, alpha=0.50, k_neurons=32, block_size=32, block_align=True, gauge_balance=True, action_mode="resolve")),
            ("bawsc256_a0.25", *compile_dormant_if_then(gmap, layer_stats, study_layers, alpha=0.25, k_neurons=256, block_size=256, block_align=True, gauge_balance=True, action_mode="resolve")),
            ("bawsc256_a0.50", *compile_dormant_if_then(gmap, layer_stats, study_layers, alpha=0.50, k_neurons=256, block_size=256, block_align=True, gauge_balance=True, action_mode="resolve")),
        ]
        del gmap, reader

        base_q8, _ = _get_or_quantize_base(base_gguf, art_base, "Q8_0")
        for key, tens, diag in dev_grid:
            if key in dev_res["arms"]:
                print(f"  [resume] Dev arm {key} already complete.", flush=True)
                continue
            fp_tmp = None
            q8_tmp = None
            try:
                if tens is None:
                    q8_use = base_q8
                else:
                    fp_tmp = art_tmp / f"dev_{key}_fp.gguf"
                    q8_tmp = art_tmp / f"dev_{key}_Q8_0.gguf"
                    fast_patch(fp_tmp, tens)
                    fast_quant(fp_tmp, q8_tmp, "Q8_0")
                    _safe_unlink(fp_tmp)
                    fp_tmp = None
                    q8_use = q8_tmp
                ppl_d = measure_perplexity(q8_use, text_path=wt_path, chunks=32, ctx_size=512, device=a.device, ngl=99)
                rdir = dev_out / f"{key}_Q8_0_dev30"
                ev_d = run_benchmark(
                    model_path=q8_use,
                    dataset_path="datasets/wsp/dev_math_60.jsonl",
                    benchmark="math",
                    run_dir=rdir,
                    max_tokens=a.max_tokens,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    seed=42,
                    parallel=par_q8,
                    ctx_per_slot=2560,
                    device=a.device,
                    limit=30,
                    tag=f"{MODEL_NAME}_dev_{key}",
                )
                std, eos, cls, _ = _extract_flags(rdir, dev_items)
                dev_res["arms"][key] = {
                    "diag": diag,
                    "ppl": ppl_d,
                    "eval": ev_d,
                    "std_acc": sum(std) / len(std),
                    "clean_eos_acc": sum(eos) / len(eos),
                    "closed_think_acc": sum(cls) / len(cls),
                }
                dev_json.write_text(json.dumps(dev_res, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [DEV {key:15s}] std={100*sum(std)/len(std):.1f}% | clean_eos={100*sum(eos)/len(eos):.1f}% | "
                    f"hit_lim={ev_d['hit_limit_count']}/30 | ppl={ppl_d['ppl']:.3f}",
                    flush=True,
                )
            finally:
                _safe_unlink(fp_tmp)
                _safe_unlink(q8_tmp)

        base_ppl = float(dev_res["arms"]["baseline"]["ppl"]["ppl"])
        sel = {
            "model": MODEL_NAME,
            "layers": study_layers,
            "baseline_dev_ppl": base_ppl,
            "baseline_dev_clean_eos": dev_res["arms"]["baseline"]["clean_eos_acc"],
            "oblique": _pick_dev_dose(dev_res["arms"], base_ppl, [("oblique_a0.15", 0.15), ("oblique_a0.25", 0.25), ("oblique_a0.45", 0.45)]),
            "bawsc32": _pick_dev_dose(dev_res["arms"], base_ppl, [("bawsc32_a0.25", 0.25), ("bawsc32_a0.50", 0.50)]),
            "bawsc256": _pick_dev_dose(dev_res["arms"], base_ppl, [("bawsc256_a0.25", 0.25), ("bawsc256_a0.50", 0.50)]),
        }
        dev_sel_json.write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
        print("  [DEV FROZEN DOSES]", json.dumps(sel, indent=2), flush=True)

    # Helper to load frozen alphas strictly from CLI override or dev_dose_selection.json
    def get_frozen_alphas() -> tuple[float, float, float]:
        sel = json.loads(dev_sel_json.read_text(encoding="utf-8")) if dev_sel_json.exists() else {}
        ob = float(sel.get("oblique", {}).get("alpha", 0.25)) if a.oblique_alpha == "auto" else float(a.oblique_alpha)
        b32 = float(sel.get("bawsc32", {}).get("alpha", 0.25)) if a.bawsc32_alpha == "auto" else float(a.bawsc32_alpha)
        b256 = float(sel.get("bawsc256", {}).get("alpha", 0.25)) if a.bawsc256_alpha == "auto" else float(a.bawsc256_alpha)
        return ob, b32, b256

    # =========================================================================
    # STAGE 5: HELD-OUT MAIN STUDY + COROLLARY 1 + GREEDY ILLUSION AT 8B
    # =========================================================================
    if a.stage in ("study", "all"):
        print(f"\n================ [{MODEL_NAME}] HELD-OUT MAIN STUDY ================", flush=True)
        layer_stats, _, _ = _load_or_build_stats(stats_pkl, profile_json, hf_dir, base_out)
        study_layers = get_frozen_layers()
        ob_a, b32_a, b256_a = get_frozen_alphas()
        study_quants = [q.strip() for q in a.study_quants.split(",") if q.strip()]
        q8_seeds = [int(s.strip()) for s in a.q8_seeds.split(",") if s.strip()]
        print(
            f"  Layers={study_layers} | alphas: oblique={ob_a}, bawsc32={b32_a}, bawsc256={b256_a} | "
            f"quants={study_quants} | q8_seeds={q8_seeds}",
            flush=True,
        )

        study_json = rep_dir / "heldout_study_results.json"
        study_res = (
            json.loads(study_json.read_text(encoding="utf-8"))
            if study_json.exists()
            else {
                "model": MODEL_NAME,
                "layers": study_layers,
                "alphas": {"oblique": ob_a, "bawsc32": b32_a, "bawsc256": b256_a, "uncond": 0.8},
                "arms": {},
                "greedy_illusion": {},
            }
        )

        # Which arms run at which precisions (maximizes scientific signal per credit!)
        _cleanup_tmp_dir(art_tmp)
        arm_precisions: dict[str, list[str]] = {
            "baseline": study_quants,
            "random_matched": ["Q8_0"],
            "oblique_res": study_quants,
            "bawsc32_res": study_quants,
            "bawsc256_res": study_quants,
            "ba_wsc_noop_256": [q for q in ("Q4_K_M", "Q3_K_M") if q in study_quants],
        }
        if not a.skip_uncond:
            arm_precisions = {
                "baseline": study_quants,
                "random_matched": ["Q8_0"],
                "uncond_a0.8": study_quants,
                "oblique_res": study_quants,
                "bawsc32_res": study_quants,
                "bawsc256_res": study_quants,
                "ba_wsc_noop_256": [q for q in ("Q4_K_M", "Q3_K_M") if q in study_quants],
            }
        greedy_arms = {"baseline", "random_matched", "bawsc256_res"}

        reader = GGUFReader(str(base_gguf), mode="r")
        gmap = {t.name: t for t in reader.tensors}

        for arm_key, qlist in arm_precisions.items():
            if deadline_reached(f"study arm {arm_key}"):
                break
            # Check if EVERY required precision + greedy check for this arm is already saved!
            def arm_needs_work() -> bool:
                arm_rec = study_res["arms"].get(arm_key, {})
                for qt in qlist:
                    if qt not in arm_rec:
                        return True
                    seeds_req = q8_seeds if qt == "Q8_0" else [42]
                    for sd in seeds_req:
                        if f"seed_{sd}" not in arm_rec[qt].get("math_seeds", {}):
                            return True
                    if "copy90" not in arm_rec[qt] or "ppl" not in arm_rec[qt]:
                        return True
                if arm_key in greedy_arms and "Q8_0" in study_quants and arm_key not in study_res.get("greedy_illusion", {}):
                    return True
                return False

            if not arm_needs_work():
                print(f"  [resume] Study arm '{arm_key}' already complete across all precisions.", flush=True)
                continue

            print(f"\n--- Compiling & evaluating arm: {arm_key} across {qlist} ---", flush=True)
            tens, diag = _compile_arm_tensors(
                arm_key, gmap, layer_stats, study_layers,
                oblique_alpha=ob_a, bawsc32_alpha=b32_a, bawsc256_alpha=b256_a,
            )
            arm_rec = study_res["arms"].setdefault(arm_key, {"compile_diag": diag})

            fp_tmp = None
            try:
                if tens is not None:
                    fp_tmp = art_tmp / f"study_{arm_key}_fp.gguf"
                    patch_report = fast_patch(
                        fp_tmp, tens,
                        manifest_path=rep_dir / f"patch_{arm_key}.json",
                        metadata_extra={"arm": arm_key, "layers": study_layers},
                    )
                    arm_rec["changed_param_fraction"] = patch_report["changed_param_fraction"]
                    arm_rec["fp_sha256"] = patch_report["output_sha256"]

                for qt in qlist:
                    q_tmp = None
                    try:
                        q_rec = arm_rec.setdefault(qt, {"math_seeds": {}})
                        seeds_req = q8_seeds if qt == "Q8_0" else [42]
                        need_q = (
                            "ppl" not in q_rec
                            or "copy90" not in q_rec
                            or any(f"seed_{sd}" not in q_rec["math_seeds"] for sd in seeds_req)
                            or (qt == "Q8_0" and arm_key in greedy_arms and arm_key not in study_res["greedy_illusion"])
                        )
                        if not need_q:
                            print(f"  [resume] {arm_key} @ {qt} already complete.", flush=True)
                            continue

                        if tens is None:
                            q_use, _ = _get_or_quantize_base(base_gguf, art_base, qt)
                        else:
                            q_tmp = art_tmp / f"study_{arm_key}_{qt}.gguf"
                            fast_quant(fp_tmp, q_tmp, qt)
                            q_use = q_tmp

                        par = par_for(qt)
                        if "ppl" not in q_rec:
                            q_rec["ppl"] = measure_perplexity(q_use, text_path=wt_path, chunks=32, ctx_size=512, device=a.device, ngl=99)
                            study_json.write_text(json.dumps(study_res, indent=2) + "\n", encoding="utf-8")

                        for sd in seeds_req:
                            skey = f"seed_{sd}"
                            if skey not in q_rec["math_seeds"]:
                                rdir = study_out / f"{arm_key}_{qt}_math150_s{sd}"
                                q_rec["math_seeds"][skey] = run_benchmark(
                                    model_path=q_use,
                                    dataset_path="datasets/wsp/test_math500_strat150.jsonl",
                                    benchmark="math",
                                    run_dir=rdir,
                                    max_tokens=a.max_tokens,
                                    temperature=0.6,
                                    top_p=0.95,
                                    top_k=20,
                                    seed=sd,
                                    parallel=par,
                                    ctx_per_slot=2560,
                                    device=a.device,
                                    tag=f"{MODEL_NAME}_{arm_key}_{qt}_math150_s{sd}",
                                )
                                study_json.write_text(json.dumps(study_res, indent=2) + "\n", encoding="utf-8")

                        if "copy90" not in q_rec:
                            q_rec["copy90"] = run_benchmark(
                                model_path=q_use,
                                dataset_path="datasets/wsp/test_copy_90.jsonl",
                                benchmark="copy",
                                run_dir=study_out / f"{arm_key}_{qt}_copy90",
                                max_tokens=1024,
                                temperature=0.0,
                                enable_thinking=False,
                                parallel=par,
                                ctx_per_slot=1536,
                                device=a.device,
                                tag=f"{MODEL_NAME}_{arm_key}_{qt}_copy90",
                            )
                            study_json.write_text(json.dumps(study_res, indent=2) + "\n", encoding="utf-8")

                        # Greedy-Perturbation Illusion test at Q8_0 (temp=0.0)!
                        if qt == "Q8_0" and arm_key in greedy_arms and arm_key not in study_res["greedy_illusion"]:
                            study_res["greedy_illusion"][arm_key] = run_benchmark(
                                model_path=q_use,
                                dataset_path="datasets/wsp/test_math500_strat150.jsonl",
                                benchmark="math",
                                run_dir=study_out / f"{arm_key}_Q8_0_math150_greedy",
                                max_tokens=a.max_tokens,
                                temperature=0.0,
                                seed=42,
                                parallel=par,
                                ctx_per_slot=2560,
                                device=a.device,
                                tag=f"{MODEL_NAME}_{arm_key}_Q8_0_math150_greedy",
                            )
                            study_json.write_text(json.dumps(study_res, indent=2) + "\n", encoding="utf-8")
                    finally:
                        _safe_unlink(q_tmp)
            finally:
                _safe_unlink(fp_tmp)
        del gmap, reader

    # =========================================================================
    # STAGE 6: HELD-OUT OOD GENERALIZATION (GSM8K-100 & ARC-CHALLENGE-100)
    # =========================================================================
    if a.stage in ("ood", "all"):
        print(f"\n================ [{MODEL_NAME}] HELD-OUT OOD (GSM8K-100 & ARC-100) ================", flush=True)
        layer_stats, _, _ = _load_or_build_stats(stats_pkl, profile_json, hf_dir, base_out)
        study_layers = get_frozen_layers()
        ob_a, b32_a, b256_a = get_frozen_alphas()
        ood_quants = [q.strip() for q in a.ood_quants.split(",") if q.strip()]
        ood_arms = ["baseline", "random_matched", "oblique_res", "bawsc32_res", "bawsc256_res"]

        ood_json = rep_dir / "heldout_ood_results.json"
        ood_res = (
            json.loads(ood_json.read_text(encoding="utf-8"))
            if ood_json.exists()
            else {"model": MODEL_NAME, "layers": study_layers, "arms": {}}
        )

        reader = GGUFReader(str(base_gguf), mode="r")
        gmap = {t.name: t for t in reader.tensors}

        _cleanup_tmp_dir(art_tmp)
        for arm_key in ood_arms:
            if deadline_reached(f"ood arm {arm_key}"):
                break
            arm_qlist = ["Q8_0"] if arm_key == "random_matched" else ood_quants
            arm_rec = ood_res["arms"].setdefault(arm_key, {})
            if all(qt in arm_rec and "gsm8k_100" in arm_rec[qt] and "arc_100" in arm_rec[qt] for qt in arm_qlist):
                print(f"  [resume] OOD arm '{arm_key}' already complete.", flush=True)
                continue

            tens, _ = _compile_arm_tensors(
                arm_key, gmap, layer_stats, study_layers,
                oblique_alpha=ob_a, bawsc32_alpha=b32_a, bawsc256_alpha=b256_a,
            )
            fp_tmp = None
            try:
                if tens is not None:
                    fp_tmp = art_tmp / f"ood_{arm_key}_fp.gguf"
                    fast_patch(fp_tmp, tens)
                for qt in arm_qlist:
                    q_rec = arm_rec.setdefault(qt, {})
                    if "gsm8k_100" in q_rec and "arc_100" in q_rec:
                        continue
                    q_tmp = None
                    try:
                        if tens is None:
                            q_use, _ = _get_or_quantize_base(base_gguf, art_base, qt)
                        else:
                            q_tmp = art_tmp / f"ood_{arm_key}_{qt}.gguf"
                            fast_quant(fp_tmp, q_tmp, qt)
                            q_use = q_tmp
                        par = par_for(qt)
                        if "gsm8k_100" not in q_rec:
                            q_rec["gsm8k_100"] = run_benchmark(
                                model_path=q_use,
                                dataset_path="datasets/wsp/test_gsm8k_250.jsonl",
                                benchmark="gsm8k",
                                run_dir=ood_out / f"{arm_key}_{qt}_gsm8k100",
                                max_tokens=a.max_tokens,
                                temperature=0.6,
                                top_p=0.95,
                                top_k=20,
                                seed=42,
                                parallel=par,
                                ctx_per_slot=2560,
                                device=a.device,
                                limit=100,
                                tag=f"{MODEL_NAME}_ood_{arm_key}_{qt}_gsm8k100",
                            )
                            ood_json.write_text(json.dumps(ood_res, indent=2) + "\n", encoding="utf-8")
                        if "arc_100" not in q_rec:
                            q_rec["arc_100"] = run_benchmark(
                                model_path=q_use,
                                dataset_path="datasets/wsp/test_arc_challenge_250.jsonl",
                                benchmark="arc",
                                run_dir=ood_out / f"{arm_key}_{qt}_arc100",
                                max_tokens=a.max_tokens,
                                temperature=0.6,
                                top_p=0.95,
                                top_k=20,
                                seed=42,
                                parallel=par,
                                ctx_per_slot=2560,
                                device=a.device,
                                limit=100,
                                tag=f"{MODEL_NAME}_ood_{arm_key}_{qt}_arc100",
                            )
                            ood_json.write_text(json.dumps(ood_res, indent=2) + "\n", encoding="utf-8")
                    finally:
                        _safe_unlink(q_tmp)
            finally:
                _safe_unlink(fp_tmp)
        del gmap, reader

    # =========================================================================
    # STAGE 7: FULL STATISTICAL AUDIT & HUMAN-READABLE RESULTS SUMMARY
    # =========================================================================
    if a.stage in ("audit", "all"):
        print(f"\n================ [{MODEL_NAME}] STATISTICAL AUDIT ================", flush=True)
        math_ids = [json.loads(l)["id"] for l in Path("datasets/wsp/test_math500_strat150.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        q8_seeds = [int(s.strip()) for s in a.q8_seeds.split(",") if s.strip()]
        study_quants = [q.strip() for q in a.study_quants.split(",") if q.strip()]
        study_res = json.loads((rep_dir / "heldout_study_results.json").read_text(encoding="utf-8"))

        # 1. Zero-error audit across EVERY responses.jsonl in drive_dir/runs
        total_responses = 0
        total_errors = 0
        for rfile in (drive_dir / "runs").rglob("responses.jsonl"):
            for line in rfile.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    total_responses += 1
                    if rec.get("error"):
                        total_errors += 1

        # 2. Per-precision MATH-500-strat150 table + McNemar vs baseline
        per_precision: dict[str, Any] = {}
        flags_cache: dict[tuple[str, str, int], tuple[list[bool], list[bool], list[bool]]] = {}
        for qt in study_quants:
            seeds_req = q8_seeds if qt == "Q8_0" else [42]
            per_precision[qt] = {}
            for arm_key, arm_rec in study_res["arms"].items():
                if qt not in arm_rec:
                    continue
                std_list, eos_list, cls_list = [], [], []
                for sd in seeds_req:
                    rdir = study_out / f"{arm_key}_{qt}_math150_s{sd}"
                    if not (rdir / "responses.jsonl").exists():
                        continue
                    s, e, c, _ = _extract_flags(rdir, math_ids)
                    flags_cache[(arm_key, qt, sd)] = (s, e, c)
                    std_list.append(s)
                    eos_list.append(e)
                    cls_list.append(c)
                if not std_list:
                    continue
                flat_std = [x for sub in std_list for x in sub]
                flat_eos = [x for sub in eos_list for x in sub]
                flat_cls = [x for sub in cls_list for x in sub]
                entry: dict[str, Any] = {
                    "n": len(flat_std),
                    "std_acc": sum(flat_std) / len(flat_std),
                    "clean_eos_acc": sum(flat_eos) / len(flat_eos),
                    "closed_think_acc": sum(flat_cls) / len(flat_cls),
                    "ppl": arm_rec[qt]["ppl"]["ppl"],
                    "copy90_acc": arm_rec[qt]["copy90"]["accuracy"],
                    "hit_limit_rate_s42": arm_rec[qt]["math_seeds"][f"seed_{seeds_req[0]}"]["hit_limit_rate"],
                    "loop_rate_s42": arm_rec[qt]["math_seeds"][f"seed_{seeds_req[0]}"]["loop_rate"],
                    "mean_tokens_s42": arm_rec[qt]["math_seeds"][f"seed_{seeds_req[0]}"]["mean_completion_tokens"],
                }
                if arm_key != "baseline" and ("baseline", qt, seeds_req[0]) in flags_cache:
                    b_std_all = [flags_cache[("baseline", qt, sd)][0] for sd in seeds_req if ("baseline", qt, sd) in flags_cache]
                    b_eos_all = [flags_cache[("baseline", qt, sd)][1] for sd in seeds_req if ("baseline", qt, sd) in flags_cache]
                    if len(b_std_all) == len(std_list):
                        entry["vs_baseline_mcnemar_std"] = mcnemar_exact([x for sub in b_std_all for x in sub], flat_std)
                        entry["vs_baseline_mcnemar_eos"] = mcnemar_exact([x for sub in b_eos_all for x in sub], flat_eos)
                        if len(std_list) > 1:
                            entry["vs_baseline_clustered_std"] = clustered_sign_flip_p(b_std_all, std_list)
                            entry["vs_baseline_clustered_eos"] = clustered_sign_flip_p(b_eos_all, eos_list)
                per_precision[qt][arm_key] = entry

        # 3. Precision x Method Double-Crossover Interaction Tests (Q8_0 -> Q4_0 / Q4_K_M / Q3_K_M)
        interactions: dict[str, Any] = {}
        for lo_qt in [q for q in ("Q4_K_M", "Q4_0", "Q3_K_M") if q in study_quants]:
            for m2 in ("bawsc32_res", "bawsc256_res"):
                keys_ok = all((m, q, 42) in flags_cache for m in ("oblique_res", m2) for q in ("Q8_0", lo_qt))
                if keys_ok:
                    interactions[f"{m2}_vs_oblique_Q8_to_{lo_qt}_std"] = precision_method_interaction_p(
                        flags_cache[("oblique_res", "Q8_0", 42)][0],
                        flags_cache[(m2, "Q8_0", 42)][0],
                        flags_cache[("oblique_res", lo_qt, 42)][0],
                        flags_cache[(m2, lo_qt, 42)][0],
                    )
                    interactions[f"{m2}_vs_oblique_Q8_to_{lo_qt}_eos"] = precision_method_interaction_p(
                        flags_cache[("oblique_res", "Q8_0", 42)][1],
                        flags_cache[(m2, "Q8_0", 42)][1],
                        flags_cache[("oblique_res", lo_qt, 42)][1],
                        flags_cache[(m2, lo_qt, 42)][1],
                    )

        # 4. Greedy-Perturbation Illusion Audit at 8B
        greedy_audit: dict[str, Any] = {}
        base_g_dir = study_out / "baseline_Q8_0_math150_greedy"
        if (base_g_dir / "responses.jsonl").exists():
            bg_std, bg_eos, _, _ = _extract_flags(base_g_dir, math_ids)
            greedy_audit["baseline"] = {"std_acc": sum(bg_std) / len(bg_std), "clean_eos_acc": sum(bg_eos) / len(bg_eos)}
            for g_arm in ("random_matched", "bawsc256_res"):
                gd = study_out / f"{g_arm}_Q8_0_math150_greedy"
                if (gd / "responses.jsonl").exists():
                    gs, ge, _, _ = _extract_flags(gd, math_ids)
                    flips = sum(1 for a1, b1 in zip(bg_std, gs) if a1 != b1)
                    greedy_audit[g_arm] = {
                        "std_acc": sum(gs) / len(gs),
                        "clean_eos_acc": sum(ge) / len(ge),
                        "flip_rate_vs_baseline": flips / len(gs),
                        "mcnemar_std": mcnemar_exact(bg_std, gs),
                        "mcnemar_eos": mcnemar_exact(bg_eos, ge),
                    }

        # 4b. Direct Corollary 1 (k=256 vs k=32 vs noop_256 vs baseline) & Pooled Cross-Benchmark McNemar!
        corollary1_direct: dict[str, Any] = {}
        if "Q3_K_M" in study_quants:
            for a_k, b_k in [
                ("baseline", "bawsc256_res"),
                ("bawsc32_res", "bawsc256_res"),
                ("ba_wsc_noop_256", "bawsc256_res"),
                ("oblique_res", "bawsc256_res"),
            ]:
                if (a_k, "Q3_K_M", 42) in flags_cache and (b_k, "Q3_K_M", 42) in flags_cache:
                    sa, ea, _ = flags_cache[(a_k, "Q3_K_M", 42)]
                    sb, eb, _ = flags_cache[(b_k, "Q3_K_M", 42)]
                    corollary1_direct[f"{b_k}_vs_{a_k}_Q3_K_M_math150"] = {
                        "std": mcnemar_exact(sa, sb),
                        "eos": mcnemar_exact(ea, eb),
                    }

        def _load_correct_list(rdir: Path) -> list[bool] | None:
            rf = rdir / "responses.jsonl"
            if not rf.exists():
                return None
            mp = {json.loads(l)["id"]: json.loads(l) for l in rf.read_text(encoding="utf-8").splitlines() if l.strip()}
            return [bool(mp[i]["grade"]["correct"]) for i in sorted(mp)]

        pooled_tests: dict[str, Any] = {}
        for qt, pairs, seeds_use in [
            ("Q3_K_M", [("baseline", "bawsc256_res"), ("bawsc32_res", "bawsc256_res"), ("oblique_res", "bawsc256_res")], [42]),
            ("Q8_0", [("baseline", "bawsc256_res"), ("baseline", "random_matched"), ("baseline", "oblique_res"), ("baseline", "bawsc32_res")], q8_seeds),
        ]:
            if qt not in study_quants:
                continue
            for a_k, b_k in pairs:
                all_a, all_b = [], []
                dirs_pairs = (
                    [(study_out / f"{a_k}_{qt}_math150_s{sd}", study_out / f"{b_k}_{qt}_math150_s{sd}") for sd in seeds_use]
                    + [
                        (study_out / f"{a_k}_{qt}_copy90", study_out / f"{b_k}_{qt}_copy90"),
                        (ood_out / f"{a_k}_{qt}_gsm8k100", ood_out / f"{b_k}_{qt}_gsm8k100"),
                        (ood_out / f"{a_k}_{qt}_arc100", ood_out / f"{b_k}_{qt}_arc100"),
                    ]
                )
                ok = True
                for da, db in dirs_pairs:
                    la, lb = _load_correct_list(da), _load_correct_list(db)
                    if la is None or lb is None or len(la) != len(lb):
                        ok = False
                        break
                    all_a.extend(la)
                    all_b.extend(lb)
                if ok and all_a:
                    pooled_tests[f"pooled_{qt}_{b_k}_vs_{a_k}"] = mcnemar_exact(all_a, all_b)

        audit_out = {
            "model": MODEL_NAME,
            "total_responses_logged": total_responses,
            "total_errors": total_errors,
            "per_precision": per_precision,
            "precision_x_method_interactions": interactions,
            "corollary1_q3_direct": corollary1_direct,
            "pooled_cross_benchmark": pooled_tests,
            "greedy_illusion_8b": greedy_audit,
        }
        (rep_dir / "heldout_stats_audit.json").write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")

        # 5. Write compact RESULTS_SUMMARY.md
        lines = [
            f"# Scale-Up Results: {MODEL_NAME}",
            "",
            f"- **Total raw responses audited:** `{total_responses}` (`{total_errors}` errors)",
            f"- **Frozen study layers:** `{study_res['layers']}`",
            f"- **Frozen dev alphas:** `{study_res['alphas']}`",
            "",
            "## Held-Out MATH-500-strat150 + Copy-90 + WikiText-2 PPL",
            "",
            "| Precision | Arm | N | Std Acc | Clean-EOS | Hit-Lim | Loop | Copy-90 | PPL | McNemar p (EOS) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for qt in study_quants:
            for arm_key, e in per_precision.get(qt, {}).items():
                p_eos = e.get("vs_baseline_mcnemar_eos", {}).get("mcnemar_p_two_sided")
                p_str = f"{p_eos:.4f}" if p_eos is not None else "—"
                lines.append(
                    f"| {qt} | `{arm_key}` | {e['n']} | {100*e['std_acc']:.2f}% | {100*e['clean_eos_acc']:.2f}% | "
                    f"{100*e['hit_limit_rate_s42']:.1f}% | {100*e['loop_rate_s42']:.1f}% | "
                    f"{100*e['copy90_acc']:.1f}% | {e['ppl']:.3f} | {p_str} |"
                )
        if interactions:
            lines += ["", "## Precision x Method Double-Crossover Interaction Tests (100k permutations)", ""]
            lines.append("| Contrast | Oblique Drop | BA-WSC Drop | Interaction Delta | p (two-sided) |")
            lines.append("|---|---:|---:|---:|---:|")
            for k, v in interactions.items():
                lines.append(
                    f"| `{k}` | {100*v['m1_drop']:+.2f} pp | {100*v['m2_drop']:+.2f} pp | "
                    f"{100*v['interaction_delta']:+.2f} pp | {v['p_two_sided']:.4f} |"
                )
        if corollary1_direct:
            lines += ["", "## Corollary 1 Direct Pairwise Tests at 3-Bit Q3_K_M (MATH-150)", ""]
            lines.append("| Contrast | Std Delta | Std p | Clean-EOS Delta | Clean-EOS p |")
            lines.append("|---|---:|---:|---:|---:|")
            for k, v in corollary1_direct.items():
                lines.append(
                    f"| `{k}` | {100*v['std']['delta']:+.2f} pp | {v['std']['mcnemar_p_two_sided']:.4f} | "
                    f"{100*v['eos']['delta']:+.2f} pp | {v['eos']['mcnemar_p_two_sided']:.4f} |"
                )
        if pooled_tests:
            lines += ["", "## Pooled Cross-Benchmark Paired McNemar (MATH + Copy + GSM8K + ARC)", ""]
            lines.append("| Contrast | N | Base Acc | Edit Acc | Delta | Rescued/Broken | p (two-sided) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for k, v in pooled_tests.items():
                lines.append(
                    f"| `{k}` | {v['n']} | {100*v['a_acc']:.2f}% | {100*v['b_acc']:.2f}% | "
                    f"{100*v['delta']:+.2f} pp | {v['rescued_by_b']}/{v['broken_by_b']} | {v['mcnemar_p_two_sided']:.5f} |"
                )
        if greedy_audit:
            lines += ["", "## Greedy-Perturbation Illusion Test at 8B (Q8_0, temp=0.0)", ""]
            lines.append("```json")
            lines.append(json.dumps(greedy_audit, indent=2))
            lines.append("```")

        # Include Theorem 1 / Corollary 1 summary if present
        t1_file = rep_dir / "theorem1_corollary1_quant_audit.json"
        if t1_file.exists():
            t1 = json.loads(t1_file.read_text(encoding="utf-8"))
            tn = t1["tensor"]
            lines += ["", f"## Theorem 1 (k=32) & Corollary 1 (k=256) Tensor Audit (`{tn}`)", ""]
            lines.append("| Method | Q4_0 Cos | Q4_0 Collat | Q4_K_M Cos | Q4_K_M Collat | Q3_K_M Cos | Q3_K_M Collat | Mix-32 | Mix-256 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mk, mv in t1["methods"].items():
                q40 = mv["quants"]["Q4_0"][tn]
                q4k = mv["quants"]["Q4_K_M"][tn]
                q3k = mv["quants"]["Q3_K_M"][tn]
                lines.append(
                    f"| `{mk}` | {q40['cosine_sim_full']:.4f} | {q40['collateral_to_signal_ratio']:.4f} | "
                    f"{q4k['cosine_sim_full']:.4f} | {q4k['collateral_to_signal_ratio']:.4f} | "
                    f"{q3k['cosine_sim_full']:.4f} | {q3k['collateral_to_signal_ratio']:.4f} | "
                    f"{q3k['mixed_32blocks']} | {q3k['mixed_256blocks']} |"
                )

        # Include OOD GSM8K-100 & ARC-100 table if present
        ood_file = rep_dir / "heldout_ood_results.json"
        if ood_file.exists():
            ood_d = json.loads(ood_file.read_text(encoding="utf-8"))
            lines += ["", "## Held-Out OOD Generalization (GSM8K-100 & ARC-Challenge-100)", ""]
            lines.append("| Precision | Arm | GSM8K-100 Acc | GSM8K Hit-Lim | ARC-100 Acc | ARC Hit-Lim |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for qt in [q.strip() for q in a.ood_quants.split(",") if q.strip()]:
                for arm_key, arm_v in ood_d.get("arms", {}).items():
                    if qt not in arm_v:
                        continue
                    gm = arm_v[qt].get("gsm8k_100", {})
                    ac = arm_v[qt].get("arc_100", {})
                    lines.append(
                        f"| {qt} | `{arm_key}` | {100*gm.get('accuracy', 0):.1f}% | "
                        f"{100*gm.get('hit_limit_rate', 0):.1f}% | "
                        f"{100*ac.get('accuracy', 0):.1f}% | {100*ac.get('hit_limit_rate', 0):.1f}% |"
                    )

        # Include 8B Quantization Cliff baseline table if present
        base_file = base_out / "baseline_summary.json"
        if base_file.exists():
            bd = json.loads(base_file.read_text(encoding="utf-8"))
            lines += ["", "## 8B Quantization Cliff Baseline (cal_math_50 + WikiText-2 PPL)", ""]
            lines.append("| Precision | WikiText-2 PPL | cal_math_50 Acc | Hit-Limit | Loop Rate |")
            lines.append("|---|---:|---:|---:|---:|")
            for qt in ("FP", "Q8_0", "Q4_K_M", "Q4_0", "Q3_K_M"):
                if qt not in bd.get("precisions", {}):
                    continue
                pr = bd["precisions"][qt]
                ppl_v = pr["ppl"]["ppl"]
                cm = pr.get("cal_math50_stoch")
                if cm:
                    lines.append(
                        f"| {qt} | {ppl_v:.4f} | {100*cm['accuracy']:.1f}% | "
                        f"{100*cm['hit_limit_rate']:.1f}% | {100*cm['loop_rate']:.1f}% |"
                    )
                else:
                    lines.append(f"| {qt} | {ppl_v:.4f} | — | — | — |")

        summary_md = rep_dir / "RESULTS_SUMMARY.md"
        summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(summary_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
