"""Synthesize studio neural narration locally via Kokoro-82M (kokoro-onnx, am_michael),
cache per-beat WAVs, compute exact millisecond visual triggers, export
artifacts/video/narrated_timeline.json, and mix a sidechain-ducked 48 kHz stereo
cinema soundtrack via fast scipy.signal.fftconvolve."""
from __future__ import annotations

import json
import pathlib
import numpy as np
from kokoro_onnx import Kokoro
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, fftconvolve, resample_poly


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "video"
TTS_MODELS = OUT_DIR / "tts_models"
BEAT_CACHE = OUT_DIR / "kokoro_beats"
TIMELINE_JSON = OUT_DIR / "narrated_timeline.json"
FINAL_WAV = OUT_DIR / "wsp_narrated_master.wav"

SR = 48000
FPS = 30  # Crisp 1080p30 documentary standard (smooth motion + 2x faster render)
VOICE = "am_michael"
SPEED = 1.18

# 14 high-retention, zero-fluff documentary beats across all 9 Acts (~132s = 2m 12s total)
BEATS = [
    # ACT 1: HOOK & TITLE
    {
        "id": "a1_hook", "act": 0, "pre_gap": 0.40,
        "tts": "What if you could fix a broken reasoning model without training it, without adding a single byte, and without slowing it down? This is Weight-Space Programming: five models up to eight point two billion parameters, eight quantizers, and thirty-three thousand seven hundred forty-one verified responses.",
        "cap": "Weight-Space Programming · Zero gradients, zero extra bytes · 5 models (0.6B→8.2B) · 8 quantizers · 33,741 responses.",
    },
    # ACT 2: THE PROBLEM & QUANTIZATION CLIFF
    {
        "id": "a2_problem", "act": 1, "pre_gap": 0.55,
        "tts": "Reasoning models often find the right answer by token three hundred, then doubt themselves into an endless loop until cutoff. Compress them to four-bit or three-bit, and those loops explode up to eight times worse — while standard decoding hacks like dry samplers actually hurt math accuracy.",
        "cap": "Models solve early, then loop to cutoff. 4-bit/3-bit explodes loops 8.2× — and DRY samplers hurt math (p = 0.039).",
    },
    # ACT 3: TWO EVALUATION TRAPS
    {
        "id": "a3_greedy", "act": 2, "pre_gap": 0.55,
        "tts": "Before claiming any edit works, we tested pure random Gaussian noise. Under greedy decoding, zero-information noise faked a plus six point jump on a small model, inflated eight-B gains nearly three-fold, and faked a significant minus six point drop on Qwen-three eight-B.",
        "cap": "Greedy trap: pure noise fakes +6.0pp (0.6B), 2.7× inflation (Llama-8B), and -6.0pp (p = 0.049!) on Qwen3-8B.",
    },
    {
        "id": "a3_stoch_echo", "act": 2, "pre_gap": 0.25,
        "tts": "Flip to multi-seed stochastic sampling, and every fake noise bar collapses to zero. Standard boxed graders also missed high-dose edits that echoed final answers until timeout — so every result here uses Strict Clean E-O-S.",
        "cap": "Stochastic sampling collapses random noise to 0.0 (+0.17pp, p=0.93). Echo Trap fixed via Strict Clean-EOS.",
    },
    # ACT 4: UNIVERSAL 5-MODEL ANATOMY
    {
        "id": "a4_anatomy", "act": 3, "pre_gap": 0.55,
        "tts": "Using a bit-exact PyTorch bridge, we scanned every layer across five models and four architectures: pure attention, hybrid Delta-Net, Qwen-two, and Llama-three. Every architecture concentrates control in late M-L-P layers — and on Qwen-three eight-B, layer sixteen exploded thirty-three point five times in a single step.",
        "cap": "0.00e+00-diff tracer across 5 models & 4 architectures: universal late-MLP surge + Qwen3-8B L16 33.5× leap!",
    },
    # ACT 5: THREE CLOSED-FORM INVENTIONS
    {
        "id": "a5_inv12", "act": 4, "pre_gap": 0.55,
        "tts": "From just sixty calibration examples, we derived three closed-form compilers. First, a Virtual Constant-One Bias register for exact if-then thresholds inside bias-free Swi-G-L-U layers. Second, Null-Space Oblique Surgery — steering loops to closure orthogonal to normal text at ten times lower perplexity cost.",
        "cap": "Invention 1: Virtual Bias b* (bias-free thresholds) · Invention 2: Null-Space Oblique Surgery (10× cleaner PPL).",
    },
    {
        "id": "a5_inv3", "act": 4, "pre_gap": 0.22,
        "tts": "Third, compiling nonlinear threshold gates into under two percent of dormant neurons, staying silent on normal text with near-zero perplexity drift.",
        "cap": "Invention 3 — Dormant-SwiGLU Compilation (BA-WSC): <2% dormant neurons with near-zero or negative ΔPPL.",
    },
    # ACT 6: CROWN JEWEL — THEOREM 1, LIVE PERMUTATION & 8 QUANTIZERS
    {
        "id": "a6_shatter_perm", "act": 5, "pre_gap": 0.55,
        "tts": "Now the hardest wall: four-bit and three-bit quantization shreds floating-point edits because shared block scales corrupt up to seventy-five percent of unedited neighbors. Our zero-byte fix exploits exact Swi-G-L-U permutation symmetry: watch matrix P pack edited neurons into group zero — zero floating-point change, zero percent neighbors altered.",
        "cap": "Exact SwiGLU permutation P packs edits into dedicated Group 0: 0.000000 FP diff → 0.000% neighbors altered!",
    },
    {
        "id": "a6_8quants", "act": 5, "pre_gap": 0.25,
        "tts": "Across eight production quantizers, neighbor collateral drops up to sixteen thousand times on G-G-U-F, ninety-three thousand times on A-W-Q and G-P-T-Q, and yields twenty times cleaner perplexity on live PyTorch N-F-four — exposing double-quantization scale coupling.",
        "cap": "8 Quantizers: 16,685× GGUF · 93,286× AWQ/GPTQ · 20.1× cleaner live CUDA NF4 PPL + Level-2 DQ discovery.",
    },
    # ACT 7: 5-MODEL CAUSAL PROOF & ZERO-SHOT SCIENCE
    {
        "id": "a7_meta", "act": 6, "pre_gap": 0.55,
        "tts": "Across twelve hundred stochastic math rollouts spanning all five models, random noise is flat zero while our closed-form edits gain plus five point five points. On Qwen-three eight-B, editing three of thirty-six layers beat random by eight point seven points while lowering perplexity across eight, four, and three bits.",
        "cap": "5-Model Q8_0 (N=1,200): Oblique +5.50pp (p=7.2e-7) · Qwen3-8B: +8.7pp vs random with strictly NEGATIVE ΔPPL!",
    },
    {
        "id": "a7_ood", "act": 6, "pre_gap": 0.22,
        "tts": "Math-calibrated edits even transferred zero-shot to science — gaining fifteen points on ARC Challenge and cutting runtime thirty percent.",
        "cap": "Zero science calibration → +15.0pp on ARC-Challenge-100 (p=0.0003) & 30% faster wall-clock latency.",
    },
    # ACT 8: LOW-BIT PROOFS & HONEST BOUNDARIES
    {
        "id": "a8_lowbit", "act": 7, "pre_gap": 0.55,
        "tts": "At low precision, post-quantization healing boosts three-bit accuracy sixty-eight percent, drives replicated crossovers on small models, and super-block packing finished first on all four three-bit Llama-eight-B benchmarks.",
        "cap": "Low-bit wins: +68% rel. 3-bit PQ-Heal · Fisher crossover p=0.0021 · Llama-8B Q3_K_M #1 all 4 suites (p=0.0022).",
    },
    {
        "id": "a8_honest", "act": 7, "pre_gap": 0.25,
        "tts": "And we publish every boundary upfront: on three-bit Qwen-three eight-B, Q-four-K promotion kept dense edits ahead on accuracy while block alignment won perplexity, and live N-F-four accuracy was flat.",
        "cap": "Honest limits: Qwen3-8B Q3_K_M Q4_K promotion cushions dense acc (BA-WSC wins PPL); live NF4 acc flat.",
    },
    # ACT 9: OUTRO
    {
        "id": "a9_outro", "act": 8, "pre_gap": 0.55,
        "tts": "Five models. Eight quantizers. Zero gradients, zero errors. Both papers, all nine figures, and the one-command verifier are open source right now.",
        "cap": "Both papers · 9 figures · 72/72 automated checks · Open source now at github.com/AKMessi/weight-space-programming",
    },
]


def synthesize_all_beats_local() -> list[np.ndarray]:
    BEAT_CACHE.mkdir(parents=True, exist_ok=True)
    kokoro = Kokoro(
        str(TTS_MODELS / "kokoro-v1.0.onnx"),
        str(TTS_MODELS / "voices-v1.0.bin"),
    )
    waves: list[np.ndarray] = []
    for i, b in enumerate(BEATS, start=1):
        # Cache keyed by beat id + text hash so edits invalidate cleanly
        h = hex(abs(hash((b["tts"], VOICE, SPEED))))[2:10]
        cache_p = BEAT_CACHE / f"{b['id']}_{h}.wav"
        if cache_p.exists():
            sr_c, dat = wavfile.read(str(cache_p))
            assert sr_c == SR
            sig = dat.astype(np.float64) / 32768.0
            print(f"  [cache  {i:02d}/{len(BEATS)}] {b['id']:16s} ({len(sig)/SR:5.2f}s)", flush=True)
        else:
            samples, sr_in = kokoro.create(b["tts"], voice=VOICE, speed=SPEED, lang="en-us")
            sig = samples.astype(np.float64)
            if sr_in != SR:
                sig = resample_poly(sig, SR, sr_in)
            nz = np.where(np.abs(sig) > 0.004)[0]
            if len(nz) > 0:
                pad = int(0.038 * SR)
                sig = sig[max(0, int(nz[0]) - pad) : min(len(sig), int(nz[-1]) + pad)]
            mf = min(int(0.012 * SR), len(sig) // 4)
            if mf > 0:
                sig[:mf] *= np.linspace(0, 1, mf)
                sig[-mf:] *= np.linspace(1, 0, mf)
            wavfile.write(str(cache_p), SR, np.clip(sig * 32767.0, -32768, 32767).astype(np.int16))
            print(f"  [kokoro {i:02d}/{len(BEATS)}] {b['id']:16s} ({len(sig)/SR:5.2f}s)", flush=True)
        waves.append(sig)
    return waves


def highpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, cutoff / (SR * 0.5), btype="high")
    return filtfilt(b, a, sig)


def lowpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, min(cutoff / (SR * 0.5), 0.95), btype="low")
    return filtfilt(b, a, sig)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [lo / (SR * 0.5), min(hi / (SR * 0.5), 0.95)], btype="band")
    return filtfilt(b, a, sig)


def master_voice(voice: np.ndarray) -> np.ndarray:
    v = highpass(voice, 75.0, order=2)
    v = v + 0.22 * bandpass(v, 2600.0, 5200.0, order=2)
    win = int(0.06 * SR)
    sq = fftconvolve(v * v, np.ones(win) / win, mode="same")
    rms = np.sqrt(np.maximum(sq, 1e-10))
    thr = 0.085
    gain = np.where(rms > thr, (thr / rms) ** 0.45, 1.0)
    gain = lowpass(gain, 14.0, order=2)
    v = v * gain
    v *= 0.78 / (np.max(np.abs(v)) + 1e-9)
    return v


def add_stereo(buf_l: np.ndarray, buf_r: np.ndarray, start_s: float, sl: np.ndarray, sr_: np.ndarray | None = None) -> None:
    if sr_ is None:
        sr_ = sl
    i0 = int(round(start_s * SR))
    if i0 < 0:
        sl, sr_, i0 = sl[-i0:], sr_[-i0:], 0
    n = min(len(sl), len(buf_l) - i0)
    if n > 0:
        buf_l[i0 : i0 + n] += sl[:n]
        buf_r[i0 : i0 + n] += sr_[:n]


def synth_pad(dur: float, bass_f: float, freqs: list[float], energy: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * (dur + 1.6))
    t = np.arange(n) / SR
    atk_n = int(min(0.9, dur * 0.25) * SR)
    env = np.ones(n)
    env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    tail0 = int(dur * SR)
    if tail0 < n:
        rem = n - tail0
        env[tail0:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(rem) / rem))
    l = (0.22 * np.sin(2 * np.pi * bass_f * t) + 0.06 * np.sin(2 * np.pi * 2 * bass_f * t)) * env * energy
    r = l.copy()
    for idx, f in enumerate(freqs):
        det = 0.0022 * (1 + 0.35 * idx)
        lfo = 1.0 + 0.0012 * np.sin(2 * np.pi * (0.18 + 0.05 * idx) * t)
        v = (
            np.sin(2 * np.pi * f * (1 - det) * lfo * t)
            + np.sin(2 * np.pi * f * (1 + det) * lfo * t + 0.7)
            + 0.32 * np.sin(2 * np.pi * 2 * f * t + 1.1)
        ) * (0.062 * energy) * env
        pan = 0.25 + 0.5 * (idx / max(1, len(freqs) - 1))
        l += v * (1.0 - pan * 0.55)
        r += v * (0.45 + pan * 0.55)
    return lowpass(l, 1500 + 700 * energy, 2), lowpass(r, 1500 + 700 * energy, 2)


def synth_pluck(freq: float, dur: float = 0.48, amp: float = 0.05, pan: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.exp(-t * 7.0) * (1.0 - np.exp(-t * 280.0))
    s = (np.sin(2 * np.pi * freq * t) + 0.32 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 9.0)) * env * amp
    return s * (1.0 - 0.55 * pan), s * (0.45 + 0.55 * pan)


def synth_whoosh(dur: float = 0.85, amp: float = 0.075) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.sin(np.pi * t / dur) ** 1.8
    phase = 2 * np.pi * (50.0 * t + 0.5 * 62.0 * t * t / dur)
    sub = np.sin(phase) * env * (amp * 1.15)
    nz = rng.standard_normal(n)
    al = bandpass(nz, 240, 2000, 2) * env * (amp * 0.42)
    ar = bandpass(np.roll(nz, 180), 280, 2200, 2) * env * (amp * 0.42)
    return sub + al, sub + ar


def synth_chime(freq: float = 880.0, amp: float = 0.065, dur: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.exp(-t * 4.8) * (1.0 - np.exp(-t * 420.0))
    s = (0.78 * np.sin(2 * np.pi * freq * t) + 0.22 * np.sin(2 * np.pi * 1.5 * freq * t) * np.exp(-t * 6.0)) * env * amp
    return s * 0.95, s * 1.05


def synth_perm_glide(dur: float = 2.6, amp: float = 0.075) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    l, r = np.zeros(n), np.zeros(n)
    notes = [293.66, 329.63, 349.23, 440.00, 523.25, 587.33, 659.25, 880.00]
    for i, f in enumerate(notes):
        s = int((i * (dur * 0.65) / len(notes)) * SR)
        pl, pr = synth_pluck(f, dur=0.72, amp=amp * (0.7 + 0.06 * i), pan=i / (len(notes) - 1))
        m = min(len(pl), n - s)
        if m > 0:
            l[s : s + m] += pl[:m]
            r[s : s + m] += pr[:m]
    return l, r


def main() -> None:
    print(f"Synthesizing {len(BEATS)} documentary beats locally with Kokoro-82M ({VOICE}, speed={SPEED})...", flush=True)
    beat_waves = synthesize_all_beats_local()

    cur_t = 0.0
    beat_records = []
    act_starts: dict[int, float] = {}
    wave_segments: list[tuple[float, np.ndarray]] = []

    for b, sig in zip(BEATS, beat_waves):
        dur = len(sig) / float(SR)
        act_idx = b["act"]
        if act_idx not in act_starts:
            act_cut_t = cur_t if act_idx == 0 else cur_t + 0.30
            act_starts[act_idx] = act_cut_t
            t0 = act_cut_t + 0.42
        else:
            t0 = cur_t + b["pre_gap"]
        t1 = t0 + dur
        cur_t = t1
        wave_segments.append((t0, sig))
        beat_records.append({
            "id": b["id"], "act": act_idx,
            "t0": round(t0, 4), "t1": round(t1, 4), "dur": round(dur, 4), "cap": b["cap"],
        })

    total_dur = round(cur_t + 2.4, 2)
    acts_out = [
        {"act": a, "t0": round(act_starts[a], 4), "t1": round(act_starts[a + 1] if a + 1 in act_starts else total_dur, 4)}
        for a in range(9)
    ]
    bm = {r["id"]: r for r in beat_records}

    # Exact spoken-phrase triggers mapped 1:1 to launch_film.html!
    triggers = {
        "a1_scope":     bm["a1_hook"]["t0"] + bm["a1_hook"]["dur"] * 0.44,
        "a2_cliff":     bm["a2_problem"]["t0"] + bm["a2_problem"]["dur"] * 0.44,
        "a3_stoch":     bm["a3_stoch_echo"]["t0"],
        "a3_echo":      bm["a3_stoch_echo"]["t0"] + bm["a3_stoch_echo"]["dur"] * 0.38,
        "a4_l16":       bm["a4_anatomy"]["t0"] + bm["a4_anatomy"]["dur"] * 0.72,
        "a5_inv1":      bm["a5_inv12"]["t0"] + 1.8,
        "a5_inv2":      bm["a5_inv12"]["t0"] + bm["a5_inv12"]["dur"] * 0.56,
        "a5_inv3":      bm["a5_inv3"]["t0"],
        "a6_permute":   bm["a6_shatter_perm"]["t0"] + bm["a6_shatter_perm"]["dur"] * 0.62,
        "a6_8quants":   bm["a6_8quants"]["t0"],
        "a7_meta":      bm["a7_meta"]["t0"],
        "a7_qwen8b":    bm["a7_meta"]["t0"] + bm["a7_meta"]["dur"] * 0.48,
        "a7_ood":       bm["a7_ood"]["t0"],
        "a8_lowbit":    bm["a8_lowbit"]["t0"],
        "a8_honest":    bm["a8_honest"]["t0"],
        "a9_outro":     bm["a9_outro"]["t0"],
    }

    timeline = {
        "total_duration": total_dur,
        "fps": FPS,
        "total_frames": int(round(total_dur * FPS)),
        "voice": f"kokoro-82m:{VOICE}",
        "speed": SPEED,
        "acts": acts_out,
        "beats": beat_records,
        "triggers": {k: round(v, 4) for k, v in triggers.items()},
    }
    TIMELINE_JSON.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    print(f"[OK] Timeline exported: {total_dur:.2f}s ({timeline['total_frames']} frames @ {FPS}fps)", flush=True)
    for a in acts_out:
        print(f"  Act {a['act']+1}: {a['t0']:6.2f}s -> {a['t1']:6.2f}s ({a['t1']-a['t0']:5.2f}s)", flush=True)

    # Assemble & master voice
    n_samples = int(round(total_dur * SR))
    voice_raw = np.zeros(n_samples, dtype=np.float64)
    for t0, sig in wave_segments:
        i0 = int(round(t0 * SR))
        m = min(len(sig), n_samples - i0)
        if m > 0:
            voice_raw[i0 : i0 + m] += sig[:m]
    voice_m = master_voice(voice_raw)

    # Cinema soundtrack synced to exact act boundaries & spoken triggers
    mus_l = np.zeros(n_samples, dtype=np.float64)
    mus_r = np.zeros(n_samples, dtype=np.float64)
    chord_pal = [
        (73.42, [146.83, 220.00, 261.63, 329.63], 0.85),
        (58.27, [116.54, 174.61, 220.00, 293.66], 0.90),
        (65.41, [130.81, 196.00, 261.63, 293.66], 0.92),
        (87.31, [174.61, 220.00, 261.63, 329.63], 0.98),
        (58.27, [116.54, 174.61, 220.00, 293.66], 0.96),
        (73.42, [146.83, 220.00, 261.63, 349.23], 1.08),
        (87.31, [174.61, 220.00, 261.63, 329.63], 1.10),
        (65.41, [130.81, 196.00, 261.63, 329.63], 0.96),
        (73.42, [146.83, 220.00, 293.66, 369.99], 0.92),
    ]
    for a, (bass, freqs, en) in zip(acts_out, chord_pal):
        pl, pr = synth_pad(a["t1"] - a["t0"], bass, freqs, energy=en)
        add_stereo(mus_l, mus_r, a["t0"], pl, pr)

    beat = 60.0 / 112.0
    arp_scale = [293.66, 349.23, 440.00, 523.25, 587.33, 659.25]
    t_cur = acts_out[1]["t0"]
    step_i = 0
    while t_cur < acts_out[8]["t0"] - 0.3:
        if step_i % 4 == 0:
            kn = int(SR * 0.20)
            kt = np.arange(kn) / SR
            kf = 76.0 * np.exp(-kt * 18.0) + 42.0
            ks = np.sin(2 * np.pi * np.cumsum(kf) / SR) * np.exp(-kt * 13.5) * 0.14
            add_stereo(mus_l, mus_r, t_cur, ks, ks)
        if step_i % 2 == 0 and t_cur >= acts_out[2]["t0"]:
            note = arp_scale[(step_i * 2 + (step_i // 8)) % len(arp_scale)]
            pl, pr = synth_pluck(note, dur=0.42, amp=0.045, pan=0.2 + 0.6 * ((step_i % 5) / 4.0))
            add_stereo(mus_l, mus_r, t_cur, pl, pr)
        t_cur += beat * 0.5
        step_i += 1

    for a in acts_out[1:]:
        wl, wr = synth_whoosh()
        add_stereo(mus_l, mus_r, a["t0"] - 0.45, wl, wr)

    for key, f in [
        ("a3_stoch", 440.0), ("a4_l16", 880.0), ("a5_inv1", 523.25), ("a5_inv2", 587.33),
        ("a5_inv3", 659.25), ("a6_8quants", 880.0), ("a7_meta", 783.99), ("a7_qwen8b", 880.0),
        ("a9_outro", 587.33),
    ]:
        cl, cr = synth_chime(freq=f)
        add_stereo(mus_l, mus_r, triggers[key], cl, cr)

    gl, gr = synth_perm_glide()
    add_stereo(mus_l, mus_r, triggers["a6_permute"], gl, gr)

    for d_s, g in [(0.053, 0.19), (0.117, 0.13), (0.193, 0.085), (0.289, 0.05)]:
        d = int(d_s * SR)
        mus_l[d:] += mus_r[:-d] * g
        mus_r[d:] += mus_l[:-d] * g

    fin, fout = int(0.7 * SR), int(2.2 * SR)
    mus_l[:fin] *= np.linspace(0, 1, fin) ** 1.4
    mus_r[:fin] *= np.linspace(0, 1, fin) ** 1.4
    mus_l[-fout:] *= np.linspace(1, 0, fout) ** 1.8
    mus_r[-fout:] *= np.linspace(1, 0, fout) ** 1.8

    mpk = max(np.max(np.abs(mus_l)), np.max(np.abs(mus_r)), 1e-6)
    mus_l *= 0.42 / mpk
    mus_r *= 0.42 / mpk

    # FAST O(N log N) FFT sidechain ducking!
    speech_mask = np.zeros(n_samples, dtype=np.float64)
    for r in beat_records:
        i0 = max(0, int((r["t0"] - 0.12) * SR))
        i1 = min(n_samples, int((r["t1"] + 0.16) * SR))
        speech_mask[i0:i1] = 1.0
    kern = np.hanning(int(0.26 * SR))
    kern /= np.sum(kern)
    smooth_speech = np.clip(fftconvolve(speech_mask, kern, mode="same"), 0.0, 1.0)
    duck_gain = 0.88 - 0.62 * smooth_speech

    mix_l = voice_m * 0.92 + mus_l * duck_gain
    mix_r = voice_m * 0.92 + mus_r * duck_gain

    pk = max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)), 1e-6)
    mix_l = np.tanh((mix_l / pk) * 1.12) * (0.87 / np.tanh(1.12))
    mix_r = np.tanh((mix_r / pk) * 1.12) * (0.87 / np.tanh(1.12))

    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(FINAL_WAV), SR, pcm16)
    print(f"[OK] Studio narrated master WAV ready: {FINAL_WAV} ({total_dur:.2f}s, {FINAL_WAV.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
