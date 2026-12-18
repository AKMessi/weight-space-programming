"""Synthesize a cinema-grade ambient electronic launch soundtrack + frame-accurate
sound design (transitions, glassy data pings, permutation glide, climax chord)
for the 108.0-second Weight-Space Programming launch video (48 kHz Stereo WAV)."""
from __future__ import annotations

import pathlib
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt


SR = 48000
DURATION = 108.0
N_SAMPLES = int(SR * DURATION)

# Exact Act transition timestamps (seconds) — synced 1:1 with launch_film.html
ACT_TIMES = [0.0, 9.0, 20.0, 33.0, 46.0, 60.0, 76.0, 89.0, 100.0]

# Musical chord progression in D minor / F major cinematic mode (warm, deep, tech-keynote)
# Frequencies in Hz: (bass, pad1, pad2, pad3, shimmer)
CHORDS = [
    # Act 1 (0-9s): Mysterious deep Dm9 opening
    (0.0, 9.0,   73.42, [146.83, 220.00, 261.63, 329.63]),
    # Act 2 (9-20s): Tension Bbmaj7 -> A7sus4 (the problem / cliff)
    (9.0, 15.0,  58.27, [116.54, 174.61, 220.00, 293.66]),
    (15.0, 20.0, 55.00, [110.00, 164.81, 220.00, 293.66]),
    # Act 3 (20-33s): Analytical pulse Dm9 -> Csus2 (greedy trap & collapse)
    (20.0, 26.5, 73.42, [146.83, 220.00, 261.63, 329.63]),
    (26.5, 33.0, 65.41, [130.81, 196.00, 261.63, 293.66]),
    # Act 4 (33-46s): Discovery lift Fmaj7 -> G6 (5-model anatomy & L16 surge)
    (33.0, 39.5, 87.31, [174.61, 220.00, 261.63, 329.63]),
    (39.5, 46.0, 98.00, [196.00, 246.94, 293.66, 329.63]),
    # Act 5 (46-60s): Precision engineering Bbmaj7 -> Cmaj9 (3 inventions)
    (46.0, 53.0, 58.27, [116.54, 174.61, 220.00, 293.66]),
    (53.0, 60.0, 65.41, [130.81, 196.00, 246.94, 293.66]),
    # Act 6 (60-76s): Crown jewel Theorem 1 & permutation magic Dm9 -> Bbmaj7 -> C -> Fmaj9
    (60.0, 65.0, 73.42, [146.83, 220.00, 261.63, 329.63]),
    (65.0, 71.0, 58.27, [116.54, 174.61, 220.00, 349.23]),
    (71.0, 76.0, 65.41, [130.81, 196.00, 261.63, 329.63]),
    # Act 7 (76-89s): Hero triumph Fmaj9 -> Cmaj7 -> Dm9 (5-model N=1200 + Qwen3-8B)
    (76.0, 82.5, 87.31, [174.61, 220.00, 261.63, 329.63]),
    (82.5, 89.0, 65.41, [130.81, 196.00, 246.94, 329.63]),
    # Act 8 (89-100s): Confident grounded synthesis Bbmaj7 -> C6
    (89.0, 94.5, 58.27, [116.54, 174.61, 220.00, 293.66]),
    (94.5, 100.0, 65.41, [130.81, 196.00, 261.63, 329.63]),
    # Act 9 (100-108s): Warm resolving Dadd9 / Fmaj7 launch outro
    (100.0, 108.0, 73.42, [146.83, 220.00, 293.66, 369.99]),
]


def lowpass(sig: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, min(cutoff / (SR * 0.5), 0.95), btype="low")
    return filtfilt(b, a, sig)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [lo / (SR * 0.5), min(hi / (SR * 0.5), 0.95)], btype="band")
    return filtfilt(b, a, sig)


def add_stereo(buf_l: np.ndarray, buf_r: np.ndarray, start_s: float, sig_l: np.ndarray, sig_r: np.ndarray | None = None) -> None:
    if sig_r is None:
        sig_r = sig_l
    i0 = int(round(start_s * SR))
    if i0 < 0:
        sig_l = sig_l[-i0:]
        sig_r = sig_r[-i0:]
        i0 = 0
    n = min(len(sig_l), N_SAMPLES - i0)
    if n > 0:
        buf_l[i0 : i0 + n] += sig_l[:n]
        buf_r[i0 : i0 + n] += sig_r[:n]


def synth_pad_chord(dur: float, bass_f: float, freqs: list[float], energy: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * (dur + 1.6))
    t = np.arange(n) / SR
    # Smooth cosine attack & release crossfade
    atk = min(1.0, dur * 0.25)
    rel = 1.5
    env = np.ones(n)
    atk_n = int(atk * SR)
    rel_n = int(rel * SR)
    env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    tail_start = int(dur * SR)
    if tail_start < n:
        rem = n - tail_start
        env[tail_start:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(rem) / rem))

    left = np.zeros(n)
    right = np.zeros(n)

    # Warm analog sub-bass (sine + gentle 2nd harmonic)
    sub = 0.24 * np.sin(2 * np.pi * bass_f * t) + 0.07 * np.sin(2 * np.pi * 2 * bass_f * t)
    left += sub * env * energy
    right += sub * env * energy

    # Detuned stereo supersaw-like warm pad (pure harmonics, filtered)
    for idx, f in enumerate(freqs):
        detune = 0.0022 * (1 + 0.35 * idx)
        lfo = 1.0 + 0.0012 * np.sin(2 * np.pi * (0.18 + 0.05 * idx) * t)
        w1 = np.sin(2 * np.pi * f * (1.0 - detune) * lfo * t)
        w2 = np.sin(2 * np.pi * f * (1.0 + detune) * lfo * t + 0.7)
        w3 = 0.35 * np.sin(2 * np.pi * 2 * f * (1.0 + 0.5 * detune) * t + 1.2)
        w4 = 0.14 * np.sin(2 * np.pi * 3 * f * t + 2.1)
        pan = 0.25 + 0.5 * (idx / max(1, len(freqs) - 1))
        voice = (w1 + w2 + w3 + w4) * (0.068 * energy)
        left += voice * (1.0 - pan * 0.55) * env
        right += voice * (0.45 + pan * 0.55) * env

    left = lowpass(left, 1650 + 900 * energy, order=2)
    right = lowpass(right, 1650 + 900 * energy, order=2)
    return left, right


def synth_pluck(freq: float, dur: float = 0.55, amp: float = 0.09, pan: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.exp(-t * 6.8) * (1.0 - np.exp(-t * 280.0))
    tone = (
        np.sin(2 * np.pi * freq * t)
        + 0.38 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 9.0)
        + 0.14 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 14.0)
    ) * env * amp
    return tone * (1.0 - 0.55 * pan), tone * (0.45 + 0.55 * pan)


def synth_whoosh(dur: float = 0.85, amp: float = 0.085, rising: bool = True) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42 if rising else 99)
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    env = np.sin(np.pi * t / dur) ** 1.8
    # Sweep subtle tonal sub-swell underneath filtered air
    f0, f1 = (52.0, 118.0) if rising else (110.0, 48.0)
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / dur)
    sub = np.sin(phase) * env * (amp * 1.15)
    air_l = bandpass(noise, 260, 2200, order=2) * env * (amp * 0.45)
    air_r = bandpass(np.roll(noise, 180), 300, 2400, order=2) * env * (amp * 0.45)
    return sub + air_l, sub + air_r


def synth_chime(freq: float = 880.0, amp: float = 0.075, dur: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.exp(-t * 4.8) * (1.0 - np.exp(-t * 420.0))
    sig = (
        0.75 * np.sin(2 * np.pi * freq * t)
        + 0.25 * np.sin(2 * np.pi * 1.5 * freq * t) * np.exp(-t * 6.0)
        + 0.12 * np.sin(2 * np.pi * 2.0 * freq * t) * np.exp(-t * 8.5)
    ) * env * amp
    return sig * 0.95, sig * 1.05


def synth_permutation_glide(dur: float = 2.6, amp: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Silky ascending harmonic cascade for the live SwiGLU Permutation Matrix P animation."""
    n = int(SR * dur)
    l = np.zeros(n)
    r = np.zeros(n)
    notes = [293.66, 329.63, 349.23, 440.00, 523.25, 587.33, 659.25, 880.00]
    for i, f in enumerate(notes):
        s = int((i * (dur * 0.65) / len(notes)) * SR)
        pl, pr = synth_pluck(f, dur=0.75, amp=amp * (0.7 + 0.06 * i), pan=i / (len(notes) - 1))
        m = min(len(pl), n - s)
        if m > 0:
            l[s : s + m] += pl[:m]
            r[s : s + m] += pr[:m]
    return l, r


def simple_reverb(sig_l: np.ndarray, sig_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lush subtle stereo algorithmic reflection tail (multi-tap diffused delay)."""
    out_l = sig_l.copy()
    out_r = sig_r.copy()
    taps = [(0.053, 0.20), (0.117, 0.14), (0.193, 0.095), (0.289, 0.06), (0.419, 0.035)]
    for d_s, gain in taps:
        d = int(d_s * SR)
        if d < len(sig_l):
            out_l[d:] += sig_r[:-d] * gain
            out_r[d:] += sig_l[:-d] * gain
    return out_l, out_r


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "wsp_launch_soundtrack.wav"

    buf_l = np.zeros(N_SAMPLES, dtype=np.float64)
    buf_r = np.zeros(N_SAMPLES, dtype=np.float64)

    # 1. Lush harmonic pad foundation across all 9 acts
    for t0, t1, bass, freqs in CHORDS:
        # Build intensity gracefully from Act 1 -> Act 6/7 climax -> warm Act 9 outro
        mid = 0.5 * (t0 + t1)
        if mid < 9.0:
            energy = 0.78
        elif mid < 33.0:
            energy = 0.88
        elif mid < 60.0:
            energy = 0.96
        elif mid < 92.0:
            energy = 1.08
        else:
            energy = 0.82
        pl, pr = synth_pad_chord(t1 - t0, bass, freqs, energy=energy)
        add_stereo(buf_l, buf_r, t0, pl, pr)

    # 2. Subtle crisp 112-BPM tech pulse + minimalist arpeggio (from 9s to 100s)
    beat = 60.0 / 112.0  # ~0.5357s per beat
    arp_scale = [293.66, 349.23, 440.00, 523.25, 587.33, 659.25]  # D minor pentatonic/9th
    step_idx = 0
    t_cur = 9.0
    while t_cur < 99.5:
        # Soft heartbeat kick pulse on every 2nd beat (subtle, cinema-clean, never EDM!)
        if step_idx % 4 == 0:
            kn = int(SR * 0.22)
            kt = np.arange(kn) / SR
            kf = 78.0 * np.exp(-kt * 18.0) + 42.0
            k_sig = np.sin(2 * np.pi * np.cumsum(kf) / SR) * np.exp(-kt * 13.0) * 0.16
            add_stereo(buf_l, buf_r, t_cur, k_sig, k_sig)

        # Delicate glassy arpeggio pulse during discovery & climax acts
        if (t_cur >= 20.0 and t_cur < 99.0) and (step_idx % 2 == 0 or (60.0 <= t_cur <= 89.0)):
            note = arp_scale[(step_idx * 2 + (step_idx // 8)) % len(arp_scale)]
            if 76.0 <= t_cur < 89.0:
                note *= 1.0  # crisp mid-high register
            amp = 0.042 if t_cur < 60.0 else 0.056
            pan = 0.2 + 0.6 * ((step_idx % 5) / 4.0)
            pl, pr = synth_pluck(note, dur=0.45, amp=amp, pan=pan)
            add_stereo(buf_l, buf_r, t_cur, pl, pr)

        t_cur += beat * 0.5
        step_idx += 1

    # 3. Frame-accurate transition swells at every Act boundary
    for act_t in ACT_TIMES[1:]:
        wl, wr = synth_whoosh(dur=0.95, amp=0.09, rising=True)
        add_stereo(buf_l, buf_r, act_t - 0.55, wl, wr)

    # 4. Precision kinetic chimes synced to breakthrough reveals
    chime_events = [
        (1.8, 587.33, 0.07),   # Title lockup
        (26.5, 440.00, 0.065), # Greedy illusion collapses to zero
        (40.2, 880.00, 0.085), # Qwen3-8B L16 33.5x phase transition spike!
        (47.2, 523.25, 0.06),  # Invention 1: Virtual Bias b*
        (51.2, 587.33, 0.06),  # Invention 2: Oblique Surgery
        (55.2, 659.25, 0.065), # Invention 3: BA-WSC
        (71.2, 880.00, 0.09),  # 93,286x AWQ/GPTQ & 20.1x NF4 scoreboard lock!
        (78.5, 783.99, 0.075), # 5-model pooled N=1200 p=7.2e-7
        (83.2, 880.00, 0.08),  # Qwen3-8B strictly negative dPPL
        (92.0, 659.25, 0.065), # Llama-8B Q3_K_M Corollary 1 proof
        (101.2, 587.33, 0.08), # Final launch card chime
        (101.45, 880.00, 0.07),
    ]
    for ts, f, a in chime_events:
        cl, cr = synth_chime(freq=f, amp=a, dur=1.1)
        add_stereo(buf_l, buf_r, ts, cl, cr)

    # 5. Signature SwiGLU Permutation Matrix P glide (Act 6, 65.2s -> 68.0s!)
    gl, gr = synth_permutation_glide(dur=2.8, amp=0.075)
    add_stereo(buf_l, buf_r, 65.2, gl, gr)

    # 6. Diffuse stereo space + gentle fade in/out + warm soft-clip mastering
    buf_l, buf_r = simple_reverb(buf_l, buf_r)

    # Fade in first 1.2s, fade out last 3.2s smoothly
    fin = int(1.2 * SR)
    fout = int(3.2 * SR)
    buf_l[:fin] *= np.linspace(0.0, 1.0, fin) ** 1.5
    buf_r[:fin] *= np.linspace(0.0, 1.0, fin) ** 1.5
    buf_l[-fout:] *= np.linspace(1.0, 0.0, fout) ** 1.8
    buf_r[-fout:] *= np.linspace(1.0, 0.0, fout) ** 1.8

    # Soft-limit and normalize to -1.5 dBFS peak
    peak = max(np.max(np.abs(buf_l)), np.max(np.abs(buf_r)), 1e-6)
    target = 0.84
    buf_l = np.tanh((buf_l / peak) * 1.15) * (target / np.tanh(1.15))
    buf_r = np.tanh((buf_r / peak) * 1.15) * (target / np.tanh(1.15))

    stereo = np.stack([buf_l, buf_r], axis=1)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), SR, pcm16)
    print(f"[OK] Synthesized cinema soundtrack: {out_wav} ({DURATION:.1f}s, {SR}Hz stereo, {out_wav.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
