"""Render the 108-second 1920x1080 @ 60fps Weight-Space Programming launch video.

Modes:
  --mode keyframes : Render 12 inspection keyframes across all 9 acts (~3s).
  --mode full      : Parallel multi-worker Chrome + FFmpeg 1080p60 render + stereo audio mux.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import os
import pathlib
import shutil
import subprocess
import time
from playwright.sync_api import sync_playwright


ROOT = pathlib.Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "scripts" / "video" / "launch_film.html"
OUT_DIR = ROOT / "artifacts" / "video"
AUDIO_WAV = OUT_DIR / "wsp_launch_soundtrack.wav"
FINAL_MP4 = OUT_DIR / "WSP_Launch_Video_Kakad2026_1080p60.mp4"

FPS = 60
DURATION = 108.0
TOTAL_FRAMES = int(FPS * DURATION)  # 6,480 frames


def find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    raise RuntimeError("ffmpeg not found in PATH")


def render_keyframes() -> None:
    kf_dir = OUT_DIR / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    # Representative moments across ALL 9 acts (including multi-phase transitions in Acts 3 & 6)
    samples = [
        ("act1_title",        5.5),
        ("act2_cliff",       17.2),
        ("act3a_greedy",     24.8),
        ("act3b_stochastic", 30.8),
        ("act4_anatomy",     42.5),
        ("act5_inventions",  57.5),
        ("act6a_scattered",  63.2),
        ("act6b_permute",    66.8),
        ("act6c_8quants",    73.8),
        ("act7_meta",        85.5),
        ("act8_lowbit",      97.5),
        ("act9_outro",      105.0),
    ]
    url = HTML_PATH.resolve().as_uri()
    t0 = time.perf_counter()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu-vsync"])
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        for name, ts in samples:
            page.evaluate("(t) => window.renderFrame(t)", ts)
            out_png = kf_dir / f"{name}.png"
            page.screenshot(path=str(out_png), type="png")
        browser.close()
    dt = time.perf_counter() - t0
    print(f"[OK] Rendered {len(samples)} inspection keyframes to {kf_dir} in {dt:.2f}s ({dt/len(samples)*1000:.0f} ms/frame)")


def _render_chunk(args: tuple[int, int, int, str, str, str]) -> str:
    chunk_idx, f_start, f_end, html_uri, seg_path, ffmpeg_bin = args
    ff_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-r", str(FPS),
        seg_path,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    total = f_end - f_start
    t0 = time.perf_counter()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--disable-gpu-vsync", "--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(html_uri, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        js_frame = "(t) => { window.renderFrame(t); return document.getElementById('stage').toDataURL('image/jpeg', 0.96).slice(23); }"
        for idx_local, f in enumerate(range(f_start, f_end), start=1):
            ts = f / float(FPS)
            b64 = page.evaluate(js_frame, ts)
            proc.stdin.write(base64.b64decode(b64))
            if idx_local % 400 == 0 or idx_local == total:
                el = time.perf_counter() - t0
                print(f"    [w{chunk_idx}] {idx_local}/{total} frames ({idx_local / max(el, 1e-3):.1f} fps)", flush=True)
        browser.close()

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg chunk {chunk_idx} exited with code {rc}")
    return seg_path


def render_full(workers: int) -> None:
    ffmpeg_bin = find_ffmpeg()
    if not AUDIO_WAV.exists():
        raise FileNotFoundError(f"Audio missing: {AUDIO_WAV}. Run render_audio.py first.")

    seg_dir = OUT_DIR / "segments"
    if seg_dir.exists():
        shutil.rmtree(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    html_uri = HTML_PATH.resolve().as_uri()
    chunk_size = (TOTAL_FRAMES + workers - 1) // workers
    tasks = []
    for i in range(workers):
        f0 = i * chunk_size
        f1 = min(TOTAL_FRAMES, (i + 1) * chunk_size)
        if f0 >= f1:
            break
        seg_mp4 = str(seg_dir / f"seg_{i:02d}.mp4")
        tasks.append((i, f0, f1, html_uri, seg_mp4, ffmpeg_bin))

    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION:.1f}s @ {FPS}fps, 1920x1080) across {len(tasks)} parallel Chrome workers...")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        futs = {ex.submit(_render_chunk, task): task[0] for task in tasks}
        done_segs: dict[int, str] = {}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            done_segs[idx] = fut.result()
            print(f"  [chunk {idx + 1}/{len(tasks)}] finished at {time.perf_counter() - t0:.1f}s")

    # Write concat manifest in exact chunk order
    concat_txt = seg_dir / "concat.txt"
    lines = []
    for i in sorted(done_segs):
        p_posix = done_segs[i].replace("\\", "/")
        lines.append(f"file '{p_posix}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Concat video segments + mux 48kHz stereo soundtrack into final web-ready faststart MP4
    mux_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_txt),
        "-i", str(AUDIO_WAV),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "256k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(FINAL_MP4),
    ]
    subprocess.run(mux_cmd, check=True)
    shutil.rmtree(seg_dir, ignore_errors=True)
    dt = time.perf_counter() - t0
    mb = FINAL_MP4.stat().st_size / 1e6
    print(f"\n[OK] MASTER LAUNCH VIDEO COMPLETE: {FINAL_MP4}")
    print(f"     Size: {mb:.2f} MB | Resolution: 1920x1080 @ {FPS}fps | Duration: {DURATION:.1f}s | Render time: {dt:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["keyframes", "full"], default="keyframes")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "keyframes":
        render_keyframes()
    else:
        render_full(args.workers)


if __name__ == "__main__":
    main()
