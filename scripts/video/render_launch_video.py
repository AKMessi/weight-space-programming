"""Render the voice-synced 1920x1080 Narrated Launch Video for Weight-Space Programming.

Reads exact spoken-beat timestamps, FPS & visual triggers from artifacts/video/narrated_timeline.json
and muxes the studio-mastered Kokoro-82M voiceover + sidechain-ducked stereo cinema score.

Modes:
  --mode keyframes : Render 10 inspection keyframes synced to narrated beats (~4s).
  --mode full      : Parallel 4-worker Chrome MJPEG + FFmpeg 1080p render + audio mux.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import time
from playwright.sync_api import sync_playwright


ROOT = pathlib.Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "scripts" / "video" / "launch_film.html"
OUT_DIR = ROOT / "artifacts" / "video"
TIMELINE_JSON = OUT_DIR / "narrated_timeline.json"
AUDIO_WAV = OUT_DIR / "wsp_narrated_master.wav"
FINAL_MP4 = OUT_DIR / "WSP_Launch_Video_Narrated_Kakad2026_1080p.mp4"


def find_ffmpeg() -> str:
    env_ff = os.environ.get("FFMPEG_BIN")
    if env_ff and pathlib.Path(env_ff).exists():
        return env_ff
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    raise RuntimeError("ffmpeg not found in PATH (or FFMPEG_BIN)")


def load_timeline() -> dict:
    if not TIMELINE_JSON.exists():
        raise FileNotFoundError(f"Missing {TIMELINE_JSON}. Run build_narrated_audio.py first.")
    return json.loads(TIMELINE_JSON.read_text(encoding="utf-8"))


def render_keyframes() -> None:
    tl = load_timeline()
    kf_dir = OUT_DIR / "keyframes_narrated"
    kf_dir.mkdir(parents=True, exist_ok=True)
    tr = tl["triggers"]
    acts = tl["acts"]
    samples = [
        ("n_act1_title",     tr["a1_scope"] + 2.5),
        ("n_act2_cliff",     tr["a2_cliff"] + 3.6),
        ("n_act3_stoch",     tr["a3_echo"] + 4.5),
        ("n_act4_l16",       tr["a4_l16"] + 2.2),
        ("n_act5_invs",      tr["a5_inv3"] + 2.5),
        ("n_act6_perm",      tr["a6_permute"] + 1.5),
        ("n_act6_8quants",   tr["a6_8quants"] + 8.5),
        ("n_act7_meta",      tr["a7_ood"] + 2.0),
        ("n_act8_honest",    tr["a8_honest"] + 2.0),
        ("n_act9_outro",     acts[8]["t0"] + 4.5),
    ]
    url = HTML_PATH.resolve().as_uri()
    t0 = time.perf_counter()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu-vsync"])
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        page.evaluate("(tl) => window.setTimeline(tl)", tl)
        for name, ts in samples:
            ts = min(ts, tl["total_duration"] - 0.5)
            page.evaluate("(t) => window.renderFrame(t)", ts)
            page.screenshot(path=str(kf_dir / f"{name}.png"), type="png")
        browser.close()
    print(f"[OK] Rendered {len(samples)} narrated inspection keyframes to {kf_dir} in {time.perf_counter()-t0:.2f}s")


def _render_chunk(args: tuple[int, int, int, int, str, str, str, dict]) -> str:
    chunk_idx, f_start, f_end, fps, html_uri, seg_path, ffmpeg_bin, tl = args
    ff_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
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
        page.evaluate("(tl) => window.setTimeline(tl)", tl)
        js_frame = "(t) => { window.renderFrame(t); return document.getElementById('stage').toDataURL('image/jpeg', 0.96).slice(23); }"
        for idx_local, f in enumerate(range(f_start, f_end), start=1):
            ts = f / float(fps)
            b64 = page.evaluate(js_frame, ts)
            proc.stdin.write(base64.b64decode(b64))
            if idx_local % 500 == 0 or idx_local == total:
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
    tl = load_timeline()
    if not AUDIO_WAV.exists():
        raise FileNotFoundError(f"Audio missing: {AUDIO_WAV}. Run build_narrated_audio.py first.")

    fps = int(tl["fps"])
    duration = float(tl["total_duration"])
    total_frames = int(tl["total_frames"])

    seg_dir = OUT_DIR / "segments_narrated"
    if seg_dir.exists():
        shutil.rmtree(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    html_uri = HTML_PATH.resolve().as_uri()
    chunk_size = (total_frames + workers - 1) // workers
    tasks = []
    for i in range(workers):
        f0 = i * chunk_size
        f1 = min(total_frames, (i + 1) * chunk_size)
        if f0 >= f1:
            break
        seg_mp4 = str(seg_dir / f"seg_{i:02d}.mp4")
        tasks.append((i, f0, f1, fps, html_uri, seg_mp4, ffmpeg_bin, tl))

    print(f"Rendering {total_frames} frames ({duration:.2f}s @ {fps}fps, 1920x1080) across {len(tasks)} parallel Chrome workers...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        futs = {ex.submit(_render_chunk, task): task[0] for task in tasks}
        done_segs: dict[int, str] = {}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            done_segs[idx] = fut.result()
            print(f"  [chunk {idx + 1}/{len(tasks)}] finished at {time.perf_counter() - t0:.1f}s", flush=True)

    concat_txt = seg_dir / "concat.txt"
    lines = [f"file '{done_segs[i].replace(chr(92), '/')}'" for i in sorted(done_segs)]
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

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
    print(f"\n[OK] NARRATED MASTER LAUNCH VIDEO COMPLETE: {FINAL_MP4}")
    print(f"     Size: {mb:.2f} MB | Resolution: 1920x1080 @ {fps}fps | Duration: {duration:.2f}s | Render time: {dt:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["keyframes", "full"], default="keyframes")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "keyframes":
        render_keyframes()
    else:
        render_full(args.workers)


if __name__ == "__main__":
    main()
