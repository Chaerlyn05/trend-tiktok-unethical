"""Nocturne Corridor v2 — Beat-Locked 3D Curved Flower Tunnel Visualizer.

Engineered for 'Unethical' (Faouzia), portrait 720x1280 @ 120 FPS (default),
55 seconds synced to the first 55s of the local MP3 with a 2-second fade out.
The original MP3 file is never modified.

Features:
    - Sub-bass + STFT spectral flux beat locking & automatic drop detection
    - Spectral centroid pitch/brightness-reactive color grading
    - Clean solo hero intro -> blooms on first bass hit -> tension -> main drop
    - 3D curved flower tunnel (680+ small, medium, and giant luminous blooms)
    - 3D beat shockwave rings, flying glowing petals, warp star streaks
    - Bottom syntax-highlighted live source code finishing at 100%

Usage:
    python garden_unethical.py                 # Play hasil.mp4 if exists, else render & play
    python garden_unethical.py --render        # Force re-render hasil.mp4 and play
    python garden_unethical.py --fps 60        # Render at custom FPS (default: 120)
    python garden_unethical.py --preview       # Render sample PNG frames into ./previews/
    python garden_unethical.py --no-play       # Render without opening the player window
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WIDTH = 720
HEIGHT = 1280
GARDEN_H = 832              # Top ~65% for 3D curved flower tunnel
CODE_H = HEIGHT - GARDEN_H  # Bottom ~35% for scrolling source code
DEFAULT_FPS = 120
DURATION = 55.0
FADE_OUT_SEC = 2.0
SAMPLE_RATE = 22050
AUDIO_SR = 44100
OUTPUT_MP4 = "hasil.mp4"
SEED = 20261226

NEAR_Z = 0.68
FAR_Z = 56.0
BASE_FOV = 640.0


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float, overshoot: float = 1.15) -> float:
    x = max(0.0, min(1.0, x))
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + overshoot * ((x - 1.0) ** 2)


def find_mp3(folder: str) -> str:
    """Auto-detect the first .mp3 file inside the project folder."""
    matches = sorted(glob.glob(os.path.join(folder, "*.mp3")))
    if not matches:
        raise FileNotFoundError(f"Tidak ditemukan file .mp3 di folder: {folder}")
    return matches[0]


def find_mono_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Pick a crisp monospace font available on Windows or fallback."""
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    candidates = (
        ["CascadiaMono.ttf", "consolab.ttf", "consola.ttf", "courbd.ttf"]
        if bold
        else ["CascadiaMono.ttf", "CascadiaCode.ttf", "consola.ttf", "cour.ttf"]
    )
    for name in candidates:
        path = os.path.join(win_fonts, name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Curved 3D tunnel centerline
# ---------------------------------------------------------------------------


def tunnel_center(z: float) -> Tuple[float, float]:
    """Organic S-curve tunnel centerline."""
    cx = 1.85 * math.sin(z * 0.086) + 0.78 * math.sin(z * 0.037 + 1.2)
    cy = 0.58 * math.cos(z * 0.069 + 0.4) + 0.30 * math.sin(z * 0.031)
    return cx, cy


def tunnel_slope(z: float) -> Tuple[float, float]:
    """Derivative of centerline for natural camera banking."""
    dx = 1.85 * 0.086 * math.cos(z * 0.086) + 0.78 * 0.037 * math.cos(z * 0.037 + 1.2)
    dy = -0.58 * 0.069 * math.sin(z * 0.069 + 0.4) + 0.30 * 0.031 * math.cos(z * 0.031)
    return dx, dy


# ---------------------------------------------------------------------------
# Audio trimming & Beat-Locked reactive analysis (FPS-independent)
# ---------------------------------------------------------------------------


@dataclass
class AudioFeatures:
    fps: int
    total_frames: int
    rms: np.ndarray          # Overall loudness [0..1]
    low: np.ndarray          # Sub-bass / kick [0..1]
    mid: np.ndarray          # Vocals / harmony [0..1]
    high: np.ndarray         # Percussion / shimmer [0..1]
    brightness: np.ndarray   # Normalized spectral centroid [0=dark .. 1=bright/high notes]
    beat_pulse: np.ndarray   # Strong kick-locked decaying pulse [0..1]
    impact_flash: np.ndarray # Brief flash on major drops / hits [0..1]
    drama: np.ndarray        # Slow dramatic / climax envelope [0..1]
    spectrum: np.ndarray     # (total_frames, 48) bar heights [0..1]
    cam_z: np.ndarray        # Cumulative tunnel position per frame
    cam_speed: np.ndarray    # Current forward velocity (units/s)
    beat_times: np.ndarray   # All detected beat timestamps
    ring_events: np.ndarray  # (M, 2) [time_s, strength] for 3D shockwave rings
    intro_hit_t: float       # First strong bass hit in intro (solo hero bloom trigger)
    main_drop_t: float       # Biggest sub-bass jump (tension -> main drop burst)
    drop_times: np.ndarray   # Major sub-bass impact timestamps
    bpm: float


def _norm_pct(arr: np.ndarray, lo_p: float = 8.0, hi_p: float = 96.0) -> np.ndarray:
    lo = float(np.percentile(arr, lo_p))
    hi = float(np.percentile(arr, hi_p))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _smooth_time(arr: np.ndarray, dt: float, attack_s: float, release_s: float) -> np.ndarray:
    """FPS-independent attack/release exponential smoother."""
    ka = 1.0 - math.exp(-dt / max(attack_s, 1e-4))
    kr = 1.0 - math.exp(-dt / max(release_s, 1e-4))
    out = np.empty_like(arr, dtype=np.float32)
    cur = float(arr[0])
    for i in range(len(arr)):
        v = float(arr[i])
        cur += (v - cur) * (ka if v > cur else kr)
        out[i] = cur
    return out


def trim_audio_to_wav(ffmpeg_exe: str, mp3_path: str, out_wav: str) -> None:
    """Trim first 55s with a 2s fade out (original MP3 untouched)."""
    fade_start = DURATION - FADE_OUT_SEC
    cmd = [
        ffmpeg_exe, "-y", "-v", "error",
        "-i", mp3_path,
        "-t", f"{DURATION:.3f}",
        "-af", f"afade=t=out:st={fade_start:.3f}:d={FADE_OUT_SEC:.3f}",
        "-ar", str(AUDIO_SR),
        "-ac", "2",
        "-c:a", "pcm_s16le",
        out_wav,
    ]
    subprocess.run(cmd, check=True)


def analyze_audio(ffmpeg_exe: str, mp3_path: str, fps: int) -> AudioFeatures:
    """Extract tightly beat-locked envelopes, drops, and pitch-brightness."""
    total_frames = int(round(DURATION * fps))
    dt = 1.0 / float(fps)

    cmd = [
        ffmpeg_exe, "-v", "error",
        "-i", mp3_path,
        "-t", f"{DURATION:.3f}",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype=np.float32)
    target_len = int(round(DURATION * SAMPLE_RATE))
    y = np.pad(y, (0, target_len - len(y))) if len(y) < target_len else y[:target_len]

    # Frequency bands (tight kick 35-130Hz for crisp beat locking)
    y_low = sosfiltfilt(butter(4, [35, 130], btype="band", fs=SAMPLE_RATE, output="sos"), y)
    y_mid = sosfiltfilt(butter(4, [300, 3200], btype="band", fs=SAMPLE_RATE, output="sos"), y)
    y_hi = sosfiltfilt(butter(4, [3800, 9500], btype="band", fs=SAMPLE_RATE, output="sos"), y)

    rms_raw = np.zeros(total_frames, dtype=np.float32)
    low_raw = np.zeros(total_frames, dtype=np.float32)
    mid_raw = np.zeros(total_frames, dtype=np.float32)
    hi_raw = np.zeros(total_frames, dtype=np.float32)
    cent_raw = np.zeros(total_frames, dtype=np.float32)

    n_fft = 2048
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    n_bars = 48
    edges = np.geomspace(42.0, 9200.0, n_bars + 1)
    slices = []
    for b in range(n_bars):
        idx = np.where((freqs >= edges[b]) & (freqs < edges[b + 1]))[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(freqs - edges[b])))])
        slices.append(idx)
    spec_raw = np.zeros((total_frames, n_bars), dtype=np.float32)

    half_win = SAMPLE_RATE // 60
    for i in range(total_frames):
        c = int(round((i + 0.5) * SAMPLE_RATE / fps))
        s = max(0, c - half_win)
        e = min(len(y), c + half_win)
        if e > s:
            rms_raw[i] = math.sqrt(float(np.mean(y[s:e] ** 2)) + 1e-12)
            low_raw[i] = math.sqrt(float(np.mean(y_low[s:e] ** 2)) + 1e-12)
            mid_raw[i] = math.sqrt(float(np.mean(y_mid[s:e] ** 2)) + 1e-12)
            hi_raw[i] = math.sqrt(float(np.mean(y_hi[s:e] ** 2)) + 1e-12)
        w0 = max(0, c - n_fft // 2)
        seg = y[w0:w0 + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * win))
        cent_raw[i] = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-8))
        for b, idx in enumerate(slices):
            spec_raw[i, b] = float(np.mean(mag[idx]))

    rms_n = _smooth_time(_norm_pct(rms_raw, 8, 97), dt, 0.040, 0.17)
    low_n = _smooth_time(_norm_pct(low_raw, 10, 96), dt, 0.022, 0.14)
    mid_n = _smooth_time(_norm_pct(mid_raw, 10, 96), dt, 0.050, 0.20)
    hi_n = _smooth_time(_norm_pct(hi_raw, 12, 95), dt, 0.030, 0.13)
    bright_n = _smooth_time(_norm_pct(cent_raw, 12, 90), dt, 0.28, 0.45)

    spectrum = np.zeros_like(spec_raw)
    for b in range(n_bars):
        col = np.log1p(spec_raw[:, b] * 4.5)
        spectrum[:, b] = _smooth_time(_norm_pct(col, 15, 98), dt, 0.038, 0.15)

    # Detect exact sub-bass jumps (drops & major hits) on 0.5s grid
    step_half = SAMPLE_RATE // 2
    n_bins = int(DURATION * 2)
    low_bins = np.array([
        math.sqrt(float(np.mean(y_low[i * step_half:(i + 1) * step_half] ** 2)) + 1e-12)
        for i in range(n_bins)
    ], dtype=np.float32)
    jump_bins = np.diff(low_bins, prepend=low_bins[0])

    # Intro hit (first strong jump between 2.0s and 8.5s)
    intro_sl = jump_bins[4:17]
    intro_hit_t = float((4 + int(np.argmax(intro_sl))) * 0.5) if len(intro_sl) else 4.0

    # Main drop (strongest sub-bass jump between 10.0s and 24.0s)
    main_sl = jump_bins[20:48]
    main_drop_t = float((20 + int(np.argmax(main_sl))) * 0.5) if len(main_sl) else 14.5

    # All significant drop/impact moments (spaced >= 2.0s apart)
    drop_list: List[float] = []
    for idx_b in np.argsort(jump_bins)[::-1]:
        tb = float(idx_b * 0.5)
        if tb < 1.5 or tb > 53.0 or jump_bins[idx_b] < 0.018:
            continue
        if all(abs(tb - ex) >= 2.0 for ex in drop_list):
            drop_list.append(tb)
        if len(drop_list) >= 8:
            break
    drop_times = np.array(sorted(drop_list), dtype=np.float32)

    # Beat-grid phase-locked tracker (finds true constant tempo + phase)
    fps_o = 100
    hop_o = SAMPLE_RATE // fps_o
    n_o = int(round(DURATION * fps_o))

    def _onset_band(sig: np.ndarray) -> np.ndarray:
        e = np.array([
            math.sqrt(float(np.mean(sig[i * hop_o:(i + 1) * hop_o] ** 2)) + 1e-12)
            for i in range(n_o)
        ], dtype=np.float32)
        d = np.maximum(0.0, np.diff(e, prepend=e[0]))
        return d / (float(np.percentile(d, 98)) + 1e-8)

    onset_o = np.clip(
        0.58 * _onset_band(y_low) + 0.27 * _onset_band(y_mid) + 0.15 * _onset_band(y_hi),
        0.0, 2.0,
    )
    t_grid = np.arange(n_o, dtype=np.float32) / fps_o
    weight_o = np.where(t_grid >= 14.0, 1.0, 0.35).astype(np.float32)

    best_score, bpm, phase0 = -1.0, 134.75, 0.315
    for cand_bpm in np.arange(118.0, 152.0, 0.25):
        period = 60.0 / float(cand_bpm)
        for ph in np.linspace(0.0, period, 24, endpoint=False):
            bt = np.arange(float(ph), DURATION - 0.5, period)
            bidx = np.clip(np.round(bt * fps_o).astype(np.int32), 0, n_o - 1)
            sc = 0.0
            for off, w in ((-2, 0.35), (-1, 0.70), (0, 1.0), (1, 0.70), (2, 0.35)):
                ii = np.clip(bidx + off, 0, n_o - 1)
                sc += float(np.sum(onset_o[ii] * weight_o[ii])) * w
            sc /= max(1, len(bt))
            if sc > best_score:
                best_score, bpm, phase0 = sc, float(cand_bpm), float(ph)

    beat_period = 60.0 / bpm
    beat_times = np.arange(phase0, DURATION - 0.4, beat_period, dtype=np.float32)

    # Energy-weighted pulse strictly on the locked beat grid (no missing beats!)
    peak_pulse = np.zeros(total_frames, dtype=np.float32)
    pulse_span = int(round(0.42 * fps))
    tau = 0.115
    for bi, bt in enumerate(beat_times):
        pk = int(round(float(bt) * fps))
        if pk >= total_frames:
            continue
        loc_low = float(low_n[min(total_frames - 1, pk)])
        loc_hi = float(hi_n[min(total_frames - 1, pk)])
        is_down = 1.0 if (bi % 2 == 0) else 0.76
        strength = float(min(1.0, (0.30 + 0.78 * loc_low + 0.16 * loc_hi) * is_down))
        for k in range(pulse_span):
            idx = pk + k
            if idx >= total_frames:
                break
            val = strength * math.exp(-(k * dt) / tau)
            if val > peak_pulse[idx]:
                peak_pulse[idx] = val

    # Tight kick-locked pulse blending locked grid hits with continuous sub-bass
    beat_pulse = np.clip(0.62 * peak_pulse + 0.48 * (low_n ** 1.25), 0.0, 1.0).astype(np.float32)

    # Align main drop exactly to the nearest locked beat near the strongest sub-bass jump
    nearest_md = int(np.argmin(np.abs(beat_times - main_drop_t)))
    main_drop_t = float(beat_times[nearest_md])

    # Double-rim 3D shockwave rings locked to downbeats & major drops
    impact_flash = np.zeros(total_frames, dtype=np.float32)
    ring_list: List[Tuple[float, float]] = []
    for bi, bt in enumerate(beat_times):
        t_b = float(bt)
        if t_b < 3.8 or t_b > 53.2:
            continue
        pk = min(total_frames - 1, int(round(t_b * fps)))
        loc_low = float(low_n[pk])
        if (bi % 2 == 0 and loc_low >= 0.48) or loc_low >= 0.78:
            ring_list.append((t_b, float(0.68 + 0.42 * loc_low)))

    for dt_hit in drop_times:
        snapped = float(beat_times[int(np.argmin(np.abs(beat_times - float(dt_hit))))])
        is_main = abs(snapped - main_drop_t) < 0.28
        ring_list.append((snapped, 1.50 if is_main else 1.24))
        pk = int(round(snapped * fps))
        span = int(round((0.60 if is_main else 0.36) * fps))
        # Refined ruby-gold impact strength (punchy yet cinematic, never harsh)
        amp = 0.76 if is_main else 0.44
        for k in range(span):
            idx = pk + k
            if idx >= total_frames:
                break
            val = amp * math.exp(-(k * dt) / (0.20 if is_main else 0.13))
            if val > impact_flash[idx]:
                impact_flash[idx] = val

    ring_list.sort(key=lambda x: x[0])
    merged_rings: List[Tuple[float, float]] = []
    for rt, rs in ring_list:
        if merged_rings and abs(rt - merged_rings[-1][0]) < 0.38:
            if rs > merged_rings[-1][1]:
                merged_rings[-1] = (rt, rs)
        else:
            merged_rings.append((rt, rs))
    ring_events = (
        np.array(merged_rings, dtype=np.float32)
        if merged_rings else np.zeros((0, 2), dtype=np.float32)
    )

    # Dynamic phrase curve (1.1s smoothing so pauses at 34s, 44s, 51s truly breathe!)
    drama_raw = 0.56 * low_n + 0.24 * mid_n + 0.20 * hi_n
    ker_w = max(5, int(round(fps * 1.1)))
    ker = np.hanning(ker_w)
    ker /= np.sum(ker)
    drama = _norm_pct(np.convolve(drama_raw, ker, mode="same").astype(np.float32), 6, 97)

    # High-contrast tunnel velocity that visibly breathes with song phrases
    cam_speed = np.zeros(total_frames, dtype=np.float32)
    cam_z = np.zeros(total_frames, dtype=np.float32)
    z_acc = 0.0
    for i in range(total_frames):
        t = i * dt
        d_c = float(drama[i]) ** 1.40
        if t < intro_hit_t + 0.6:
            # Calm hypnotic approach so the solo hero blooms dead-center at ~4.0-4.6s
            base_v = 1.9 + 0.8 * (t / max(intro_hit_t + 0.6, 1.0))
        elif t < main_drop_t - 0.62:
            p = (t - (intro_hit_t + 0.6)) / max(0.5, (main_drop_t - 0.62 - (intro_hit_t + 0.6)))
            base_v = 3.2 + 5.8 * ease_out_cubic(p)
        elif t < main_drop_t:
            p = (t - (main_drop_t - 0.62)) / 0.62
            base_v = 9.0 - 5.2 * p
        elif t < 53.0:
            # Wide dynamic swing: slows on vocal breaths (~9.2), blazes on climax (~21.5)!
            base_v = 7.4 + 11.4 * d_c
        else:
            base_v = 8.4 * max(0.16, 1.0 - (t - 53.0) / 2.0)

        surge = (
            (4.8 * float(beat_pulse[i]) + 4.4 * float(impact_flash[i]))
            * (0.28 + 0.72 * float(drama[i]))
        )
        if t < intro_hit_t - 0.1:
            surge *= 0.20
        v = max(1.4, base_v + surge)
        cam_speed[i] = v
        cam_z[i] = z_acc
        z_acc += v * dt

    return AudioFeatures(
        fps=fps,
        total_frames=total_frames,
        rms=rms_n,
        low=low_n,
        mid=mid_n,
        high=hi_n,
        brightness=bright_n,
        beat_pulse=beat_pulse,
        impact_flash=impact_flash,
        drama=drama,
        spectrum=spectrum,
        cam_z=cam_z,
        cam_speed=cam_speed,
        beat_times=beat_times,
        ring_events=ring_events,
        intro_hit_t=intro_hit_t,
        main_drop_t=main_drop_t,
        drop_times=drop_times,
        bpm=bpm,
    )


# ---------------------------------------------------------------------------
# Fast additive rasterizer & procedural 3D point-cloud flowers
# ---------------------------------------------------------------------------


def scatter_add_fast(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> None:
    """Ultra-fast nearest-pixel additive scatter via flat bincount."""
    h, w, _ = canvas.shape
    xi = np.rint(xs).astype(np.int32)
    yi = np.rint(ys).astype(np.int32)
    m = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if not np.any(m):
        return
    idx = yi[m] * w + xi[m]
    cm = rgb[m]
    am = alpha[m]
    flat_size = h * w
    for ch in range(3):
        vals = np.bincount(idx, weights=cm[:, ch] * am, minlength=flat_size)
        canvas[:, :, ch] += vals.reshape(h, w)


def _lerp_color(
    c0: Tuple[float, float, float],
    c1: Tuple[float, float, float],
    t: np.ndarray,
) -> np.ndarray:
    tt = np.clip(t, 0.0, 1.0)[:, None]
    a = np.asarray(c0, dtype=np.float32)[None, :]
    b = np.asarray(c1, dtype=np.float32)[None, :]
    return a * (1.0 - tt) + b * tt


@dataclass
class FlowerPrototype:
    closed_xyz: np.ndarray
    open_xyz: np.ndarray
    rgb: np.ndarray
    alpha: np.ndarray
    is_core: np.ndarray


def _build_prototype(kind: str, seed_offset: int) -> FlowerPrototype:
    """Build a crisp unit-radius 3D flower head prototype."""
    rng = np.random.default_rng(SEED + seed_offset)
    palettes = {
        "crimson_lily":  ((0.46, 0.02, 0.14), (1.00, 0.09, 0.34), (1.00, 0.58, 0.72), (1.00, 0.90, 0.60)),
        "velvet_rose":   ((0.36, 0.02, 0.16), (0.94, 0.08, 0.42), (1.00, 0.54, 0.78), (1.00, 0.86, 0.92)),
        "violet_cosmos": ((0.24, 0.04, 0.52), (0.68, 0.24, 1.00), (0.92, 0.72, 1.00), (1.00, 0.88, 0.50)),
        "moon_orchid":   ((0.05, 0.24, 0.60), (0.18, 0.84, 1.00), (0.86, 0.98, 1.00), (1.00, 0.66, 0.92)),
        "ember_poppy":   ((0.58, 0.05, 0.12), (1.00, 0.34, 0.20), (1.00, 0.78, 0.38), (1.00, 0.95, 0.66)),
    }
    c_deep, c_mid, c_tip, c_core = palettes[kind]
    c_pts: List[np.ndarray] = []
    o_pts: List[np.ndarray] = []
    rgb_l: List[np.ndarray] = []
    alp_l: List[np.ndarray] = []
    core_l: List[np.ndarray] = []

    def add(cx, cy, cz, ox, oy, oz, col, alp, is_c):
        c_pts.append(np.stack([cx, cy, cz], axis=1).astype(np.float32))
        o_pts.append(np.stack([ox, oy, oz], axis=1).astype(np.float32))
        rgb_l.append(col.astype(np.float32))
        alp_l.append(alp.astype(np.float32))
        core_l.append(np.full(len(cx), is_c, dtype=bool))

    if kind == "crimson_lily":
        for p in range(6):
            ang = 2.0 * math.pi * p / 6.0
            u = np.repeat(np.linspace(0.06, 1.0, 26), 7)
            v = np.tile(np.linspace(-1.0, 1.0, 7), 26)
            edge = np.abs(v)
            w = np.maximum(0.0, np.sin(u * math.pi)) ** 0.75 * (1.0 - 0.30 * u) * 0.26
            twist = 0.20 * np.sin(u * math.pi * 1.3) * (1.0 if p % 2 == 0 else -1.0)
            r = u * 1.08
            ox = r * np.cos(ang + twist) - v * w * np.sin(ang + twist)
            oy = r * np.sin(ang + twist) + v * w * np.cos(ang + twist)
            oz = -0.28 * np.sin(u * math.pi * 0.9) + 0.16 * (u ** 2.1)
            col = _lerp_color(c_deep, c_mid, u)
            col = col * (1.0 - 0.50 * (edge[:, None] ** 2)) + np.asarray(c_tip)[None, :] * (0.50 * (edge[:, None] ** 2))
            alp = 0.28 + 0.65 * (edge ** 1.6) + 0.24 * (u > 0.80) + 0.20 * (np.abs(v) < 0.10)
            add(ox * 0.22, oy * 0.22, -0.62 * u + 0.08, ox, oy, oz, col, alp, False)

        for s in range(6):
            ang = 2.0 * math.pi * s / 6.0 + 0.25
            u = np.linspace(0.0, 1.0, 18, dtype=np.float32)
            ox = u * 0.86 * np.cos(ang)
            oy = u * 0.86 * np.sin(ang)
            oz = -0.45 * np.sin(u * math.pi * 0.85)
            add(ox * 0.15, oy * 0.15, -0.5 * u, ox, oy, oz, _lerp_color(c_mid, c_core, u), 0.30 + 0.45 * u, True)
            tx, ty, tz = ox[-1] + rng.normal(0.0, 0.025, 10), oy[-1] + rng.normal(0.0, 0.025, 10), oz[-1] + rng.normal(0.0, 0.025, 10)
            add(tx * 0.15, ty * 0.15, np.full(10, -0.52), tx, ty, tz,
                np.tile(np.asarray(c_core), (10, 1)), np.full(10, 0.72), True)

    elif kind == "velvet_rose":
        golden = 2.3999632297
        for p in range(16):
            frac = p / 15.0
            ang = p * golden
            layer_r = 0.18 + 0.84 * (frac ** 0.92)
            arc = 1.48 + 0.42 * (1.0 - frac)
            u = np.repeat(np.linspace(0.34, 1.0, 7), 14)
            v = np.tile(np.linspace(-1.0, 1.0, 14), 7)
            theta = ang + v * arc * 0.55
            rad = layer_r * u * (1.0 - 0.18 * (v ** 2))
            ox, oy = rad * np.cos(theta), rad * np.sin(theta)
            oz = -0.34 * (1.0 - frac) + 0.12 * (u ** 2) * frac
            edge = (u > 0.88).astype(np.float32)
            col = _lerp_color(c_deep, c_mid, np.full_like(u, 0.62 * frac + 0.38 * u))
            col = col * (1.0 - 0.52 * edge[:, None]) + np.asarray(c_tip)[None, :] * (0.52 * edge[:, None])
            alp = 0.24 + 0.56 * edge + 0.16 * (1.0 - np.abs(v))
            add(ox * 0.28, oy * 0.28, oz - 0.36 * u, ox, oy, oz, col, alp, frac < 0.32)

        rr = np.sqrt(rng.uniform(0.0, 1.0, 55)) * 0.18
        aa = rng.uniform(0.0, 2.0 * math.pi, 55)
        ox, oy, oz = rr * np.cos(aa), rr * np.sin(aa), np.full(55, -0.22)
        add(ox * 0.3, oy * 0.3, oz - 0.28, ox, oy, oz,
            np.tile(np.asarray(c_core), (55, 1)), np.full(55, 0.48), True)

    elif kind == "violet_cosmos":
        for p in range(8):
            ang = 2.0 * math.pi * p / 8.0
            u = np.repeat(np.linspace(0.16, 1.0, 18), 9)
            v = np.tile(np.linspace(-1.0, 1.0, 9), 18)
            notch = 1.0 - 0.07 * np.cos(v * math.pi * 2.0) * (u ** 3)
            w = np.maximum(0.0, np.sin(u * math.pi * 0.92)) ** 0.72 * 0.31 * notch
            r = u * notch
            ox = r * np.cos(ang) - v * w * np.sin(ang)
            oy = r * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.14 * np.sin(u * math.pi)
            edge = np.abs(v)
            col = _lerp_color(c_deep, c_mid, u ** 0.82)
            col = col * (1.0 - 0.46 * (edge[:, None] ** 2)) + np.asarray(c_tip)[None, :] * (0.46 * (edge[:, None] ** 2))
            alp = 0.22 + 0.56 * (edge ** 1.5) + 0.26 * (u > 0.85)
            add(ox * 0.20, oy * 0.20, -0.58 * u, ox, oy, oz, col, alp, False)

        idx = np.arange(72, dtype=np.float32)
        rr = np.sqrt((idx + 0.5) / 72.0) * 0.22
        aa = idx * 2.3999632
        ox, oy, oz = rr * np.cos(aa), rr * np.sin(aa), -0.06 * (1.0 - rr / 0.22)
        add(ox * 0.3, oy * 0.3, oz - 0.24, ox, oy, oz,
            _lerp_color((0.95, 0.58, 0.20), c_core, rr / 0.22), np.full(72, 0.58), True)

    elif kind == "moon_orchid":
        for ang, rm, wm in [(0.0, 1.0, 0.34), (2.094, 0.96, 0.32), (4.188, 0.96, 0.32), (1.047, 0.88, 0.48), (5.236, 0.88, 0.48)]:
            u = np.repeat(np.linspace(0.14, 1.0, 20), 9)
            v = np.tile(np.linspace(-1.0, 1.0, 9), 20)
            w = np.maximum(0.0, np.sin(u * math.pi)) ** 0.78 * wm
            r = u * rm
            ox = r * np.cos(ang) - v * w * np.sin(ang)
            oy = r * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.18 * np.sin(u * math.pi * 0.85)
            edge = np.abs(v)
            col = _lerp_color(c_deep, c_mid, u ** 0.76)
            col = col * (1.0 - 0.54 * (edge[:, None] ** 1.7)) + np.asarray(c_tip)[None, :] * (0.54 * (edge[:, None] ** 1.7))
            alp = 0.24 + 0.58 * (edge ** 1.45) + 0.26 * (u > 0.86)
            add(ox * 0.20, oy * 0.20, -0.56 * u, ox, oy, oz, col, alp, False)

        u = rng.uniform(0.0, 1.0, 60)
        a = rng.uniform(0.0, 2.0 * math.pi, 60)
        ox, oy, oz = np.cos(a) * np.sqrt(u) * 0.22, np.sin(a) * np.sqrt(u) * 0.26 + 0.10, -0.10 * (1.0 - u)
        add(ox * 0.25, oy * 0.25, oz - 0.24, ox, oy, oz,
            _lerp_color((0.68, 0.18, 0.78), c_core, u), np.full(60, 0.54), True)

    else:  # ember_poppy
        for p in range(5):
            ang = 2.0 * math.pi * p / 5.0
            u = np.repeat(np.linspace(0.14, 1.0, 18), 9)
            v = np.tile(np.linspace(-1.0, 1.0, 9), 18)
            ruffle = 1.0 + 0.08 * np.sin(v * math.pi * 3.0) * u
            w = np.maximum(0.0, np.sin(u * math.pi * 0.88)) ** 0.65 * 0.45 * ruffle
            r = u * ruffle
            ox = r * np.cos(ang) - v * w * np.sin(ang)
            oy = r * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.26 * (u ** 1.6)
            edge = np.abs(v)
            col = _lerp_color(c_deep, c_mid, u ** 0.82)
            col = col * (1.0 - 0.52 * (u[:, None] ** 3)) + np.asarray(c_tip)[None, :] * (0.52 * (u[:, None] ** 3))
            alp = 0.24 + 0.52 * (edge ** 1.4) + 0.34 * (u > 0.84)
            add(ox * 0.20, oy * 0.20, -0.58 * u, ox, oy, oz, col, alp, False)

        ang = np.linspace(0.0, 2.0 * math.pi, 66, endpoint=False)
        rr = 0.13 + 0.12 * rng.uniform(0.0, 1.0, 66)
        ox, oy, oz = rr * np.cos(ang), rr * np.sin(ang), np.full(66, -0.10)
        add(ox * 0.2, oy * 0.2, oz - 0.25, ox, oy, oz,
            _lerp_color((1.0, 0.46, 0.16), c_core, rng.uniform(0.0, 1.0, 66)),
            np.full(66, 0.62), True)

    return FlowerPrototype(
        closed_xyz=np.concatenate(c_pts, axis=0),
        open_xyz=np.concatenate(o_pts, axis=0),
        rgb=np.concatenate(rgb_l, axis=0),
        alpha=np.concatenate(alp_l, axis=0),
        is_core=np.concatenate(core_l, axis=0),
    )


@dataclass
class TunnelFlower:
    kind: str
    z: float
    wx: float
    wy: float
    radius: float
    basis: np.ndarray
    sway_amp: float
    sway_freq: float
    sway_phase: float
    is_hero: bool
    stem_xyz: np.ndarray
    stem_rgb: np.ndarray
    stem_alpha: np.ndarray


def _orient_basis(forward: np.ndarray, roll: float) -> np.ndarray:
    fwd = forward / (np.linalg.norm(forward) + 1e-8)
    up_ref = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(fwd, up_ref))) > 0.92:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = np.cross(up_ref, fwd)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(fwd, right)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.stack([right * cr + up * sr, -right * sr + up * cr, fwd], axis=1).astype(np.float32)


def build_tunnel_flowers(features: AudioFeatures) -> Tuple[Dict[str, FlowerPrototype], List[TunnelFlower]]:
    """Populate a clean solo hero intro followed by 680+ flowers surging at the drop."""
    kinds = ["crimson_lily", "velvet_rose", "violet_cosmos", "moon_orchid", "ember_poppy"]
    protos = {k: _build_prototype(k, idx * 31) for idx, k in enumerate(kinds)}
    rng = np.random.default_rng(SEED + 909)
    flowers: List[TunnelFlower] = []

    def make_stem(hx: float, hy: float, hz: float, ax: float, ay: float, az: float, tint) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.linspace(0.0, 1.0, 36, dtype=np.float32)
        mt = 1.0 - t
        p0 = np.array([ax, ay, az], dtype=np.float32)
        p3 = np.array([hx, hy, hz], dtype=np.float32)
        mid = 0.5 * (p0 + p3)
        bend = np.array([rng.uniform(-0.35, 0.35), rng.uniform(0.15, 0.55), rng.uniform(-0.3, 0.3)], dtype=np.float32)
        p1 = mid - (p3 - p0) * 0.22 + bend * 0.6
        p2 = mid + (p3 - p0) * 0.22 - bend * 0.3
        pts = ((mt ** 3)[:, None] * p0 + 3 * (mt ** 2 * t)[:, None] * p1
               + 3 * (mt * t ** 2)[:, None] * p2 + (t ** 3)[:, None] * p3)
        return pts.astype(np.float32), _lerp_color((0.08, 0.24, 0.24), tint, t), (0.30 + 0.44 * t).astype(np.float32)

    stem_tints = {
        "crimson_lily": (0.28, 0.58, 0.46),
        "velvet_rose": (0.24, 0.62, 0.48),
        "violet_cosmos": (0.28, 0.54, 0.78),
        "moon_orchid": (0.22, 0.68, 0.76),
        "ember_poppy": (0.42, 0.58, 0.38),
    }

    # Find exact tunnel z at intro_hit_t and main_drop_t
    idx_intro = min(features.total_frames - 1, int(round(features.intro_hit_t * features.fps)))
    idx_drop = min(features.total_frames - 1, int(round(features.main_drop_t * features.fps)))
    z_intro = float(features.cam_z[idx_intro])
    z_drop = float(features.cam_z[idx_drop])
    total_len = float(features.cam_z[-1])

    # Place hero lily so at t = intro_hit_t (~4.0s) it fills center frame in full bloom!
    hero_z = max(19.5, z_intro + 9.8)
    hcx, hcy = tunnel_center(hero_z)
    hero_basis = _orient_basis(np.array([0.04, -0.04, 1.0], dtype=np.float32), 0.14)
    hs_p = (hcx, hcy - 0.12, hero_z, hcx + 0.25, hcy + 4.4, hero_z + 1.6)
    hs_pts, hs_col, hs_alp = make_stem(*hs_p, stem_tints["crimson_lily"])
    flowers.append(TunnelFlower(
        "crimson_lily", hero_z, hcx, hcy - 0.12, 2.65, hero_basis,
        0.10, 0.85, 0.0, True, hs_pts, hs_col, hs_alp,
    ))

    # Act II companions close the old 7.6s gap and fill the upper canopy richly
    z = hero_z + 6.5
    max_z = total_len + FAR_Z
    while z < max_z:
        if z < z_drop + 4.0:
            dz_step = float(rng.uniform(2.6, 3.9))
            count_here = 1
        elif z < z_drop + 140.0:
            dz_step = float(rng.uniform(2.0, 3.1))
            count_here = int(rng.choice([1, 2, 2]))
        else:
            dz_step = float(rng.uniform(1.65, 2.55))
            count_here = int(rng.choice([2, 2, 3]))

        for _ in range(count_here):
            fz = z + float(rng.uniform(-0.6, 0.6))
            cx, cy = tunnel_center(fz)
            # Bias slightly toward upper canopy corners so top corners never look empty
            if rng.random() < 0.28:
                theta = float(rng.uniform(1.12 * math.pi, 1.88 * math.pi))
            else:
                theta = float(rng.uniform(0.0, 2.0 * math.pi))
            size_roll = float(rng.random())
            if size_roll < 0.36:
                radius = float(rng.uniform(0.58, 0.96))
                ring_r = float(rng.uniform(2.4, 4.0))
            elif size_roll < 0.74:
                radius = float(rng.uniform(1.12, 1.80))
                ring_r = float(rng.uniform(3.3, 5.1))
            else:
                radius = float(rng.uniform(2.12, 3.25))
                ring_r = float(rng.uniform(4.2, 6.4))

            wx = cx + math.cos(theta) * ring_r * 0.86
            wy = cy + math.sin(theta) * ring_r * 1.24
            to_center = np.array([(cx - wx) * 0.19, (cy - wy) * 0.17, 1.0], dtype=np.float32)
            basis = _orient_basis(to_center, float(rng.uniform(0.0, 2.0 * math.pi)))
            ax = wx + math.cos(theta) * float(rng.uniform(1.6, 2.9))
            ay = wy + math.sin(theta) * float(rng.uniform(1.6, 2.9))
            az = fz + float(rng.uniform(0.2, 1.4))

            if fz < z_drop + 8.0:
                kind = str(rng.choice(["crimson_lily", "violet_cosmos", "moon_orchid"], p=[0.46, 0.30, 0.24]))
            else:
                kind = str(rng.choice(kinds, p=[0.24, 0.18, 0.22, 0.20, 0.16]))

            s_pts, s_col, s_alp = make_stem(wx, wy, fz, ax, ay, az, stem_tints[kind])
            flowers.append(
                TunnelFlower(
                    kind=kind, z=fz, wx=wx, wy=wy, radius=radius, basis=basis,
                    sway_amp=float(rng.uniform(0.06, 0.16)),
                    sway_freq=float(rng.uniform(0.7, 1.4)),
                    sway_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                    is_hero=False,
                    stem_xyz=s_pts, stem_rgb=s_col, stem_alpha=s_alp,
                )
            )
        z += dz_step

    flowers.sort(key=lambda fl: fl.z)
    return protos, flowers


# ---------------------------------------------------------------------------
# Warp stars, 3D shockwave beat rings, flying petals & nebula smoke
# ---------------------------------------------------------------------------


class TunnelAtmosphere:
    def __init__(self, seed: int = SEED + 101) -> None:
        rng = np.random.default_rng(seed)

        # 3D warp starfield / speed streaks
        n = 300
        self.st_r = rng.uniform(1.8, 10.5, n).astype(np.float32)
        self.st_th = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.st_z0 = rng.uniform(0.0, FAR_Z, n).astype(np.float32)
        self.st_base = rng.uniform(0.38, 1.00, n).astype(np.float32)
        self.st_pal = np.array([
            [1.00, 0.88, 0.96],
            [0.72, 0.90, 1.00],
            [1.00, 0.56, 0.78],
            [0.82, 0.60, 1.00],
            [1.00, 0.88, 0.60],
        ], dtype=np.float32)[rng.integers(0, 5, n)]

        # 3D flying glowing petals whipping past the camera during drops & climax
        np_p = 75
        self.pt_r = rng.uniform(1.4, 5.2, np_p).astype(np.float32)
        self.pt_th = rng.uniform(0.0, 2.0 * math.pi, np_p).astype(np.float32)
        self.pt_z0 = rng.uniform(0.0, 38.0, np_p).astype(np.float32)
        self.pt_spin = rng.uniform(1.8, 4.5, np_p).astype(np.float32) * rng.choice([-1.0, 1.0], np_p).astype(np.float32)
        self.pt_ph = rng.uniform(0.0, 2.0 * math.pi, np_p).astype(np.float32)
        self.pt_rgb = np.array([
            [1.00, 0.28, 0.54],
            [0.88, 0.44, 1.00],
            [1.00, 0.76, 0.46],
            [0.44, 0.90, 1.00],
        ], dtype=np.float32)[rng.integers(0, 4, np_p)]
        # Precomputed slender petal arc in local 2D
        u = np.linspace(-1.0, 1.0, 7, dtype=np.float32)
        self.petal_u = u * 0.16
        self.petal_v = (1.0 - u ** 2) * 0.09

        # Precomputed ring angles for smooth 3D shockwave beat rings
        self.ring_th = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float32)
        self.rib_angles = np.linspace(0.18 * math.pi, 0.82 * math.pi, 44, dtype=np.float32)

        # Deep velvet background gradient
        y_norm = np.linspace(0.0, 1.0, GARDEN_H, dtype=np.float32)[:, None, None]
        top_c = np.array([0.008, 0.004, 0.018], dtype=np.float32)[None, None, :]
        bot_c = np.array([0.042, 0.012, 0.058], dtype=np.float32)[None, None, :]
        self.bg_grad = np.broadcast_to(top_c * (1.0 - y_norm) + bot_c * y_norm, (GARDEN_H, WIDTH, 3)).copy()

        # Low-res smoke grid centered on vanishing point
        gx = np.linspace(-1.8, 1.8, 90, dtype=np.float32)
        gy = np.linspace(-2.0, 2.0, 104, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(gx, gy)
        self.rad = np.sqrt(self.gx ** 2 + self.gy ** 2)

        scan = np.ones((GARDEN_H, 1, 1), dtype=np.float32)
        scan[::3, :, :] = 0.87
        self.scan_mask = scan

        vy = np.linspace(-1.0, 1.0, GARDEN_H, dtype=np.float32)[:, None]
        vx = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)[None, :]
        vig = 1.0 - 0.40 * np.clip((vx * vx * 0.82 + vy * vy * 0.68) - 0.14, 0.0, 1.0)
        self.vignette = vig[:, :, None].astype(np.float32)

    def render_smoke(self, t: float, cam_z: float, drama: float, pulse: float, bright: float, flash: float) -> np.ndarray:
        ang = np.arctan2(self.gy, self.gx)
        swirl = np.sin(ang * 3.0 + self.rad * 2.1 - t * 0.45)
        drift = np.cos(self.gx * 1.8 - t * 0.28 + np.sin(self.gy * 1.6 + cam_z * 0.06))
        mist = np.clip((swirl + drift) * 0.25 + 0.5, 0.0, 1.0) ** 2.15
        core_glow = np.exp(-(self.rad ** 2) * 2.15) * (0.08 + 0.13 * drama + 0.10 * pulse + 0.28 * flash)
        energy = mist * (0.08 + 0.11 * drama) + core_glow

        # Pitch/brightness reactive color grading: dark -> deep crimson/indigo, bright -> rose/gold/cyan
        r = energy * (0.52 + 0.48 * bright + 0.18 * drama)
        g = energy * (0.07 + 0.26 * bright + 0.08 * flash)
        b = energy * (0.76 - 0.22 * bright + 0.12 * drama)
        low = np.stack([r, g, b], axis=2)
        up = Image.fromarray(np.clip(low * 255.0, 0, 255).astype(np.uint8)).resize((WIDTH, GARDEN_H), Image.BILINEAR)
        return np.asarray(up, dtype=np.float32) / 255.0

    def add_fx(
        self,
        xs_list: List[np.ndarray],
        ys_list: List[np.ndarray],
        cs_list: List[np.ndarray],
        as_list: List[np.ndarray],
        t: float,
        cam_z: float,
        cam_x: float,
        cam_y: float,
        roll: float,
        fov: float,
        speed: float,
        high: float,
        pulse: float,
        drama: float,
        bright: float,
        ring_events: np.ndarray,
    ) -> None:
        cr, sr = math.cos(-roll), math.sin(-roll)
        cx_s, cy_s = WIDTH * 0.5, GARDEN_H * 0.50

        # 1. 3D warp starfield streaks
        dz = (self.st_z0 - cam_z) % FAR_Z + 0.9
        streak_len = max(0.0, (speed - 2.6) * 0.24) * (1.0 + 0.55 * pulse)
        steps = 6 if streak_len > 0.55 else 3
        for si in range(steps):
            z_cur = dz + (si / max(1, steps - 1)) * streak_len
            wx = np.cos(self.st_th) * self.st_r * 0.88
            wy = np.sin(self.st_th) * self.st_r * 1.25
            rx = wx * cr - wy * sr
            ry = wx * sr + wy * cr
            fog = np.clip(1.0 - z_cur / FAR_Z, 0.0, 1.0) ** 0.95
            alp = self.st_base * fog * (1.0 - 0.78 * (si / max(1, steps - 1))) * (0.72 + 0.85 * high + 0.48 * pulse)
            xs_list.append((cx_s + (rx * fov) / z_cur).astype(np.float32))
            ys_list.append((cy_s + (ry * fov) / z_cur).astype(np.float32))
            cs_list.append(self.st_pal)
            as_list.append(alp.astype(np.float32))

        # 2. Glowing perspective floor speed arcs
        rib_spacing = 5.0
        first_rib = math.ceil(cam_z / rib_spacing) * rib_spacing
        rib_col = np.array([0.85 - 0.22 * bright, 0.22 + 0.28 * bright, 0.74 + 0.16 * (1.0 - bright)], dtype=np.float32)
        for rz in np.arange(first_rib, cam_z + FAR_Z * 0.90, rib_spacing):
            dzz = float(rz - cam_z)
            if dzz < NEAR_Z + 0.4:
                continue
            rcx, rcy = tunnel_center(float(rz))
            rx_w = (rcx - cam_x) + np.cos(self.rib_angles) * 4.4
            ry_w = (rcy - cam_y) + np.sin(self.rib_angles) * 5.8
            rx = rx_w * cr - ry_w * sr
            ry = rx_w * sr + ry_w * cr
            fog = (1.0 - dzz / (FAR_Z * 0.92)) ** 1.45
            alp = np.full(len(rx), fog * (0.20 + 0.28 * drama + 0.24 * pulse), dtype=np.float32)
            xs_list.append((cx_s + (rx * fov) / dzz).astype(np.float32))
            ys_list.append((cy_s + (ry * fov) / dzz).astype(np.float32))
            cs_list.append(np.tile(rib_col, (len(rx), 1)))
            as_list.append(alp)

        # 3. Double-rim 3D Beat Shockwave Rings (crisp neon wave passing through tunnel)
        if len(ring_events) > 0:
            for rt, rstr in ring_events:
                age = t - float(rt)
                if age < 0.0 or age > 1.25:
                    continue
                life = age / 1.25
                rz_rel = 25.0 * (1.0 - life) + 1.15
                base_rx = (0.72 + 4.6 * ease_out_cubic(life)) * (0.9 + 0.22 * float(rstr))
                ring_z = cam_z + rz_rel
                rcx, rcy = tunnel_center(ring_z)
                fade_r = ((1.0 - life) ** 1.25) * min(1.0, age / 0.04) * (0.65 + 0.45 * float(rstr))
                if float(rstr) > 1.18:
                    r_col = np.array([1.00, 0.76, 0.42], dtype=np.float32)
                else:
                    r_col = np.array([
                        1.00 - 0.32 * bright,
                        0.32 + 0.48 * bright,
                        0.78 + 0.18 * bright,
                    ], dtype=np.float32)
                for mul, wgt in ((1.00, 0.92), (0.94, 0.45)):
                    rx_w = (rcx - cam_x) + np.cos(self.ring_th) * (base_rx * mul)
                    ry_w = (rcy - cam_y) + np.sin(self.ring_th) * (base_rx * mul * 1.24)
                    rx = rx_w * cr - ry_w * sr
                    ry = rx_w * sr + ry_w * cr
                    xs_list.append((cx_s + (rx * fov) / rz_rel).astype(np.float32))
                    ys_list.append((cy_s + (ry * fov) / rz_rel).astype(np.float32))
                    cs_list.append(np.tile(r_col, (len(rx), 1)))
                    as_list.append(np.full(len(rx), wgt * fade_r, dtype=np.float32))

        # 4. 3D Flying Glowing Petals whipping past the camera during drops & climax
        petal_vis = min(1.0, max(0.0, (drama - 0.15) * 1.25))
        if petal_vis > 0.04:
            p_dz = (self.pt_z0 - cam_z * 1.35) % 38.0 + 1.0
            ang_p = t * self.pt_spin + self.pt_ph
            px_c = np.cos(self.pt_th + np.sin(t * 0.4 + self.pt_ph) * 0.18) * self.pt_r * 0.85
            py_c = np.sin(self.pt_th + np.cos(t * 0.35 + self.pt_ph) * 0.18) * self.pt_r * 1.18
            cp, sp = np.cos(ang_p), np.sin(ang_p)
            fog_p = np.clip(1.0 - p_dz / 38.0, 0.0, 1.0) ** 0.9
            pa = fog_p * petal_vis * (0.42 + 0.42 * pulse + 0.25 * high)
            for pu, pv in zip(self.petal_u, self.petal_v):
                wx = px_c + pu * cp - pv * sp
                wy = py_c + pu * sp + pv * cp
                rx = wx * cr - wy * sr
                ry = wx * sr + wy * cr
                xs_list.append((cx_s + (rx * fov) / p_dz).astype(np.float32))
                ys_list.append((cy_s + (ry * fov) / p_dz).astype(np.float32))
                cs_list.append(self.pt_rgb)
                as_list.append(pa.astype(np.float32))


# ---------------------------------------------------------------------------
# Bottom panel: Syntax-highlighted live source code terminal
# ---------------------------------------------------------------------------


TOKEN_COLORS = {
    Token.Keyword: (199, 146, 234),
    Token.Keyword.Namespace: (199, 146, 234),
    Token.Keyword.Constant: (255, 148, 102),
    Token.Name.Function: (255, 117, 151),
    Token.Name.Class: (130, 234, 255),
    Token.Name.Decorator: (255, 180, 120),
    Token.Name.Builtin: (130, 200, 255),
    Token.Literal.String: (255, 208, 138),
    Token.Literal.Number: (255, 148, 102),
    Token.Comment: (98, 92, 132),
    Token.Operator: (174, 156, 212),
    Token.Punctuation: (158, 146, 188),
    Token.Text: (226, 221, 242),
}


def _token_color(tok) -> Tuple[int, int, int]:
    t = tok
    while t in TOKEN_COLORS or t.parent is not None:
        if t in TOKEN_COLORS:
            return TOKEN_COLORS[t]
        t = t.parent
    return (226, 221, 242)


class CodeTerminalRenderer:
    """Pre-renders syntax-highlighted lines of this script for smooth typing."""

    def __init__(self, source_path: str) -> None:
        with open(source_path, "r", encoding="utf-8") as fh:
            raw_lines = fh.read().splitlines()

        self.header_h = 28
        self.line_h = 16
        self.font = find_mono_font(11)
        self.font_hdr = find_mono_font(11, bold=True)
        self.gutter_w = 44
        self.pad_x = 8
        self.code_area_y = self.header_h + 6
        self.max_vis_lines = (CODE_H - self.code_area_y - 4) // self.line_h

        bbox = self.font.getbbox("M")
        char_w = max(6, bbox[2] - bbox[0])
        max_chars = (WIDTH - self.gutter_w - self.pad_x * 2) // char_w
        self.lines = [ln if len(ln) <= max_chars else ln[: max_chars - 1] + "…" for ln in raw_lines]
        self.n_lines = len(self.lines)

        self.cum_chars = np.zeros(self.n_lines + 1, dtype=np.int32)
        for i, ln in enumerate(self.lines):
            self.cum_chars[i + 1] = self.cum_chars[i] + max(1, len(ln))
        self.total_chars = int(self.cum_chars[-1])
        self.finish_sec = DURATION - 1.6

        self.code_bg = np.array([7, 6, 13], dtype=np.uint8)
        self.line_w = WIDTH - self.gutter_w
        self.line_imgs: List[np.ndarray] = []
        self._prerender_lines("\n".join(self.lines))

        self.scan = np.ones((CODE_H, 1, 1), dtype=np.float32)
        self.scan[::3, :, :] = 0.92

    def _prerender_lines(self, full_text: str) -> None:
        spans: List[List[Tuple[str, Tuple[int, int, int]]]] = [[]]
        for tok, val in lex(full_text, PythonLexer()):
            col = _token_color(tok)
            parts = val.split("\n")
            for idx, part in enumerate(parts):
                if part:
                    spans[-1].append((part, col))
                if idx < len(parts) - 1:
                    spans.append([])
        while len(spans) < self.n_lines:
            spans.append([])

        for i in range(self.n_lines):
            img = Image.new("RGB", (self.line_w, self.line_h), tuple(self.code_bg))
            draw = ImageDraw.Draw(img)
            x = self.pad_x
            for text, col in spans[i]:
                draw.text((x, 1), text, font=self.font, fill=col)
                x += int(round(self.font.getlength(text)))
            self.line_imgs.append(np.asarray(img, dtype=np.uint8))

    def render(self, t: float, beat_pulse: float, drama: float, bright: float) -> np.ndarray:
        panel = np.empty((CODE_H, WIDTH, 3), dtype=np.uint8)
        panel[:, :, :] = self.code_bg

        frac = min(1.0, max(0.0, t / self.finish_sec))
        typed_chars = int(round(frac * self.total_chars))
        if typed_chars >= self.total_chars:
            active_line = self.n_lines - 1
            active_col = len(self.lines[active_line])
        else:
            active_line = int(np.searchsorted(self.cum_chars, typed_chars, side="right")) - 1
            active_line = max(0, min(self.n_lines - 1, active_line))
            active_col = min(len(self.lines[active_line]), typed_chars - int(self.cum_chars[active_line]))

        anchor = int(self.max_vis_lines * 0.72)
        top_line = min(max(0, active_line - anchor), max(0, self.n_lines - self.max_vis_lines))

        panel[:, :self.gutter_w, :] = (12, 10, 21)
        panel[:, self.gutter_w - 1:self.gutter_w, :] = (
            int(38 + 26 * beat_pulse),
            int(28 + 18 * bright),
            int(56 + 32 * beat_pulse),
        )

        hdr = Image.fromarray(panel, mode="RGB")
        draw = ImageDraw.Draw(hdr)
        draw.rectangle([0, 0, WIDTH, self.header_h], fill=(16, 13, 28))
        draw.line([0, self.header_h, WIDTH, self.header_h], fill=(58, 36, 82), width=1)
        for ci, cdot in enumerate(((255, 76, 114), (255, 190, 92), (102, 214, 188))):
            draw.ellipse([14 + ci * 14 - 3, 10, 14 + ci * 14 + 3, 16], fill=cdot)
        draw.text((60, 7), "garden_unethical.py", font=self.font_hdr, fill=(214, 200, 240))
        status_txt = f"LN {active_line + 1:04d}/{self.n_lines:04d}   {int(round(frac * 100)):3d}%"
        draw.text((WIDTH - int(self.font_hdr.getlength(status_txt)) - 14, 7), status_txt, font=self.font_hdr, fill=(176, 134, 224))
        prog_w = int(WIDTH * frac)
        if prog_w > 0:
            bar_c = (
                int(min(255, 220 + 35 * beat_pulse)),
                int(min(255, 58 + 80 * bright + 40 * drama)),
                int(min(255, 145 + 50 * (1.0 - bright) + 30 * beat_pulse)),
            )
            draw.line([0, self.header_h, prog_w, self.header_h], fill=bar_c, width=2)

        panel = np.asarray(hdr, dtype=np.uint8).copy()

        for row in range(self.max_vis_lines):
            ln_idx = top_line + row
            if ln_idx >= self.n_lines or ln_idx > active_line:
                break
            y0, y1 = self.code_area_y + row * self.line_h, self.code_area_y + (row + 1) * self.line_h
            if y1 > CODE_H:
                break
            if ln_idx == active_line:
                panel[y0:y1, self.gutter_w:, :] = (
                    int(20 + 10 * beat_pulse),
                    int(15 + 6 * bright),
                    int(34 + 12 * beat_pulse),
                )
                cpx = self.pad_x + int(round(self.font.getlength(self.lines[ln_idx][:active_col])))
                end_x = min(self.line_w, max(0, cpx))
                if end_x > 0:
                    strip = self.line_imgs[ln_idx][:, :end_x, :]
                    mask = np.max(strip, axis=2) > 20
                    target = panel[y0:y1, self.gutter_w:self.gutter_w + end_x, :]
                    target[mask] = strip[mask]
                if (int(t * 3.2) % 2 == 0) or frac < 1.0:
                    cx0 = self.gutter_w + end_x
                    panel[y0 + 2:y1 - 2, cx0:min(WIDTH, cx0 + 2), :] = (255, 114, 160)
            else:
                panel[y0:y1, self.gutter_w:, :] = self.line_imgs[ln_idx]

        out = Image.fromarray(panel, mode="RGB")
        draw = ImageDraw.Draw(out)
        for row in range(self.max_vis_lines):
            ln_idx = top_line + row
            if ln_idx >= self.n_lines or ln_idx > active_line:
                break
            y0 = self.code_area_y + row * self.line_h + 1
            col = (255, 128, 164) if ln_idx == active_line else (92, 82, 126)
            draw.text((8, y0), f"{ln_idx + 1:4d}", font=self.font, fill=col)

        return np.clip(np.asarray(out, dtype=np.float32) * self.scan, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Full 3D corridor scene compositor
# ---------------------------------------------------------------------------


class NocturneCorridorScene:
    def __init__(self, features: AudioFeatures, source_path: str) -> None:
        self.feat = features
        self.protos, self.flowers = build_tunnel_flowers(features)
        self.flower_zs = np.array([f.z for f in self.flowers], dtype=np.float32)
        self.atmo = TunnelAtmosphere()
        self.code = CodeTerminalRenderer(source_path)
        self.hud_font = find_mono_font(12, bold=True)
        self.hud_small = find_mono_font(10)

    def _apply_bloom(self, glow_src: np.ndarray, strength: float) -> np.ndarray:
        half_img = Image.fromarray(np.clip(glow_src * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        half = np.asarray(half_img.resize((WIDTH // 2, GARDEN_H // 2), Image.BILINEAR), dtype=np.float32) / 255.0
        b1 = gaussian_filter(half, sigma=(2.2, 2.2, 0.0))
        b1_up = np.asarray(
            Image.fromarray(np.clip(b1 * 255.0, 0, 255).astype(np.uint8)).resize((WIDTH, GARDEN_H), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        qtr = np.asarray(half_img.resize((WIDTH // 4, GARDEN_H // 4), Image.BILINEAR), dtype=np.float32) / 255.0
        b2 = gaussian_filter(qtr, sigma=(4.2, 4.2, 0.0))
        b2_up = np.asarray(
            Image.fromarray(np.clip(b2 * 255.0, 0, 255).astype(np.uint8)).resize((WIDTH, GARDEN_H), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        return b1_up * (0.90 * strength) + b2_up * (0.72 * strength)

    def _draw_hud_and_divider(self, frame_u8: np.ndarray, idx: int, t: float) -> np.ndarray:
        img = Image.fromarray(frame_u8, mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        pulse = float(self.feat.beat_pulse[idx])
        drama = float(self.feat.drama[idx])
        bright = float(self.feat.brightness[idx])

        cc = (224, 184, 244, int(65 + 65 * drama))
        m, L = 14, 14
        draw.line([(m, m), (m + L, m)], fill=cc, width=1)
        draw.line([(m, m), (m, m + L)], fill=cc, width=1)
        draw.line([(WIDTH - m, m), (WIDTH - m - L, m)], fill=cc, width=1)
        draw.line([(WIDTH - m, m), (WIDTH - m, m + L)], fill=cc, width=1)

        draw.text((24, 22), "UNETHICAL  //  FAOUZIA", font=self.hud_font, fill=(242, 228, 252, 195))
        tc = f"00:{int(t):02d} / 00:55"
        tw = int(self.hud_small.getlength(tc))
        draw.text((WIDTH - tw - 24, 24), tc, font=self.hud_small, fill=(208, 186, 236, 175))
        draw.ellipse([WIDTH - tw - 38, 26, WIDTH - tw - 31, 33], fill=(255, 58, 110, int(115 + 140 * pulse)))

        spec = self.feat.spectrum[idx]
        n_bars = len(spec)
        step = (WIDTH - 32) / n_bars
        for b in range(n_bars):
            val = float(spec[b])
            bh = 2.0 + val * (18.0 + 16.0 * drama)
            bx = 16.0 + b * step
            frac = b / max(1, n_bars - 1)
            col = (
                int(min(255, 255 - 110 * frac + 25 * bright)),
                int(min(255, 50 + 125 * frac + 35 * bright)),
                int(min(255, 140 + 105 * frac)),
                int(115 + 120 * val),
            )
            draw.rectangle([bx + 1.5, GARDEN_H - bh, bx + max(2.0, step - 6.0), GARDEN_H], fill=col)

        seam_c = (255, int(86 + 60 * bright), int(146 + 40 * (1.0 - bright)), int(150 + 100 * pulse))
        draw.line([(0, GARDEN_H - 1), (WIDTH, GARDEN_H - 1)], fill=seam_c, width=2)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def render_frame(self, idx: int) -> np.ndarray:
        t = idx / float(self.feat.fps)
        low = float(self.feat.low[idx])
        mid = float(self.feat.mid[idx])
        high = float(self.feat.high[idx])
        bright = float(self.feat.brightness[idx])
        pulse = float(self.feat.beat_pulse[idx])
        flash = float(self.feat.impact_flash[idx])
        drama = float(self.feat.drama[idx])
        cam_z = float(self.feat.cam_z[idx])
        speed = float(self.feat.cam_speed[idx])

        # Fade-in & fade-out synced with 2s audio fade
        fade = 1.0
        if t > DURATION - FADE_OUT_SEC:
            fade = max(0.08, 1.0 - (t - (DURATION - FADE_OUT_SEC)) / FADE_OUT_SEC)
        elif t < 0.7:
            fade = 0.22 + 0.78 * ease_out_cubic(t / 0.7)

        cam_x, cam_y = tunnel_center(cam_z)
        slope_x, slope_y = tunnel_slope(cam_z)
        roll = slope_x * 0.68 + math.sin(t * 0.48) * 0.048 * (0.4 + mid)
        cam_y += slope_y * 0.20 + math.sin(t * 1.15) * 0.06 * pulse
        cr, sr = math.cos(-roll), math.sin(-roll)

        # Pre-drop tension pulls FOV slightly tighter, then BOOM on main drop!
        tension = 0.0
        if self.feat.main_drop_t - 0.65 <= t < self.feat.main_drop_t:
            tension = (t - (self.feat.main_drop_t - 0.65)) / 0.65
        fov = BASE_FOV * (1.0 - 0.14 * tension + 0.115 * pulse + 0.065 * drama + 0.14 * flash)
        cx_s, cy_s = WIDTH * 0.5, GARDEN_H * 0.50

        bg = self.atmo.bg_grad + self.atmo.render_smoke(t, cam_z, drama, pulse, bright, flash)
        glow_layer = np.zeros((GARDEN_H, WIDTH, 3), dtype=np.float32)

        fx_list: List[np.ndarray] = []
        fy_list: List[np.ndarray] = []
        fc_list: List[np.ndarray] = []
        fa_list: List[np.ndarray] = []

        self.atmo.add_fx(
            fx_list, fy_list, fc_list, fa_list,
            t, cam_z, cam_x, cam_y, roll, fov, speed, high, pulse, drama, bright, self.feat.ring_events,
        )

        # Clean solo intro: smoothly reveal companion flowers after the intro bass hit
        companion_reveal = ease_out_cubic(max(0.0, min(1.0, (t - (self.feat.intro_hit_t - 0.35)) / 2.2)))

        i0 = int(np.searchsorted(self.flower_zs, cam_z + NEAR_Z, side="left"))
        i1 = int(np.searchsorted(self.flower_zs, cam_z + FAR_Z, side="right"))

        # Subtle pitch-reactive tint shift (cool indigo-crimson <-> warm rose-gold-cyan)
        tint_vec = np.array([0.92 + 0.22 * bright, 0.88 + 0.28 * bright, 1.08 - 0.12 * bright], dtype=np.float32)

        for fl in self.flowers[i0:i1]:
            if not fl.is_hero and companion_reveal <= 0.01:
                continue
            dz = fl.z - cam_z
            if dz <= NEAR_Z:
                continue

            fog = (1.0 - max(0.0, dz - 3.5) / (FAR_Z - 3.5)) ** 1.55
            near_fade = min(1.0, (dz - NEAR_Z) / 2.0)
            vis = fog * near_fade * (1.0 if fl.is_hero else companion_reveal)
            if vis < 0.03:
                continue

            lod = 1 if dz < 16.0 else (2 if dz < 30.0 else 3)
            sway_x = math.sin(t * fl.sway_freq + fl.sway_phase) * fl.sway_amp
            sway_y = math.cos(t * fl.sway_freq * 0.8 + fl.sway_phase) * fl.sway_amp * 0.6
            hx_w, hy_w = fl.wx + sway_x, fl.wy + sway_y

            # Project flower stem
            st_step = 1 if dz < 22.0 else 2
            st = fl.stem_xyz[::st_step]
            srz = st[:, 2] - cam_z
            sm = srz > NEAR_Z
            if np.any(sm):
                rx = (st[sm, 0] - cam_x) * cr - (st[sm, 1] - cam_y) * sr
                ry = (st[sm, 0] - cam_x) * sr + (st[sm, 1] - cam_y) * cr
                fx_list.append((cx_s + (rx * fov) / srz[sm]).astype(np.float32))
                fy_list.append((cy_s + (ry * fov) / srz[sm]).astype(np.float32))
                fc_list.append(fl.stem_rgb[::st_step][sm])
                fa_list.append(fl.stem_alpha[::st_step][sm] * vis * (0.95 + 0.50 * pulse))

            # Hero flower blooms right on intro_hit_t; tunnel flowers bloom as they approach
            if fl.is_hero:
                bloom_t = max(0.0, min(1.0, (t - (self.feat.intro_hit_t - 0.65)) / 1.45))
            else:
                bloom_t = max(0.0, min(1.0, (FAR_Z - dz) / 30.0))
            bloom_p = ease_out_back(bloom_t, 1.12)

            proto = self.protos[fl.kind]
            local_pts = proto.closed_xyz[::lod] * (1.0 - bloom_p) + proto.open_xyz[::lod] * bloom_p
            b_scale = fl.radius * (1.0 + 0.16 * pulse + 0.08 * low + 0.10 * flash)
            w_pts = (local_pts * b_scale) @ fl.basis.T
            dz_p = (fl.z + w_pts[:, 2]) - cam_z
            pm = dz_p > NEAR_Z
            if not np.any(pm):
                continue

            rx_w = (hx_w + w_pts[pm, 0]) - cam_x
            ry_w = (hy_w + w_pts[pm, 1]) - cam_y
            rx = rx_w * cr - ry_w * sr
            ry = rx_w * sr + ry_w * cr
            sx = (cx_s + (rx * fov) / dz_p[pm]).astype(np.float32)
            sy = (cy_s + (ry * fov) / dz_p[pm]).astype(np.float32)

            is_c = proto.is_core[::lod][pm]
            core_vis = np.where(is_c, min(1.0, max(0.15, (bloom_p - 0.10) / 0.55)), 1.0).astype(np.float32)
            dist_dim = min(1.30, 18.0 / (dz + 5.0))
            bright_mul = (1.16 + 0.68 * pulse + 0.36 * drama + 0.24 * high + 0.38 * flash) * vis * dist_dim
            alp = (proto.alpha[::lod][pm] * core_vis * bright_mul).astype(np.float32)
            cols = np.clip(proto.rgb[::lod][pm] * tint_vec[None, :], 0.0, 1.35)

            fx_list.append(sx)
            fy_list.append(sy)
            fc_list.append(cols)
            fa_list.append(alp)

            # Multi-tap soft splat for close giant blossoms so petals stay lush & luminous
            if dz < 16.0:
                fx_list.append(sx + 1.0)
                fy_list.append(sy + 0.5)
                fc_list.append(cols)
                fa_list.append(alp * 0.42)
            if dz < 10.5:
                fx_list.append(sx - 0.8)
                fy_list.append(sy + 0.8)
                fc_list.append(cols)
                fa_list.append(alp * 0.34)
                fx_list.append(sx + 0.4)
                fy_list.append(sy - 0.9)
                fc_list.append(cols)
                fa_list.append(alp * 0.30)

            # Glowing center heart spark
            if dz < 28.0:
                crx = (hx_w - cam_x) * cr - (hy_w - cam_y) * sr
                cry = (hx_w - cam_x) * sr + (hy_w - cam_y) * cr
                hsx, hsy = cx_s + (crx * fov) / dz, cy_s + (cry * fov) / dz
                if -20 <= hsx <= WIDTH + 20 and -20 <= hsy <= GARDEN_H + 20:
                    ca = (0.55 + 0.50 * pulse + 0.25 * drama + 0.30 * flash) * vis
                    fx_list.append(np.array([hsx, hsx - 1.5, hsx + 1.5, hsx, hsx], dtype=np.float32))
                    fy_list.append(np.array([hsy, hsy, hsy, hsy - 1.5, hsy + 1.5], dtype=np.float32))
                    fc_list.append(np.tile(proto.rgb[-1:], (5, 1)))
                    fa_list.append(np.array([1.0, 0.52, 0.52, 0.52, 0.52], dtype=np.float32) * ca)

        if fx_list:
            scatter_add_fast(
                glow_layer,
                np.concatenate(fx_list),
                np.concatenate(fy_list),
                np.concatenate(fc_list, axis=0),
                np.concatenate(fa_list),
            )

        bloom_strength = 0.84 + 0.36 * drama + 0.30 * pulse + 0.28 * flash
        garden = bg + glow_layer * 1.24 + self._apply_bloom(glow_layer, bloom_strength)

        # Refined ruby-gold tint flash right on major drops (punchy, never harsh)
        if flash > 0.06:
            fc = np.array([1.0, 0.46 + 0.32 * bright, 0.42 + 0.28 * bright], dtype=np.float32)
            garden += flash * 0.14 * fc[None, None, :]

        # Subtle chromatic RGB fringe on strong bass/drop impacts
        if pulse > 0.52 or flash > 0.25 or drama > 0.80:
            shift = 1 + int((drama > 0.84 and pulse > 0.62) or flash > 0.55)
            garden[:, shift:, 0] = garden[:, shift:, 0] * 0.83 + garden[:, :-shift, 0] * 0.17
            garden[:, :-shift, 2] = garden[:, :-shift, 2] * 0.83 + garden[:, shift:, 2] * 0.17

        # Brief dim on pre-drop tension hold to amplify the drop punch
        if tension > 0.0:
            garden *= (1.0 - 0.22 * tension)

        garden = garden * self.atmo.scan_mask * self.atmo.vignette
        garden = 1.0 - np.exp(-garden * 1.38)
        garden_u8 = np.clip(garden * fade * 255.0, 0, 255).astype(np.uint8)

        code_panel = self.code.render(t, pulse, drama, bright)
        if fade < 1.0:
            code_panel = np.clip(code_panel.astype(np.float32) * (0.28 + 0.72 * fade), 0, 255).astype(np.uint8)

        return self._draw_hud_and_divider(np.vstack([garden_u8, code_panel]), idx, t)


# ---------------------------------------------------------------------------
# Parallel multiprocessing rendering & PNG previews
# ---------------------------------------------------------------------------

_WORKER_SCENE: Optional[NocturneCorridorScene] = None


def _init_worker(features: AudioFeatures, source_path: str) -> None:
    global _WORKER_SCENE
    _WORKER_SCENE = NocturneCorridorScene(features, source_path)


def _render_chunk(frame_indices: List[int]) -> List[bytes]:
    assert _WORKER_SCENE is not None
    return [_WORKER_SCENE.render_frame(i).tobytes() for i in frame_indices]


def render_previews(scene: NocturneCorridorScene, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    ts_list = [
        2.0,
        round(scene.feat.intro_hit_t + 0.35, 1),
        round(scene.feat.main_drop_t - 0.35, 1),
        round(scene.feat.main_drop_t + 0.30, 1),
        29.0,
        40.3,
        53.5,
    ]
    for ts in ts_list:
        idx = min(scene.feat.total_frames - 1, max(0, int(round(ts * scene.feat.fps))))
        path = os.path.join(out_dir, f"v2_{ts:04.1f}s.png")
        Image.fromarray(scene.render_frame(idx), mode="RGB").save(path)
        print(f"Saved preview: {path}")


def render_video(ffmpeg_exe: str, mp3_path: str, out_mp4: str, source_path: str, fps: int) -> None:
    print(f"[1/3] Audio terdeteksi: {os.path.basename(mp3_path)}")
    print(f"[2/3] Menganalisis audio beat-locked ({fps} FPS)...")
    features = analyze_audio(ffmpeg_exe, mp3_path, fps)
    corr = float(np.corrcoef(features.beat_pulse, features.low)[0, 1])
    print(
        f"      BPM: {features.bpm:.1f} | Ketukan: {len(features.beat_times)} | "
        f"Corr(pulse,low): {corr:.3f} | IntroHit: {features.intro_hit_t:.1f}s | "
        f"MainDrop: {features.main_drop_t:.1f}s | Shockwaves: {len(features.ring_events)}"
    )

    total_frames = features.total_frames
    n_workers = max(1, min(10, (os.cpu_count() or 2) - 2))
    chunk_size = 30
    chunks = [list(range(i, min(total_frames, i + chunk_size))) for i in range(0, total_frames, chunk_size)]

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "trimmed_55s.wav")
        trim_audio_to_wav(ffmpeg_exe, mp3_path, wav_path)

        cmd = [
            ffmpeg_exe, "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24",
            "-r", str(fps), "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{DURATION:.3f}",
            "-shortest",
            "-movflags", "+faststart",
            out_mp4,
        ]
        print(f"[3/3] Merender paralel dengan {n_workers} worker ke {os.path.basename(out_mp4)}...")
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        written = 0
        try:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(features, source_path),
            ) as pool:
                max_flight = n_workers * 2
                pending = []
                ci = 0
                while ci < min(max_flight, len(chunks)):
                    pending.append(pool.submit(_render_chunk, chunks[ci]))
                    ci += 1
                while pending:
                    fut = pending.pop(0)
                    raw_frames = fut.result()
                    if ci < len(chunks):
                        pending.append(pool.submit(_render_chunk, chunks[ci]))
                        ci += 1
                    for buf in raw_frames:
                        proc.stdin.write(buf)
                        written += 1
                    if written % 600 == 0 or written == total_frames:
                        el = time.perf_counter() - t0
                        print(f"      Progress: {written:4d}/{total_frames} ({written * 100.0 / total_frames:5.1f}%) | {written / max(el, 1e-6):4.1f} fps | {el:5.1f}s")
            proc.stdin.close()
        except Exception:
            proc.kill()
            raise
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg gagal dengan exit code {ret}")
        print(f"Selesai! {out_mp4} ({fps} FPS, {time.perf_counter() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Synchronized portrait window player (ESC exit, SPACE replay)
# ---------------------------------------------------------------------------


def _compute_window_size(screen_w: int, screen_h: int) -> Tuple[int, int]:
    scale = min((screen_h * 0.86) / HEIGHT, (screen_w * 0.80) / WIDTH, 1.0)
    return max(2, int(WIDTH * scale) // 2 * 2), max(2, int(HEIGHT * scale) // 2 * 2)


def _open_video_pipe(ffmpeg_exe: str, mp4_path: str, win_w: int, win_h: int) -> subprocess.Popen:
    cmd = [
        ffmpeg_exe, "-v", "error", "-i", mp4_path,
        "-vf", f"scale={win_w}:{win_h}:flags=fast_bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=win_w * win_h * 3 * 2)


def play_video_window(ffmpeg_exe: str, mp4_path: str, fps: int) -> None:
    import pygame

    pygame.init()
    try:
        pygame.mixer.init(frequency=AUDIO_SR, size=-16, channels=2, buffer=1024)
    except pygame.error as exc:
        print(f"Peringatan audio mixer: {exc}")

    info = pygame.display.Info()
    win_w, win_h = _compute_window_size(info.current_w, info.current_h)
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(f"Unethical — Faouzia | Nocturne Corridor v2 ({fps} FPS)  [SPASI: Ulang | ESC: Keluar]")
    clock = pygame.time.Clock()
    frame_bytes = win_w * win_h * 3

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "playback.wav")
        subprocess.run(
            [ffmpeg_exe, "-y", "-v", "error", "-i", mp4_path, "-vn",
             "-ar", str(AUDIO_SR), "-ac", "2", "-c:a", "pcm_s16le", wav_path],
            check=True,
        )

        vproc: Optional[subprocess.Popen] = None
        last_surface: Optional[pygame.Surface] = None
        frame_idx = -1
        start_t = 0.0
        ended = False

        def restart() -> None:
            nonlocal vproc, frame_idx, start_t, ended
            if vproc is not None:
                try:
                    vproc.kill()
                    vproc.wait(timeout=2)
                except Exception:
                    pass
            vproc = _open_video_pipe(ffmpeg_exe, mp4_path, win_w, win_h)
            frame_idx = -1
            ended = False
            if pygame.mixer.get_init():
                pygame.mixer.music.load(wav_path)
                pygame.mixer.music.play()
            start_t = time.perf_counter()

        restart()
        running = True
        try:
            while running:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                    elif ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_ESCAPE:
                            running = False
                        elif ev.key == pygame.K_SPACE:
                            restart()

                if not ended and vproc is not None and vproc.stdout is not None:
                    elapsed = time.perf_counter() - start_t
                    if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                        pos_ms = pygame.mixer.music.get_pos()
                        if pos_ms >= 0:
                            elapsed = pos_ms / 1000.0
                    target_idx = int(elapsed * fps)
                    while frame_idx < target_idx:
                        raw = vproc.stdout.read(frame_bytes)
                        if len(raw) < frame_bytes:
                            ended = True
                            break
                        frame_idx += 1
                        if frame_idx == target_idx:
                            last_surface = pygame.image.frombuffer(raw, (win_w, win_h), "RGB")

                if last_surface is not None:
                    screen.blit(last_surface, (0, 0))
                    pygame.display.flip()
                clock.tick(fps)
        finally:
            if vproc is not None:
                try:
                    vproc.kill()
                    vproc.wait(timeout=2)
                except Exception:
                    pass
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
            pygame.quit()


def _probe_video_fps(ffmpeg_exe: str, mp4_path: str) -> int:
    """Read FPS from an existing MP4 so playback matches even without flags."""
    p = subprocess.run([ffmpeg_exe, "-i", mp4_path], capture_output=True, text=True)
    m = re.search(r"(\d+(?:\.\d+)?)\s*fps", p.stderr)
    return int(round(float(m.group(1)))) if m else DEFAULT_FPS


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Nocturne Corridor v2 — Unethical (Faouzia)")
    parser.add_argument("--render", action="store_true", help="Render ulang hasil.mp4")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Target FPS (default: 120)")
    parser.add_argument("--preview", action="store_true", help="Render frame contoh PNG di ./previews/")
    parser.add_argument("--no-play", action="store_true", help="Jangan buka jendela pemutar")
    args = parser.parse_args()

    folder = os.path.dirname(os.path.abspath(__file__))
    mp3_path = find_mp3(folder)
    out_mp4 = os.path.join(folder, OUTPUT_MP4)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    fps = max(24, min(120, args.fps))

    if args.preview:
        features = analyze_audio(ffmpeg_exe, mp3_path, fps)
        scene = NocturneCorridorScene(features, os.path.abspath(__file__))
        render_previews(scene, os.path.join(folder, "previews"))
        return

    if args.render or not os.path.exists(out_mp4):
        render_video(ffmpeg_exe, mp3_path, out_mp4, os.path.abspath(__file__), fps)
        play_fps = fps
    else:
        play_fps = _probe_video_fps(ffmpeg_exe, out_mp4)

    if not args.no_play:
        play_video_window(ffmpeg_exe, out_mp4, play_fps)


if __name__ == "__main__":
    main()
