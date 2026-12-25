"""Cinematic 4-second TikTok coding intro for Nocturne Corridor (1080x1920 @ 120 FPS).

Simulates rapid VS Code-style coding of garden_gpu.py, slides up a PowerShell
terminal, types `.\\run_gpu.bat`, hits Enter with mechanical keyboard audio
(auto-uses local keyboard.wav/mp3 if present, otherwise soft synthesized fallback),
prints GPU launch logs, and smoothly transitions into darkness so it can be
spliced directly before hasil_gpu_v5.mp4.

Output: intro_coding.mp4 (leaves hasil_gpu_v5.mp4 untouched).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from typing import List, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from pygments import lex
from pygments.lexers import PythonLexer
from scipy.signal import butter, sosfiltfilt

import garden_unethical as core

WIDTH = 1080
HEIGHT = 1920
FPS = 120
DURATION = 4.0
TOTAL_FRAMES = int(round(DURATION * FPS))
AUDIO_SR = 44100
OUTPUT_MP4 = "intro_coding.mp4"

# Timeline milestones (seconds)
CODE_START = 0.06
CODE_END = 2.18
TERM_SLIDE_START = 2.18
TERM_SLIDE_DUR = 0.22
TERM_CMD_START = 2.38
TERM_CMD_END = 2.82
ENTER_TIME = 2.90
ENTER_FLASH_END = 3.08
RISER_START = 3.42
RISER_END = 3.98
TRANS_START = 3.52


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x


# Curated high-impact snippets from garden_gpu.py for rapid coding montage
CODE_LINES: List[str] = [
    "# Nocturne Corridor — Real-Time GLSL Visualizer",
    "import moderngl, numpy as np, pygame",
    "from scipy.signal import butter, sosfiltfilt",
    "",
    "WIDTH, HEIGHT, FPS = 1080, 1920, 120",
    "HELIX_STRANDS = 4      # corkscrew flower coils",
    "HELIX_TWIST   = 0.245  # rad per unit z",
    "HELIX_BASE_R  = 4.18   # wide clean vortex",
    "",
    "def helix_radius(z: float, strand: int) -> float:",
    "    return HELIX_BASE_R + 0.50 * math.sin(",
    "        z * 0.082 + strand * (math.pi * 0.5)",
    "    )",
    "",
    "# Pass 1: Volumetric nebula & rotating god-rays",
    "BG_FRAG = '''",
    "float mist = pow(clamp(n2 * 1.15, 0.0, 1.0), 2.1);",
    "float ray  = smoothstep(0.35, 1.0, ray_wave);",
    "col += mood * ray * (0.024 * u_drama + 0.07 * u_flash);",
    "'''",
    "",
    "# Pass 2: True Depth-of-Field Bokeh (4,059 blooms)",
    "PTS_VERT = '''",
    "float area_norm = 1.0 / (0.50 + pow(in_size * 0.26, 2));",
    "v_alpha = in_alpha * area_norm;",
    "v_bokeh = smoothstep(2.8, 10.5, in_size);",
    "'''",
    "",
    "# Pass 3: Wet obsidian mirror + anamorphic flare",
    "COMP_FRAG = '''",
    "if (uv_w.y < 0.245) {",
    "    float rip = sin(depth * 78.0 - u_time * 4.2);",
    "    vec3 refl = texture(u_scene, ref_uv).rgb;",
    "    col += refl * water_tint * fresnel;",
    "}",
    "col = aces(col * 0.96) * u_fade;",
    "'''",
    "",
    "strikes = detect_piano_strikes(ffmpeg, mp3_path)",
    "flowers = build_hyper_flowers(feat)  # 4,059 blooms!",
    "engine  = NocturneGPUEngine(feat, __file__, strikes)",
    "render_video(engine, fps=120, codec='h264_amf')",
]

TERMINAL_CMD = r".\run_gpu.bat"

TERMINAL_LOGS: List[Tuple[float, str, Tuple[int, int, int]]] = [
    (2.97, "[1/3] Audio detected : Unethical - Faouzia (55.0s)", (186, 224, 255)),
    (3.09, "[2/3] Beat-Grid lock : 134.75 BPM | 7 piano strikes", (222, 182, 255)),
    (3.21, "[3/3] Building scene : 4,059 flowers | 4x helix", (255, 198, 134)),
    (3.32, "[GPU] AMD Radeon RX 6700 XT  •  OpenGL 3.3 Core", (120, 240, 196)),
    (3.43, ">>> LAUNCHING 1080x1920 @ 120 FPS...", (255, 102, 152)),
]


# ---------------------------------------------------------------------------
# Typing timeline & Mechanical Keyboard Audio Synthesis
# ---------------------------------------------------------------------------


def build_typing_events() -> Tuple[List[Tuple[float, int, int]], List[Tuple[float, int]]]:
    """Return (code_char_events, term_char_events).

    code_char_events: [(time_s, line_idx, col_end), ...]
    term_char_events: [(time_s, col_end), ...]
    """
    code_events: List[Tuple[float, int, int]] = []
    # Distribute code typing smoothly across CODE_START..CODE_END (accelerating fast montage)
    non_empty = [(i, ln) for i, ln in enumerate(CODE_LINES) if ln]
    total_chars = sum(len(ln) for _, ln in non_empty)
    acc = 0
    for li, ln in non_empty:
        # Step by 2-3 chars visually during rapid burst so speed feels natural yet fast
        step = 2 if len(ln) < 36 else 3
        for col in range(1, len(ln) + 1, step):
            u = (acc + col) / float(total_chars)
            # Slight ease-in acceleration curve for exhilarating coding momentum
            t_ev = CODE_START + (CODE_END - CODE_START) * (u ** 0.88)
            code_events.append((t_ev, li, col))
        u_end = (acc + len(ln)) / float(total_chars)
        code_events.append((CODE_START + (CODE_END - CODE_START) * (u_end ** 0.88), li, len(ln)))
        acc += len(ln)

    term_events: List[Tuple[float, int]] = []
    for c_idx in range(1, len(TERMINAL_CMD) + 1):
        u = (c_idx - 1) / max(1, len(TERMINAL_CMD) - 1)
        # Human-like micro rhythm for typing .\run_gpu.bat
        jitter = 0.009 * math.sin(c_idx * 2.7)
        t_ev = TERM_CMD_START + u * (TERM_CMD_END - TERM_CMD_START) + jitter
        term_events.append((t_ev, c_idx))

    return code_events, term_events


def _synth_mech_key(
    rng: np.random.Generator,
    sr: int,
    pitch_mul: float = 1.0,
    gain: float = 1.0,
    is_enter: bool = False,
) -> np.ndarray:
    """Warm, soft PBT keycap sound (no harsh clicks or synthetic sine 'bongo')."""
    dur = 0.085 if is_enter else 0.042
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr

    # Filtered noise shaped like soft PBT keycap friction + desk resonance
    raw = rng.normal(0.0, 1.0, n).astype(np.float32)
    f_lo_top = max(250.0, 420.0 * pitch_mul)
    f_hi_top = min(3800.0, (2450.0 if is_enter else 2100.0) * pitch_mul)
    sos_top = butter(2, [f_lo_top, f_hi_top], btype="band", fs=sr, output="sos")
    top = sosfiltfilt(sos_top, raw) * np.exp(-t / (0.009 if is_enter else 0.0055))

    # Soft woody desk thump (very low-Q filtered impulse, not a pitched sine)
    f_lo_th = max(65.0, 95.0 * pitch_mul)
    f_hi_th = min(650.0, (340.0 if is_enter else 410.0) * pitch_mul)
    sos_th = butter(2, [f_lo_th, f_hi_th], btype="band", fs=sr, output="sos")
    thump_env = np.exp(-t / (0.022 if is_enter else 0.011)) * (1.0 - np.exp(-t / 0.0018))
    thump = sosfiltfilt(sos_th, raw) * thump_env

    # Tiny release rustle ~14ms later for realism
    sig = (0.48 * top + (1.35 if is_enter else 0.85) * thump) * gain
    rel_idx = int((0.026 if is_enter else 0.017) * sr)
    if rel_idx < n:
        rel_n = n - rel_idx
        tr = np.arange(rel_n, dtype=np.float32) / sr
        rel = sosfiltfilt(butter(2, [600, 1800], btype="band", fs=sr, output="sos"),
                          rng.normal(0.0, 1.0, rel_n).astype(np.float32))
        sig[rel_idx:] += rel * np.exp(-tr / 0.006) * gain * (0.28 if is_enter else 0.14)

    # Gentle soft-clipping for warm analog character
    return np.tanh(sig * 1.15).astype(np.float32)


def _apply_subtle_room(left: np.ndarray, right: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """Tiny cozy desk/room ambience so keystrokes don't sound sterile/dry."""
    out_l = left.copy()
    out_r = right.copy()
    taps = [(0.019, 0.11, 0.06), (0.037, 0.05, 0.09), (0.061, 0.04, 0.035)]
    for delay_s, gl, gr in taps:
        d = int(delay_s * sr)
        if d < len(left):
            out_l[d:] += left[:-d] * gl + right[:-d] * (gr * 0.5)
            out_r[d:] += right[:-d] * gr + left[:-d] * (gl * 0.5)
    # Gentle master low-pass to remove harsh digital grit
    sos_warm = butter(2, 4600, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos_warm, out_l).astype(np.float32), sosfiltfilt(sos_warm, out_r).astype(np.float32)


def synthesize_audio(
    out_wav: str,
    code_events: List[Tuple[float, int, int]],
    term_events: List[Tuple[float, int]],
) -> None:
    """Create warm stereo WAV matching DURATION (auto-uses keyboard.wav/mp3 if present)."""
    import wave

    sr = AUDIO_SR
    n_tot = int(round(DURATION * sr))
    left = np.zeros(n_tot, dtype=np.float32)
    right = np.zeros(n_tot, dtype=np.float32)

    # Optional user-supplied real keyboard recording (keyboard.wav or keyboard.mp3)
    folder = os.path.dirname(os.path.abspath(__file__))
    for custom_name in ("keyboard.wav", "keyboard.mp3"):
        custom_path = os.path.join(folder, custom_name)
        if os.path.exists(custom_path):
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            raw = subprocess.run(
                [ff, "-v", "error", "-i", custom_path, "-t", f"{DURATION:.3f}",
                 "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
                capture_output=True, check=True,
            ).stdout
            arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
            m = min(n_tot, len(arr))
            left[:m], right[:m] = arr[:m, 0] * 0.78, arr[:m, 1] * 0.78
            stereo = np.stack([left, right], axis=1)
            fade_n = int(0.06 * sr)
            stereo[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
            pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
            with wave.open(out_wav, "wb") as wf:
                wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return

    rng = np.random.default_rng(7788)

    def mix_at(t_s: float, sig: np.ndarray, pan: float = 0.0) -> None:
        idx = int(round(t_s * sr))
        if idx < 0 or idx >= n_tot:
            return
        end = min(n_tot, idx + len(sig))
        seg = sig[: end - idx]
        gl = math.cos((pan + 1.0) * math.pi * 0.25)
        gr = math.sin((pan + 1.0) * math.pi * 0.25)
        left[idx:end] += seg * gl
        right[idx:end] += seg * gr

    # Humanized soft typing cadence during rapid code montage (avoids machine-gun feel)
    last_t = -1.0
    next_gap = 0.068
    for t_ev, _, col in code_events:
        if t_ev - last_t < next_gap:
            continue
        last_t = t_ev
        next_gap = float(rng.uniform(0.056, 0.118))
        if rng.random() < 0.18:
            next_gap += 0.075  # subtle natural breathing pause
        pm = float(rng.uniform(0.84, 1.16))
        gn = float(rng.uniform(0.28, 0.52))
        pan = float(np.clip((col - 26.0) / 48.0, -0.35, 0.35))
        mix_at(t_ev, _synth_mech_key(rng, sr, pm, gn), pan)

    # Clear, soft creamy typing for .\run_gpu.bat
    for t_ev, col in term_events:
        pm = float(rng.uniform(0.90, 1.10))
        pan = float(np.clip((col - 6.0) / 16.0, -0.25, 0.25))
        mix_at(t_ev, _synth_mech_key(rng, sr, pm, 0.62), pan)

    # Satisfying warm muted Enter press at ENTER_TIME
    mix_at(ENTER_TIME, _synth_mech_key(rng, sr, 0.90, 0.95, is_enter=True), 0.08)

    # Soft low-pass cozy room ambience
    left, right = _apply_subtle_room(left, right, sr)

    # Smooth low ambient riser into the main video
    w0, w1 = int(RISER_START * sr), min(n_tot, int(RISER_END * sr))
    nw = w1 - w0
    if nw > 0:
        tt = np.arange(nw, dtype=np.float32) / sr
        u = tt / max(tt[-1], 1e-5)
        env = (u ** 1.9) * np.exp(-np.maximum(0.0, u - 0.84) * 18.0)
        f_sw = 48.0 + 135.0 * (u ** 2.2)
        sub = np.sin(2.0 * math.pi * np.cumsum(f_sw) / sr) * env * 0.28
        left[w0:w1] += sub
        right[w0:w1] += sub

    # Gentle normalization (target peak ~0.58 so typing sits comfortably below music)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-8
    stereo *= min(0.58 / peak, 1.0)
    fade_n = int(0.05 * sr)
    stereo[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Visual Renderer (Nocturne VS Code Editor + Sliding PowerShell Terminal)
# ---------------------------------------------------------------------------


class CodingIntroRenderer:
    def __init__(self) -> None:
        self.font_code = core.find_mono_font(22)
        self.font_code_b = core.find_mono_font(22, bold=True)
        self.font_ui = core.find_mono_font(18, bold=True)
        self.font_small = core.find_mono_font(16)
        self.font_term = core.find_mono_font(23, bold=True)
        self.font_log = core.find_mono_font(20)

        self.bg = np.array([9, 8, 16], dtype=np.uint8)
        self.header_h = 84
        self.tab_h = 54
        self.status_h = 46
        self.gutter_w = 78
        self.line_h = 36
        self.pad_x = 20
        self.code_top = self.header_h + self.tab_h + 18
        self.code_bot = HEIGHT - self.status_h - 14
        self.max_vis = (self.code_bot - self.code_top) // self.line_h

        # Pre-render syntax-highlighted code lines for crisp instant slicing
        self.line_w = WIDTH - self.gutter_w
        self.strips: List[np.ndarray] = []
        self._prerender_code("\n".join(CODE_LINES))

        # Precompute subtle monitor vignette + CRT scanlines
        scan = np.ones((HEIGHT, 1, 1), dtype=np.float32)
        scan[::4, :, :] = 0.94
        vy = np.linspace(-1.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
        vx = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)[None, :]
        vig = 1.0 - 0.28 * np.clip((vx * vx * 0.72 + vy * vy * 0.55) - 0.22, 0.0, 1.0)
        self.fx_mask = (scan * vig[:, :, None]).astype(np.float32)

        self.code_events, self.term_events = build_typing_events()
        self.code_times = np.array([e[0] for e in self.code_events], dtype=np.float32)
        self.term_times = np.array([e[0] for e in self.term_events], dtype=np.float32)

    def _prerender_code(self, full_text: str) -> None:
        spans: List[List[Tuple[str, Tuple[int, int, int]]]] = [[]]
        for tok, val in lex(full_text, PythonLexer()):
            col = core._token_color(tok)
            parts = val.split("\n")
            for idx, part in enumerate(parts):
                if part:
                    spans[-1].append((part, col))
                if idx < len(parts) - 1:
                    spans.append([])
        while len(spans) < len(CODE_LINES):
            spans.append([])
        for i in range(len(CODE_LINES)):
            img = Image.new("RGB", (self.line_w, self.line_h), tuple(self.bg))
            d = ImageDraw.Draw(img)
            x = self.pad_x
            for txt, col in spans[i]:
                d.text((x, 4), txt, font=self.font_code, fill=col)
                x += int(round(self.font_code.getlength(txt)))
            self.strips.append(np.asarray(img, dtype=np.uint8))

    def _draw_chrome(self, img: Image.Image, act_l: int, act_c: int, t: float) -> Image.Image:
        d = ImageDraw.Draw(img)
        # Window top title bar
        d.rectangle([0, 0, WIDTH, self.header_h], fill=(16, 13, 28))
        d.line([0, self.header_h, WIDTH, self.header_h], fill=(48, 34, 68), width=2)
        for ci, cdot in enumerate(((255, 76, 114), (255, 190, 92), (102, 214, 188))):
            cx = 36 + ci * 28
            d.ellipse([cx - 8, 34, cx + 8, 50], fill=cdot)
        title = "NocturneCorridor  —  Visual Studio Code"
        tw = int(self.font_ui.getlength(title))
        d.text(((WIDTH - tw) // 2, 32), title, font=self.font_ui, fill=(214, 200, 238))

        # File tabs bar
        ty0, ty1 = self.header_h, self.header_h + self.tab_h
        d.rectangle([0, ty0, WIDTH, ty1], fill=(13, 11, 22))
        d.line([0, ty1, WIDTH, ty1], fill=(42, 30, 62), width=2)
        # Active tab
        d.rectangle([0, ty0, 280, ty1], fill=(9, 8, 16))
        d.line([0, ty0 + 2, 280, ty0 + 2], fill=(255, 92, 146), width=3)
        d.text((28, ty0 + 16), "garden_gpu.py", font=self.font_ui, fill=(242, 230, 255))
        # Inactive tabs
        d.text((314, ty0 + 17), "run_gpu.bat", font=self.font_small, fill=(116, 106, 146))
        d.text((488, ty0 + 17), "requirements.txt", font=self.font_small, fill=(116, 106, 146))

        # Bottom status bar
        sy0 = HEIGHT - self.status_h
        d.rectangle([0, sy0, WIDTH, HEIGHT], fill=(28, 16, 42))
        d.line([0, sy0, WIDTH, sy0], fill=(92, 46, 108), width=2)
        d.text((26, sy0 + 12), "main*   Python 3.12   OpenGL 3.3   RX 6700 XT", font=self.font_small, fill=(212, 192, 240))
        rtxt = f"Ln {act_l + 1:02d}, Col {act_c + 1:02d}"
        d.text((WIDTH - int(self.font_small.getlength(rtxt)) - 26, sy0 + 12), rtxt, font=self.font_small, fill=(255, 164, 196))
        return img

    def render_frame(self, idx: int) -> np.ndarray:
        t = idx / float(FPS)
        arr = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        arr[:, :, :] = self.bg

        # Lookup active typing state
        ev_i = int(np.searchsorted(self.code_times, t, side="right")) - 1
        if ev_i < 0:
            act_l, act_c = 0, 0
        else:
            _, act_l, act_c = self.code_events[ev_i]

        # Smooth scroll keeping active line comfortable around 68% height
        anchor = int(self.max_vis * 0.68)
        top_l = min(max(0, act_l - anchor), max(0, len(CODE_LINES) - self.max_vis))

        # Gutter
        arr[self.header_h + self.tab_h:HEIGHT - self.status_h, :self.gutter_w, :] = (13, 11, 22)
        arr[self.header_h + self.tab_h:HEIGHT - self.status_h, self.gutter_w - 2:self.gutter_w, :] = (38, 28, 56)

        # Blit visible syntax-highlighted lines
        for row in range(self.max_vis):
            li = top_l + row
            if li >= len(CODE_LINES) or li > act_l:
                break
            y0 = self.code_top + row * self.line_h
            y1 = y0 + self.line_h
            if y1 > self.code_bot:
                break
            if li == act_l:
                arr[y0:y1, self.gutter_w:, :] = (24, 18, 38)
                ex = min(self.line_w, max(0, self.pad_x + int(round(self.font_code.getlength(CODE_LINES[li][:act_c])))))
                if ex > 0:
                    strip = self.strips[li][:, :ex, :]
                    mask = np.max(strip, axis=2) > 20
                    arr[y0:y1, self.gutter_w:self.gutter_w + ex, :][mask] = strip[mask]
                if t < CODE_END + 0.12 or (int(t * 3.5) % 2 == 0):
                    cx0 = self.gutter_w + ex
                    arr[y0 + 4:y1 - 4, cx0:min(WIDTH, cx0 + 4), :] = (255, 112, 162)
            else:
                arr[y0:y1, self.gutter_w:, :] = self.strips[li]

        img = Image.fromarray(arr, mode="RGB")
        img = self._draw_chrome(img, act_l, act_c, t)
        d = ImageDraw.Draw(img)

        # Line numbers
        for row in range(self.max_vis):
            li = top_l + row
            if li >= len(CODE_LINES) or li > act_l:
                break
            y0 = self.code_top + row * self.line_h + 4
            col = (255, 132, 174) if li == act_l else (92, 82, 128)
            d.text((16, y0), f"{li + 1:3d}", font=self.font_code, fill=col)

        # Slide-up PowerShell Terminal (TERM_SLIDE_START -> DURATION)
        if t >= TERM_SLIDE_START:
            slide = _ease_out_cubic(min(1.0, (t - TERM_SLIDE_START) / TERM_SLIDE_DUR))
            term_h = int(HEIGHT * 0.44)
            y_target = HEIGHT - self.status_h - term_h
            ty0 = int(HEIGHT - (HEIGHT - y_target) * slide)
            ty1 = ty0 + term_h

            # Dim code editor behind terminal slightly via alpha_composite
            base = img.convert("RGBA")
            ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            od.rectangle([0, 0, WIDTH, HEIGHT], fill=(4, 2, 10, int(115 * slide)))

            # Terminal shadow + panel
            od.rectangle([0, ty0 - 10, WIDTH, ty0], fill=(255, 68, 128, int(45 * slide)))
            od.rectangle([0, ty0, WIDTH, ty1], fill=(10, 8, 18, 252))
            od.line([0, ty0, WIDTH, ty0], fill=(255, 92, 148, 240), width=3)

            # Terminal header
            th_h = 56
            od.rectangle([0, ty0, WIDTH, ty0 + th_h], fill=(18, 14, 30, 255))
            od.line([0, ty0 + th_h, WIDTH, ty0 + th_h], fill=(56, 38, 78, 255), width=2)
            od.text((30, ty0 + 16), "TERMINAL  •  PowerShell", font=self.font_ui, fill=(240, 224, 255, 255))
            od.text((WIDTH - 220, ty0 + 18), "● READY", font=self.font_small,
                    fill=(104, 238, 192, 255) if t < ENTER_TIME else (255, 114, 162, 255))

            # Enter hit highlight pulse (drawn behind command text so RGBA Draw doesn't overwrite glyphs)
            py_cmd = ty0 + th_h + 38
            if ENTER_TIME <= t < ENTER_FLASH_END:
                fp = 1.0 - (t - ENTER_TIME) / (ENTER_FLASH_END - ENTER_TIME)
                od.rectangle(
                    [0, py_cmd - 10, WIDTH, py_cmd + 40],
                    fill=(int(10 + 78 * fp), int(8 + 20 * fp), int(18 + 38 * fp), 252),
                )

            # Command prompt + typed .\run_gpu.bat
            prompt = "PS C:\\Nocturne> "
            od.text((32, py_cmd), prompt, font=self.font_term, fill=(130, 222, 255, 255))
            px = 32 + int(round(self.font_term.getlength(prompt)))

            t_ev_i = int(np.searchsorted(self.term_times, t, side="right")) - 1
            cmd_col = 0 if t_ev_i < 0 else self.term_events[t_ev_i][1]
            typed_cmd = TERMINAL_CMD[:cmd_col]
            if typed_cmd:
                od.text((px, py_cmd), typed_cmd, font=self.font_term, fill=(255, 222, 142, 255))
                px += int(round(self.font_term.getlength(typed_cmd)))

            # Blinking block cursor before Enter is pressed
            if t < ENTER_TIME and (t >= TERM_CMD_START or int(t * 4.0) % 2 == 0):
                od.rectangle([px + 3, py_cmd + 2, px + 17, py_cmd + 29], fill=(255, 108, 158, 240))

            # Execution log lines appearing briskly after Enter
            ly = py_cmd + 62
            for t_log, log_txt, log_rgb in TERMINAL_LOGS:
                if t >= t_log:
                    la = int(min(1.0, (t - t_log) / 0.06) * 255)
                    od.text((34, ly), log_txt, font=self.font_log, fill=(*log_rgb, la))
                ly += 44

            img = Image.alpha_composite(base, ov).convert("RGB")

        out = np.asarray(img, dtype=np.float32) * self.fx_mask

        # Cinematic launch transition (TRANS_START -> DURATION): subtle zoom + crimson-gold flash -> obsidian black
        if t >= TRANS_START:
            u = min(1.0, (t - TRANS_START) / (DURATION - TRANS_START))
            # Gentle zoom punch into the launching screen
            zoom = 1.0 + 0.14 * _ease_in_cubic(u)
            cw = int(WIDTH / zoom)
            ch = int(HEIGHT / zoom)
            x0 = (WIDTH - cw) // 2
            y0 = (HEIGHT - ch) // 2
            cropped = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).crop((x0, y0, x0 + cw, y0 + ch))
            out = np.asarray(cropped.resize((WIDTH, HEIGHT), Image.BILINEAR), dtype=np.float32)

            # Brief energetic flash peaking at u=0.35 then fading cleanly into dark obsidian (#020105)
            flash = math.exp(-((u - 0.30) ** 2) / (2.0 * 0.14 ** 2)) * 120.0
            out[:, :, 0] += flash * 1.00
            out[:, :, 1] += flash * 0.42
            out[:, :, 2] += flash * 0.68

            # Final smooth dip to obsidian matching frame 0 of hasil_gpu_v5.mp4
            fade_end = 1.0 - _ease_in_cubic(max(0.0, (u - 0.38) / 0.62))
            target_bg = np.array([2.0, 1.0, 5.0], dtype=np.float32)[None, None, :]
            out = out * fade_end + target_bg * (1.0 - fade_end)

        return np.clip(out, 0, 255).astype(np.uint8)


def _has_amf(ffmpeg_exe: str) -> bool:
    return "h264_amf" in subprocess.run([ffmpeg_exe, "-encoders"], capture_output=True, text=True).stdout


def main() -> None:
    folder = os.path.dirname(os.path.abspath(__file__))
    out_mp4 = os.path.join(folder, OUTPUT_MP4)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    renderer = CodingIntroRenderer()
    use_amf = _has_amf(ffmpeg_exe)

    print(f"Rendering {OUTPUT_MP4} ({WIDTH}x{HEIGHT} @ {FPS} FPS, {DURATION:.1f}s) via {'h264_amf' if use_amf else 'libx264'}...")
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "intro_audio.wav")
        synthesize_audio(wav_path, renderer.code_events, renderer.term_events)

        vcodec = (
            ["-c:v", "h264_amf", "-quality", "quality", "-rc", "vbr_peak",
             "-b:v", "22M", "-maxrate", "34M", "-pix_fmt", "yuv420p"]
            if use_amf
            else ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        )
        cmd = [
            ffmpeg_exe, "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24",
            "-r", str(FPS), "-i", "-",
            "-i", wav_path,
            *vcodec,
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{DURATION:.3f}", "-shortest", "-movflags", "+faststart",
            out_mp4,
        ]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(TOTAL_FRAMES):
                proc.stdin.write(renderer.render_frame(i).tobytes())
                if (i + 1) % 180 == 0 or i + 1 == TOTAL_FRAMES:
                    el = time.perf_counter() - t0
                    print(f"  Progress: {i + 1:3d}/{TOTAL_FRAMES} ({(i + 1) * 100.0 / TOTAL_FRAMES:5.1f}%) | {el:4.1f}s")
            proc.stdin.close()
        except Exception:
            proc.kill()
            proc.wait(timeout=3)
            raise
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg gagal (exit {ret})")
        print(f"Selesai! {out_mp4} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
