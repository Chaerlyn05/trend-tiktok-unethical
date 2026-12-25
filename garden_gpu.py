"""Nocturne Corridor GPU — Full HD 1080x1920 @ 120 FPS (AMD RX 6700 XT).

Real-time OpenGL 3.3 / ModernGL shader renderer with:
  - Volumetric domain-warped nebula smoke & god-rays
  - 4,000+ dense 3D curved-tunnel flowers (4x helix vortex) with DoF bokeh
  - Multi-pass separable HDR Gaussian bloom (RGBA16F)
  - Per-pixel radial motion blur & chromatic aberration on bass/drops
  - ACES filmic tone mapping, CRT scanlines, triple-rim shockwave rings
  - Hardware-accelerated H.264 encoding via AMD AMF (fallback: libx264)

Usage:
    python garden_gpu.py                 # Play hasil_gpu_v5.mp4 if exists, else render
    python garden_gpu.py --render        # Force re-render hasil_gpu_v5.mp4
    python garden_gpu.py --preview       # Save Full HD PNG samples to ./previews/
    python garden_gpu.py --fps 60        # Custom FPS (default: 120)
    python garden_gpu.py --title "SONG" --artist "ARTIST"  # Custom title card
    python garden_gpu.py --no-play       # Render without opening the player
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
import time
from typing import List, Optional, Tuple

import imageio_ffmpeg
import moderngl
import numpy as np
from PIL import Image, ImageDraw
from pygments import lex
from pygments.lexers import PythonLexer

import garden_unethical as core

WIDTH = 1080
HEIGHT = 1920
GARDEN_H = 1248          # Top ~65% GPU 3D flower corridor
CODE_H = HEIGHT - GARDEN_H  # Bottom ~35% live source code
DEFAULT_FPS = 120
DURATION = core.DURATION
FADE_OUT_SEC = core.FADE_OUT_SEC
OUTPUT_MP4 = "hasil_gpu_v5.mp4"
NEAR_Z = 0.70
FAR_Z = 60.0
BASE_FOV = 960.0
SEED = core.SEED

# ---------------------------------------------------------------------------
# GLSL Shaders (OpenGL 3.3 Core)
# ---------------------------------------------------------------------------

QUAD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform float u_time;
uniform float u_cam_z;
uniform float u_drama;
uniform float u_pulse;
uniform float u_bright;
uniform float u_flash;
uniform float u_aspect;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = rot * p * 2.05;
        a *= 0.5;
    }
    return v;
}

void main() {
    vec2 p = (v_uv - 0.5) * vec2(u_aspect * 2.0, 2.0);
    float r = length(p);
    float ang = atan(p.y, p.x);

    // Deep obsidian-to-velvet-plum vertical gradient
    vec3 col = mix(vec3(0.008, 0.004, 0.018), vec3(0.036, 0.010, 0.052), 1.0 - v_uv.y);

    // Domain-warped nebula tunnel smoke flowing from vanishing point
    vec2 q = vec2(cos(ang * 2.0 + r * 1.4 - u_time * 0.12),
                  sin(ang * 2.0 - r * 1.2 + u_time * 0.10)) * 0.85;
    float n1 = fbm(p * 1.45 + q * 0.6 + vec2(0.0, -u_cam_z * 0.03));
    float n2 = fbm(p * 2.40 - n1 * 0.9 + vec2(u_time * 0.09, -u_time * 0.07));
    float mist = pow(clamp(n2 * 1.15, 0.0, 1.0), 2.1);

    // Pitch-reactive color palette: dark -> crimson/indigo, bright -> rose/gold/cyan
    vec3 c_dark = vec3(0.46, 0.05, 0.66);
    vec3 c_warm = vec3(0.95, 0.24, 0.44);
    vec3 c_gold = vec3(1.00, 0.64, 0.30);
    vec3 mood = mix(c_dark, c_warm, 0.45 + 0.45 * u_bright);
    mood = mix(mood, c_gold, u_flash * 0.55 + u_bright * 0.14);

    col += mood * mist * (0.034 + 0.058 * u_drama + 0.028 * u_pulse);

    // Subtle volumetric god-rays radiating smoothly from the vanishing point
    float ray_wave = sin(ang * 9.0 + u_time * 0.35 + fbm(vec2(ang * 2.5, u_time * 0.18)) * 3.0);
    float ray_mask = smoothstep(0.35, 1.0, ray_wave) * exp(-r * 2.4) * smoothstep(0.0, 0.30, r);
    float ray_gain = 0.010 + 0.024 * u_drama + 0.026 * u_pulse + 0.068 * u_flash;
    col += mix(mood, vec3(1.0, 0.56, 0.50), 0.22) * ray_mask * ray_gain;

    // Deep portal glow at tunnel center (crisp & clean, zero center haze)
    float portal = exp(-r * r * 7.2) * (0.022 + 0.042 * u_drama + 0.036 * u_pulse + 0.12 * u_flash);
    col += mix(mood, vec3(1.0, 0.48, 0.44), 0.25 + 0.30 * u_flash) * portal;

    fragColor = vec4(col, 1.0);
}
"""

PTS_VERT = """
#version 330 core
in vec2 in_pos;        // Screen pixel coords (0..WIDTH, 0..GARDEN_H)
in vec3 in_col;        // Linear HDR RGB
in float in_alpha;     // Base alpha / intensity
in float in_size;      // DoF bokeh point diameter in pixels

uniform vec2 u_res;
out vec3 v_col;
out float v_alpha;
out float v_bokeh;

void main() {
    vec2 ndc = (in_pos / u_res) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = clamp(in_size, 1.2, 16.0);
    v_col = in_col;
    // Physically conserve energy as point sprites grow into soft bokeh discs
    float area_norm = 1.0 / (0.50 + (in_size * 0.26) * (in_size * 0.26));
    v_alpha = in_alpha * area_norm;
    v_bokeh = smoothstep(2.8, 10.5, in_size);
}
"""

PTS_FRAG = """
#version 330 core
in vec3 v_col;
in float v_alpha;
in float v_bokeh;
out vec4 fragColor;

void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d) * 2.0;
    if (r > 1.0) discard;

    // Crisp luminous dot when in focus, soft ringed bokeh disc when defocused
    float sharp = exp(-r * r * 3.8);
    float disc = smoothstep(1.0, 0.55, r) * (0.68 + 0.42 * smoothstep(0.55, 0.86, r));
    float shape = mix(sharp, disc, v_bokeh);
    fragColor = vec4(v_col * v_alpha * shape, 1.0);
}
"""

BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_tex;
uniform vec2 u_dir;

void main() {
    vec3 sum = texture(u_tex, v_uv).rgb * 0.227027;
    sum += texture(u_tex, v_uv + u_dir * 1.384615).rgb * 0.316216;
    sum += texture(u_tex, v_uv - u_dir * 1.384615).rgb * 0.316216;
    sum += texture(u_tex, v_uv + u_dir * 3.230769).rgb * 0.070270;
    sum += texture(u_tex, v_uv - u_dir * 3.230769).rgb * 0.070270;
    fragColor = vec4(sum, 1.0);
}
"""

COMP_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene;
uniform sampler2D u_bloom1;
uniform sampler2D u_bloom2;
uniform float u_bloom_str;
uniform float u_blur_str;
uniform float u_chroma;
uniform float u_fade;
uniform float u_tension;
uniform float u_flash;
uniform float u_bright;
uniform float u_pulse;
uniform float u_warp;
uniform float u_time;
uniform float u_height;

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 center = vec2(0.5, 0.5);
    vec2 dir0 = v_uv - center;
    float r0 = length(dir0);

    // Subtle IMAX barrel lens warp with overscan compensation (zero edge stretching!)
    vec2 uv_w = center + dir0 * ((1.0 - u_warp * 0.34) + u_warp * r0 * r0 * 0.65);
    uv_w = clamp(uv_w, 0.001, 0.999);
    vec2 dir = uv_w - center;
    float r = length(dir);

    // Per-pixel radial motion blur (10 taps) driven by tunnel speed & drops
    vec3 col = vec3(0.0);
    float total_w = 0.0;
    for (int i = 0; i < 10; i++) {
        float t = float(i) / 9.0;
        float w = 1.0 - t * 0.65;
        vec2 uv_s = uv_w - dir * (t * u_blur_str * (0.35 + r * 0.95));
        col += texture(u_scene, clamp(uv_s, 0.0, 1.0)).rgb * w;
        total_w += w;
    }
    col /= total_w;

    // Radial chromatic aberration on strong bass hits & drops
    if (u_chroma > 0.0002) {
        vec2 ca = dir * u_chroma;
        float cr = texture(u_scene, clamp(uv_w + ca, 0.0, 1.0)).r;
        float cb = texture(u_scene, clamp(uv_w - ca, 0.0, 1.0)).b;
        col.r = mix(col.r, cr, 0.48);
        col.b = mix(col.b, cb, 0.48);
    }

    // Two-scale HDR separable Gaussian bloom (crisp neon glow, zero washout)
    vec3 b1 = texture(u_bloom1, uv_w).rgb;
    vec3 b2 = texture(u_bloom2, uv_w).rgb;
    col += (b1 * 0.58 + b2 * 0.48) * u_bloom_str;

    // Wet obsidian mirror reflection across lower floor (teamLab museum look)
    // Subtle, wide ripple tint (natural wet glass floor)
    float horizon = 0.245;
    if (uv_w.y < horizon) {
        float depth = (horizon - uv_w.y) / horizon;
        float rip_x = sin(depth * 78.0 - u_time * 4.2 + sin(uv_w.x * 26.0) * 1.3)
                    * (0.0024 + 0.0055 * u_pulse + 0.009 * u_flash) * (0.35 + 0.65 * depth);
        float rip_y = cos(uv_w.x * 34.0 + u_time * 2.5 + depth * 18.0)
                    * (0.0012 + 0.0026 * u_pulse);
        vec2 ref_uv = clamp(vec2(uv_w.x + rip_x, horizon + (horizon - uv_w.y) * 1.25 + rip_y), 0.0, 1.0);
        vec3 refl = texture(u_scene, ref_uv).rgb * 0.62 + texture(u_bloom1, ref_uv).rgb * 0.72;
        float fresnel = smoothstep(0.0, 0.85, depth) * 0.68;
        vec3 water_tint = mix(vec3(0.76, 0.62, 0.96), vec3(1.0, 0.78, 0.72), u_bright);
        col = col * mix(1.0, 0.74, fresnel * 0.65) + refl * water_tint * fresnel;
    }
    // Soft shimmering horizon line on the wet obsidian floor
    float h_line = exp(-abs(uv_w.y - horizon) * 140.0) * (0.032 + 0.075 * u_pulse + 0.11 * u_flash);
    col += mix(vec3(0.88, 0.28, 0.72), vec3(1.0, 0.74, 0.44), u_bright * 0.6 + u_flash * 0.4) * h_line;

    // Anamorphic horizontal lens flare on major drops & strong kicks
    float flare_y = exp(-abs(dir.y) * 92.0);
    float flare_x = exp(-abs(dir.x) * 2.2);
    float flare_amt = u_flash * 0.78 + pow(u_pulse, 4.0) * 0.22;
    vec3 flare_col = mix(vec3(1.0, 0.36, 0.62), vec3(1.0, 0.80, 0.44), u_bright * 0.5 + u_flash * 0.5);
    col += flare_col * flare_y * flare_x * flare_amt;

    // Subtle ruby-gold drop flash & pre-drop tension dim
    vec3 flash_c = vec3(1.0, 0.40 + 0.28 * u_bright, 0.36 + 0.22 * u_bright);
    col += flash_c * u_flash * 0.065;
    col *= (1.0 - 0.24 * u_tension);

    // Digital CRT scanlines (every 3 px)
    float py = v_uv.y * u_height;
    float scan = mix(0.87, 1.0, step(0.5, fract(py / 3.0)));
    col *= scan;

    // Cinematic vignette
    float vig = 1.0 - 0.46 * smoothstep(0.32, 0.96, r0 * 1.15);
    col *= vig;

    // ACES filmic tone mapping + slight film grain anti-banding
    col = aces(col * 0.96) * u_fade;
    float grain = (fract(sin(dot(gl_FragCoord.xy + u_time * 91.7,
                                  vec2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.012;
    col = clamp(col + grain, 0.0, 1.0);
    fragColor = vec4(col, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Dense GPU Tunnel Flower Generator (high point density across 5 species)
# ---------------------------------------------------------------------------


def _build_dense_proto(kind: str, seed_offset: int) -> core.FlowerPrototype:
    """Denser 3D flower head tailored for Full HD 1080x1920 GPU point sprites."""
    rng = np.random.default_rng(SEED + 500 + seed_offset)
    palettes = {
        "crimson_lily":  ((0.50, 0.02, 0.14), (1.00, 0.10, 0.34), (1.00, 0.62, 0.74), (1.00, 0.90, 0.58)),
        "velvet_rose":   ((0.38, 0.02, 0.16), (0.96, 0.10, 0.44), (1.00, 0.58, 0.80), (1.00, 0.88, 0.94)),
        "violet_cosmos": ((0.26, 0.04, 0.56), (0.70, 0.26, 1.00), (0.94, 0.74, 1.00), (1.00, 0.88, 0.50)),
        "moon_orchid":   ((0.04, 0.26, 0.64), (0.18, 0.86, 1.00), (0.86, 0.98, 1.00), (1.00, 0.66, 0.92)),
        "ember_poppy":   ((0.60, 0.06, 0.12), (1.00, 0.36, 0.20), (1.00, 0.80, 0.38), (1.00, 0.95, 0.66)),
    }
    c_deep, c_mid, c_tip, c_core = palettes[kind]
    c_l, o_l, r_l, a_l, k_l = [], [], [], [], []

    def add(cx, cy, cz, ox, oy, oz, col, alp, is_c):
        c_l.append(np.stack([cx, cy, cz], axis=1).astype(np.float32))
        o_l.append(np.stack([ox, oy, oz], axis=1).astype(np.float32))
        r_l.append(col.astype(np.float32))
        a_l.append(alp.astype(np.float32))
        k_l.append(np.full(len(cx), is_c, dtype=bool))

    if kind == "crimson_lily":
        for p in range(6):
            ang = 2.0 * math.pi * p / 6.0
            u = np.repeat(np.linspace(0.05, 1.0, 34), 9)
            v = np.tile(np.linspace(-1.0, 1.0, 9), 34)
            edge = np.abs(v)
            w = np.maximum(0.0, np.sin(u * math.pi)) ** 0.75 * (1.0 - 0.30 * u) * 0.27
            tw = 0.20 * np.sin(u * math.pi * 1.3) * (1.0 if p % 2 == 0 else -1.0)
            r = u * 1.10
            ox = r * np.cos(ang + tw) - v * w * np.sin(ang + tw)
            oy = r * np.sin(ang + tw) + v * w * np.cos(ang + tw)
            oz = -0.28 * np.sin(u * math.pi * 0.9) + 0.16 * (u ** 2.1)
            col = core._lerp_color(c_deep, c_mid, u)
            col = col * (1.0 - 0.50 * edge[:, None] ** 2) + np.asarray(c_tip)[None, :] * (0.50 * edge[:, None] ** 2)
            alp = 0.24 + 0.62 * (edge ** 1.55) + 0.24 * (u > 0.80) + 0.18 * (np.abs(v) < 0.10)
            add(ox * 0.22, oy * 0.22, -0.62 * u + 0.08, ox, oy, oz, col, alp, False)
        for s in range(6):
            ang = 2.0 * math.pi * s / 6.0 + 0.25
            u = np.linspace(0.0, 1.0, 22, dtype=np.float32)
            ox, oy = u * 0.86 * np.cos(ang), u * 0.86 * np.sin(ang)
            oz = -0.45 * np.sin(u * math.pi * 0.85)
            add(ox * 0.15, oy * 0.15, -0.5 * u, ox, oy, oz,
                core._lerp_color(c_mid, c_core, u), 0.28 + 0.45 * u, True)
            tx = ox[-1] + rng.normal(0.0, 0.025, 14)
            ty = oy[-1] + rng.normal(0.0, 0.025, 14)
            tz = oz[-1] + rng.normal(0.0, 0.025, 14)
            add(tx * 0.15, ty * 0.15, np.full(14, -0.52), tx, ty, tz,
                np.tile(np.asarray(c_core), (14, 1)), np.full(14, 0.72), True)
    elif kind == "velvet_rose":
        golden = 2.3999632297
        for p in range(20):
            frac = p / 19.0
            ang = p * golden
            layer_r = 0.16 + 0.86 * (frac ** 0.90)
            arc = 1.48 + 0.42 * (1.0 - frac)
            u = np.repeat(np.linspace(0.32, 1.0, 8), 16)
            v = np.tile(np.linspace(-1.0, 1.0, 16), 8)
            th = ang + v * arc * 0.55
            rad = layer_r * u * (1.0 - 0.18 * v ** 2)
            ox, oy = rad * np.cos(th), rad * np.sin(th)
            oz = -0.36 * (1.0 - frac) + 0.12 * (u ** 2) * frac
            edge = (u > 0.88).astype(np.float32)
            col = core._lerp_color(c_deep, c_mid, np.full_like(u, 0.62 * frac + 0.38 * u))
            col = col * (1.0 - 0.54 * edge[:, None]) + np.asarray(c_tip)[None, :] * (0.54 * edge[:, None])
            alp = 0.20 + 0.56 * edge + 0.14 * (1.0 - np.abs(v))
            add(ox * 0.28, oy * 0.28, oz - 0.36 * u, ox, oy, oz, col, alp, frac < 0.30)
    elif kind == "violet_cosmos":
        for p in range(8):
            ang = 2.0 * math.pi * p / 8.0
            u = np.repeat(np.linspace(0.15, 1.0, 24), 10)
            v = np.tile(np.linspace(-1.0, 1.0, 10), 24)
            notch = 1.0 - 0.07 * np.cos(v * math.pi * 2.0) * (u ** 3)
            w = np.maximum(0.0, np.sin(u * math.pi * 0.92)) ** 0.72 * 0.31 * notch
            ox = u * notch * np.cos(ang) - v * w * np.sin(ang)
            oy = u * notch * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.14 * np.sin(u * math.pi)
            edge = np.abs(v)
            col = core._lerp_color(c_deep, c_mid, u ** 0.82)
            col = col * (1.0 - 0.48 * edge[:, None] ** 2) + np.asarray(c_tip)[None, :] * (0.48 * edge[:, None] ** 2)
            alp = 0.20 + 0.54 * (edge ** 1.45) + 0.26 * (u > 0.85)
            add(ox * 0.20, oy * 0.20, -0.58 * u, ox, oy, oz, col, alp, False)
        idx = np.arange(96, dtype=np.float32)
        rr, aa = np.sqrt((idx + 0.5) / 96.0) * 0.23, idx * 2.3999632
        ox, oy, oz = rr * np.cos(aa), rr * np.sin(aa), -0.06 * (1.0 - rr / 0.23)
        add(ox * 0.3, oy * 0.3, oz - 0.24, ox, oy, oz,
            core._lerp_color((0.95, 0.58, 0.20), c_core, rr / 0.23), np.full(96, 0.58), True)
    elif kind == "moon_orchid":
        for ang, rm, wm in [(0.0, 1.0, 0.34), (2.094, 0.96, 0.32), (4.188, 0.96, 0.32), (1.047, 0.88, 0.48), (5.236, 0.88, 0.48)]:
            u = np.repeat(np.linspace(0.13, 1.0, 26), 10)
            v = np.tile(np.linspace(-1.0, 1.0, 10), 26)
            w = np.maximum(0.0, np.sin(u * math.pi)) ** 0.78 * wm
            ox = u * rm * np.cos(ang) - v * w * np.sin(ang)
            oy = u * rm * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.18 * np.sin(u * math.pi * 0.85)
            edge = np.abs(v)
            col = core._lerp_color(c_deep, c_mid, u ** 0.76)
            col = col * (1.0 - 0.54 * edge[:, None] ** 1.7) + np.asarray(c_tip)[None, :] * (0.54 * edge[:, None] ** 1.7)
            alp = 0.22 + 0.56 * (edge ** 1.45) + 0.26 * (u > 0.86)
            add(ox * 0.20, oy * 0.20, -0.56 * u, ox, oy, oz, col, alp, False)
        u, a = rng.uniform(0.0, 1.0, 80), rng.uniform(0.0, 2.0 * math.pi, 80)
        ox, oy, oz = np.cos(a) * np.sqrt(u) * 0.22, np.sin(a) * np.sqrt(u) * 0.26 + 0.10, -0.10 * (1.0 - u)
        add(ox * 0.25, oy * 0.25, oz - 0.24, ox, oy, oz,
            core._lerp_color((0.68, 0.18, 0.78), c_core, u), np.full(80, 0.54), True)
    else:  # ember_poppy
        for p in range(5):
            ang = 2.0 * math.pi * p / 5.0
            u = np.repeat(np.linspace(0.14, 1.0, 24), 10)
            v = np.tile(np.linspace(-1.0, 1.0, 10), 24)
            rf = 1.0 + 0.08 * np.sin(v * math.pi * 3.0) * u
            w = np.maximum(0.0, np.sin(u * math.pi * 0.88)) ** 0.65 * 0.45 * rf
            ox = u * rf * np.cos(ang) - v * w * np.sin(ang)
            oy = u * rf * np.sin(ang) + v * w * np.cos(ang)
            oz = -0.26 * (u ** 1.6)
            edge = np.abs(v)
            col = core._lerp_color(c_deep, c_mid, u ** 0.82)
            col = col * (1.0 - 0.52 * u[:, None] ** 3) + np.asarray(c_tip)[None, :] * (0.52 * u[:, None] ** 3)
            alp = 0.22 + 0.50 * (edge ** 1.4) + 0.34 * (u > 0.84)
            add(ox * 0.20, oy * 0.20, -0.58 * u, ox, oy, oz, col, alp, False)
        ang = np.linspace(0.0, 2.0 * math.pi, 88, endpoint=False)
        rr = 0.13 + 0.12 * rng.uniform(0.0, 1.0, 88)
        ox, oy, oz = rr * np.cos(ang), rr * np.sin(ang), np.full(88, -0.10)
        add(ox * 0.2, oy * 0.2, oz - 0.25, ox, oy, oz,
            core._lerp_color((1.0, 0.46, 0.16), c_core, rng.uniform(0.0, 1.0, 88)),
            np.full(88, 0.60), True)

    return core.FlowerPrototype(
        closed_xyz=np.concatenate(c_l, axis=0),
        open_xyz=np.concatenate(o_l, axis=0),
        rgb=np.concatenate(r_l, axis=0),
        alpha=np.concatenate(a_l, axis=0),
        is_core=np.concatenate(k_l, axis=0),
    )


# ---------------------------------------------------------------------------
# Full HD Bottom Code Terminal (1080x672)
# ---------------------------------------------------------------------------


class GPUCodeTerminal:
    def __init__(self, source_path: str, gpu_label: str = "OpenGL GPU") -> None:
        with open(source_path, "r", encoding="utf-8") as fh:
            raw_lines = fh.read().splitlines()

        self.gpu_label = gpu_label
        self.header_h = 38
        self.line_h = 22
        self.font = core.find_mono_font(15)
        self.font_hdr = core.find_mono_font(15, bold=True)
        self.gutter_w = 62
        self.pad_x = 12
        self.code_y = self.header_h + 10
        self.max_vis = (CODE_H - self.code_y - 6) // self.line_h
        cw = max(8, self.font.getbbox("M")[2] - self.font.getbbox("M")[0])
        max_c = (WIDTH - self.gutter_w - self.pad_x * 2) // cw
        self.lines = [ln if len(ln) <= max_c else ln[:max_c - 1] + "…" for ln in raw_lines]
        self.n_lines = len(self.lines)

        self.cum = np.zeros(self.n_lines + 1, dtype=np.int32)
        for i, ln in enumerate(self.lines):
            self.cum[i + 1] = self.cum[i] + max(1, len(ln))
        self.total_chars = int(self.cum[-1])
        self.finish_sec = DURATION - 1.6

        self.bg = np.array([7, 6, 13], dtype=np.uint8)
        self.line_w = WIDTH - self.gutter_w
        self.strips: List[np.ndarray] = []
        self._prerender("\n".join(self.lines))
        self.scan = np.ones((CODE_H, 1, 1), dtype=np.float32)
        self.scan[::3, :, :] = 0.92

    def _prerender(self, text: str) -> None:
        spans: List[List[Tuple[str, Tuple[int, int, int]]]] = [[]]
        for tok, val in lex(text, PythonLexer()):
            col = core._token_color(tok)
            parts = val.split("\n")
            for idx, part in enumerate(parts):
                if part:
                    spans[-1].append((part, col))
                if idx < len(parts) - 1:
                    spans.append([])
        while len(spans) < self.n_lines:
            spans.append([])
        for i in range(self.n_lines):
            img = Image.new("RGB", (self.line_w, self.line_h), tuple(self.bg))
            d = ImageDraw.Draw(img)
            x = self.pad_x
            for s, c in spans[i]:
                d.text((x, 2), s, font=self.font, fill=c)
                x += int(round(self.font.getlength(s)))
            self.strips.append(np.asarray(img, dtype=np.uint8))

    def render(self, t: float, pulse: float, drama: float, bright: float) -> np.ndarray:
        panel = np.empty((CODE_H, WIDTH, 3), dtype=np.uint8)
        panel[:, :, :] = self.bg
        frac = min(1.0, max(0.0, t / self.finish_sec))
        typed = int(round(frac * self.total_chars))
        if typed >= self.total_chars:
            act_l, act_c = self.n_lines - 1, len(self.lines[-1])
        else:
            act_l = max(0, min(self.n_lines - 1, int(np.searchsorted(self.cum, typed, side="right")) - 1))
            act_c = min(len(self.lines[act_l]), typed - int(self.cum[act_l]))
        top = min(max(0, act_l - int(self.max_vis * 0.72)), max(0, self.n_lines - self.max_vis))

        panel[:, :self.gutter_w, :] = (12, 10, 21)
        panel[:, self.gutter_w - 1:self.gutter_w, :] = (
            int(38 + 30 * pulse), int(28 + 20 * bright), int(56 + 34 * pulse),
        )
        hdr = Image.fromarray(panel, mode="RGB")
        d = ImageDraw.Draw(hdr)
        d.rectangle([0, 0, WIDTH, self.header_h], fill=(16, 13, 28))
        d.line([0, self.header_h, WIDTH, self.header_h], fill=(58, 36, 82), width=2)
        for ci, col in enumerate(((255, 76, 114), (255, 190, 92), (102, 214, 188))):
            cx = 22 + ci * 20
            d.ellipse([cx - 5, 14, cx + 5, 24], fill=col)
        d.text((88, 10), f"garden_gpu.py  •  GLSL {self.gpu_label}", font=self.font_hdr, fill=(218, 204, 244))
        st = f"LN {act_l + 1:04d}/{self.n_lines:04d}   {int(round(frac * 100)):3d}%"
        d.text((WIDTH - int(self.font_hdr.getlength(st)) - 20, 10), st, font=self.font_hdr, fill=(182, 140, 232))
        pw = int(WIDTH * frac)
        if pw > 0:
            bc = (int(min(255, 220 + 35 * pulse)), int(min(255, 62 + 80 * bright + 38 * drama)), int(min(255, 148 + 48 * (1.0 - bright))))
            d.line([0, self.header_h, pw, self.header_h], fill=bc, width=3)

        panel = np.asarray(hdr, dtype=np.uint8).copy()
        for row in range(self.max_vis):
            li = top + row
            if li >= self.n_lines or li > act_l:
                break
            y0, y1 = self.code_y + row * self.line_h, self.code_y + (row + 1) * self.line_h
            if y1 > CODE_H:
                break
            if li == act_l:
                panel[y0:y1, self.gutter_w:, :] = (int(22 + 12 * pulse), int(16 + 7 * bright), int(36 + 14 * pulse))
                ex = min(self.line_w, max(0, self.pad_x + int(round(self.font.getlength(self.lines[li][:act_c])))))
                if ex > 0:
                    strip = self.strips[li][:, :ex, :]
                    m = np.max(strip, axis=2) > 20
                    panel[y0:y1, self.gutter_w:self.gutter_w + ex, :][m] = strip[m]
                if (int(t * 3.2) % 2 == 0) or frac < 1.0:
                    cx0 = self.gutter_w + ex
                    panel[y0 + 3:y1 - 3, cx0:min(WIDTH, cx0 + 3), :] = (255, 118, 166)
            else:
                panel[y0:y1, self.gutter_w:, :] = self.strips[li]

        out = Image.fromarray(panel, mode="RGB")
        d = ImageDraw.Draw(out)
        for row in range(self.max_vis):
            li = top + row
            if li >= self.n_lines or li > act_l:
                break
            d.text((10, self.code_y + row * self.line_h + 2), f"{li + 1:4d}",
                   font=self.font, fill=(255, 130, 168) if li == act_l else (96, 86, 132))
        return np.clip(np.asarray(out, dtype=np.float32) * self.scan, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Hyper Speed, Big Piano Chord Strike Detector & 4,000+ Flower Corridor
# ---------------------------------------------------------------------------


def detect_piano_strikes(ffmpeg_exe: str, mp3_path: str) -> np.ndarray:
    """Detect exact big piano/chord strike timestamps near 7,14,21,28,35,43,50s."""
    import subprocess as sp
    from scipy.signal import butter, sosfiltfilt

    sr = core.SAMPLE_RATE
    cmd = [ffmpeg_exe, "-v", "error", "-i", mp3_path, "-t", f"{DURATION:.3f}",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    y = np.frombuffer(sp.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
    yp = sosfiltfilt(butter(4, [90, 1800], btype="band", fs=sr, output="sos"), y)
    fps_p = 100
    hop = sr // fps_p
    n = int(DURATION * fps_p)
    ep = np.array([
        math.sqrt(float(np.mean(yp[i * hop:min(len(yp), (i + 1) * hop)] ** 2)) + 1e-12)
        for i in range(n)
    ], dtype=np.float32)
    atk = np.maximum(0.0, np.diff(ep, prepend=ep[0]))

    strikes = []
    for target in (7.0, 14.0, 21.0, 28.0, 35.0, 43.0, 50.0):
        i0, i1 = max(0, int((target - 0.85) * fps_p)), min(n, int((target + 0.85) * fps_p))
        bi = i0 + int(np.argmax(atk[i0:i1]))
        strikes.append(bi / float(fps_p))
    return np.array(strikes, dtype=np.float32)


def enhance_hyper_features(feat: core.AudioFeatures, piano_strikes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Boost tunnel velocity (~1.45x faster) and create massive piano-strike envelopes."""
    n = feat.total_frames
    fps = feat.fps
    dt = 1.0 / float(fps)

    piano_pulse = np.zeros(n, dtype=np.float32)
    for st in piano_strikes:
        pk = int(round(float(st) * fps))
        span = int(round(0.85 * fps))
        for k in range(span):
            idx = pk + k
            if idx >= n:
                break
            val = math.exp(-(k * dt) / 0.24)
            if val > piano_pulse[idx]:
                piano_pulse[idx] = val

    # Faster, more thrilling tunnel speed curve with explosive piano-strike whips
    cam_speed = np.zeros(n, dtype=np.float32)
    cam_z = np.zeros(n, dtype=np.float32)
    z_acc = 0.0
    for i in range(n):
        t = i * dt
        d_c = float(feat.drama[i]) ** 1.32
        if t < feat.intro_hit_t + 0.5:
            base_v = 2.0 + 0.9 * (t / max(feat.intro_hit_t + 0.5, 1.0))
        elif t < feat.main_drop_t - 0.55:
            p = (t - (feat.intro_hit_t + 0.5)) / max(0.5, (feat.main_drop_t - 0.55 - (feat.intro_hit_t + 0.5)))
            base_v = 4.6 + 8.8 * core.ease_out_cubic(p)
        elif t < feat.main_drop_t:
            p = (t - (feat.main_drop_t - 0.55)) / 0.55
            base_v = 13.4 - 6.8 * p
        elif t < 53.0:
            base_v = 11.8 + 15.6 * d_c
        else:
            base_v = 12.2 * max(0.18, 1.0 - (t - 53.0) / 2.0)

        surge = (
            6.5 * float(feat.beat_pulse[i])
            + 5.2 * float(feat.impact_flash[i])
            + 9.5 * float(piano_pulse[i])
        ) * (0.32 + 0.68 * float(feat.drama[i]))
        if t < feat.intro_hit_t - 0.1:
            surge *= 0.25
        v = max(1.6, base_v + surge)
        cam_speed[i] = v
        cam_z[i] = z_acc
        z_acc += v * dt

    feat.cam_speed = cam_speed
    feat.cam_z = cam_z
    feat.impact_flash = np.clip(feat.impact_flash + 0.72 * piano_pulse, 0.0, 1.25).astype(np.float32)

    # Inject triple-strength golden shockwave events on every big piano chord strike
    extra = np.array([[float(st), 1.65] for st in piano_strikes], dtype=np.float32)
    if len(feat.ring_events) > 0:
        all_r = np.vstack([feat.ring_events, extra])
    else:
        all_r = extra
    all_r = all_r[np.argsort(all_r[:, 0])]
    merged = []
    for rt, rs in all_r:
        if merged and abs(float(rt) - merged[-1][0]) < 0.30:
            if float(rs) > merged[-1][1]:
                merged[-1] = (float(rt), float(rs))
        else:
            merged.append((float(rt), float(rs)))
    feat.ring_events = np.array(merged, dtype=np.float32)
    return piano_strikes, piano_pulse


# Shared 3D corkscrew helix geometry (Quadruple "stretched mosquito-coil" vortex!)
HELIX_STRANDS = 4
HELIX_TWIST = 0.245      # Radians per unit z (~1 full coil turn every 25.6 z)
HELIX_BASE_R = 4.18      # Extra-wide clean opening so 4,000+ blooms stay crisp!
HELIX_ASPECT_X = 0.88
HELIX_ASPECT_Y = 1.22


def helix_radius(z: float, strand: int) -> float:
    return HELIX_BASE_R + 0.50 * math.sin(z * 0.082 + strand * (math.pi * 0.5))


def build_hyper_flowers(feat: core.AudioFeatures) -> Tuple[List[core.TunnelFlower], List[Tuple[int, float, float]]]:
    """Populate 4,000+ flowers: 4 dense corkscrew helix garlands + lush outer canyon."""
    kinds = ["crimson_lily", "velvet_rose", "violet_cosmos", "moon_orchid", "ember_poppy"]
    strand_kinds = [
        ("crimson_lily", "velvet_rose"),
        ("violet_cosmos", "moon_orchid"),
        ("ember_poppy", "crimson_lily"),
        ("moon_orchid", "violet_cosmos"),
    ]
    rng = np.random.default_rng(SEED + 2027)
    raw_items: List[Tuple[float, core.TunnelFlower, Tuple[int, float, float]]] = []

    def make_stem(hx: float, hy: float, hz: float, ax: float, ay: float, az: float, tint):
        t = np.linspace(0.0, 1.0, 24, dtype=np.float32)
        mt = 1.0 - t
        p0, p3 = np.array([ax, ay, az], dtype=np.float32), np.array([hx, hy, hz], dtype=np.float32)
        mid = 0.5 * (p0 + p3)
        bend = np.array([rng.uniform(-0.30, 0.30), rng.uniform(0.12, 0.48), rng.uniform(-0.25, 0.25)], dtype=np.float32)
        p1, p2 = mid - (p3 - p0) * 0.22 + bend * 0.6, mid + (p3 - p0) * 0.22 - bend * 0.3
        pts = ((mt ** 3)[:, None] * p0 + 3 * (mt ** 2 * t)[:, None] * p1
               + 3 * (mt * t ** 2)[:, None] * p2 + (t ** 3)[:, None] * p3)
        return pts.astype(np.float32), core._lerp_color((0.08, 0.24, 0.24), tint, t), (0.30 + 0.44 * t).astype(np.float32)

    tints = {
        "crimson_lily": (0.28, 0.58, 0.46), "velvet_rose": (0.24, 0.62, 0.48),
        "violet_cosmos": (0.28, 0.54, 0.78), "moon_orchid": (0.22, 0.68, 0.76), "ember_poppy": (0.42, 0.58, 0.38),
    }

    idx_intro = min(feat.total_frames - 1, int(round(feat.intro_hit_t * feat.fps)))
    idx_drop = min(feat.total_frames - 1, int(round(feat.main_drop_t * feat.fps)))
    z_intro, z_drop, total_len = float(feat.cam_z[idx_intro]), float(feat.cam_z[idx_drop]), float(feat.cam_z[-1])

    # Hero crimson spider lily dead-center at ~4.0s
    hero_z = max(20.0, z_intro + 9.8)
    hcx, hcy = core.tunnel_center(hero_z)
    hb = core._orient_basis(np.array([0.04, -0.04, 1.0], dtype=np.float32), 0.14)
    hs_pts, hs_col, hs_alp = make_stem(hcx, hcy - 0.12, hero_z, hcx + 0.25, hcy + 4.4, hero_z + 1.6, tints["crimson_lily"])
    raw_items.append((
        hero_z,
        core.TunnelFlower("crimson_lily", hero_z, hcx, hcy - 0.12, 2.75, hb, 0.10, 0.85, 0.0, True, hs_pts, hs_col, hs_alp),
        (-1, 0.0, 0.0),
    ))

    max_z = total_len + FAR_Z

    # 1. QUADRUPLE 3D CORKSCREW HELIX GARLANDS (~1,750+ dense spiral blossoms!)
    hz_cur = hero_z + 7.0
    coil_idx = 0
    while hz_cur < max_z:
        dz_helix = 3.1 if hz_cur < z_drop else 2.5
        for st in range(HELIX_STRANDS):
            fz = hz_cur + st * 0.72
            if fz >= max_z:
                continue
            cx, cy = core.tunnel_center(fz)
            rad = helix_radius(fz, st)
            th0 = fz * HELIX_TWIST + st * (2.0 * math.pi / HELIX_STRANDS)
            wx = cx + math.cos(th0) * rad * HELIX_ASPECT_X
            wy = cy + math.sin(th0) * rad * HELIX_ASPECT_Y
            is_accent = (coil_idx % 5 == 0)
            radius = float(rng.uniform(1.48, 2.00)) if is_accent else float(rng.uniform(0.76, 1.18))
            basis = core._orient_basis(np.array([(cx - wx) * 0.22, (cy - wy) * 0.20, 1.0], dtype=np.float32), th0 * 0.5)
            kind = strand_kinds[st][0 if (coil_idx + st) % 2 == 0 else 1]
            s_pts, s_col, s_alp = make_stem(wx, wy, fz, wx + math.cos(th0) * 0.85, wy + math.sin(th0) * 0.85, fz + 0.5, tints[kind])
            raw_items.append((
                fz,
                core.TunnelFlower(
                    kind=kind, z=fz, wx=wx, wy=wy, radius=radius, basis=basis,
                    sway_amp=0.05, sway_freq=0.9, sway_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                    is_hero=False, stem_xyz=s_pts, stem_rgb=s_col, stem_alpha=s_alp,
                ),
                (st, float(th0), float(rad)),
            ))
        coil_idx += 1
        hz_cur += dz_helix

    # 2. Lush Multi-Layer Outer Canyon Flowers (~1,900+ blooms framing the helices!)
    z = hero_z + 6.0
    while z < max_z:
        if z < z_drop + 4.0:
            dz_step, count_here = float(rng.uniform(1.8, 2.6)), 2
        elif z < z_drop + 220.0:
            dz_step, count_here = float(rng.uniform(1.35, 2.05)), int(rng.choice([2, 3, 3]))
        else:
            dz_step, count_here = float(rng.uniform(1.15, 1.75)), int(rng.choice([3, 3, 4]))

        for _ in range(count_here):
            fz = z + float(rng.uniform(-0.6, 0.6))
            cx, cy = core.tunnel_center(fz)
            theta = (float(rng.uniform(1.10 * math.pi, 1.90 * math.pi)) if rng.random() < 0.30
                     else float(rng.uniform(0.0, 2.0 * math.pi)))
            sr_roll = float(rng.random())
            if sr_roll < 0.42:
                radius, ring_r = float(rng.uniform(0.56, 0.98)), float(rng.uniform(3.75, 5.25))
            elif sr_roll < 0.78:
                radius, ring_r = float(rng.uniform(1.18, 1.88)), float(rng.uniform(4.85, 6.40))
            else:
                radius, ring_r = float(rng.uniform(2.20, 3.55)), float(rng.uniform(5.60, 7.60))

            wx, wy = cx + math.cos(theta) * ring_r * HELIX_ASPECT_X, cy + math.sin(theta) * ring_r * HELIX_ASPECT_Y
            basis = core._orient_basis(np.array([(cx - wx) * 0.19, (cy - wy) * 0.17, 1.0], dtype=np.float32),
                                       float(rng.uniform(0.0, 2.0 * math.pi)))
            ax = wx + math.cos(theta) * float(rng.uniform(1.6, 2.8))
            ay = wy + math.sin(theta) * float(rng.uniform(1.6, 2.8))
            az = fz + float(rng.uniform(0.2, 1.4))
            kind = str(rng.choice(["crimson_lily", "violet_cosmos", "moon_orchid"], p=[0.44, 0.30, 0.26])
                       if fz < z_drop + 8.0 else rng.choice(kinds, p=[0.24, 0.18, 0.22, 0.20, 0.16]))
            s_pts, s_col, s_alp = make_stem(wx, wy, fz, ax, ay, az, tints[kind])
            raw_items.append((
                fz,
                core.TunnelFlower(
                    kind=kind, z=fz, wx=wx, wy=wy, radius=radius, basis=basis,
                    sway_amp=float(rng.uniform(0.06, 0.16)), sway_freq=float(rng.uniform(0.7, 1.4)),
                    sway_phase=float(rng.uniform(0.0, 2.0 * math.pi)), is_hero=False,
                    stem_xyz=s_pts, stem_rgb=s_col, stem_alpha=s_alp,
                ),
                (-1, 0.0, 0.0),
            ))
        z += dz_step

    raw_items.sort(key=lambda item: item[0])
    flowers = [it[1] for it in raw_items]
    helix_meta = [it[2] for it in raw_items]
    return flowers, helix_meta


# ---------------------------------------------------------------------------
# ModernGL Multi-Pass Engine
# ---------------------------------------------------------------------------


def _format_gpu_label(raw_renderer: str) -> str:
    """Shorten OpenGL GL_RENDERER string neatly for the code header bar."""
    name = (raw_renderer or "OpenGL GPU").split("/")[0].strip()
    for prefix in ("AMD Radeon ", "NVIDIA GeForce ", "Intel(R) "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name[:28].strip() or "OpenGL GPU"


class NocturneGPUEngine:
    def __init__(
        self,
        features: core.AudioFeatures,
        source_path: str,
        piano_strikes: Optional[np.ndarray] = None,
        piano_pulse: Optional[np.ndarray] = None,
        title: str = "UNETHICAL",
        artist: str = "FAOUZIA",
    ) -> None:
        self.feat = features
        self.title = title.strip().upper() or "NOCTURNE"
        self.artist = artist.strip().upper()
        self.piano_strikes = piano_strikes if piano_strikes is not None else np.zeros(0, dtype=np.float32)
        self.piano_pulse = piano_pulse if piano_pulse is not None else np.zeros(features.total_frames, dtype=np.float32)
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.gpu_label = _format_gpu_label(self.ctx.info.get("GL_RENDERER", ""))

        # Build dense flower library & quadruple corkscrew helix vortex (4,000+ blooms)
        kinds = ["crimson_lily", "velvet_rose", "violet_cosmos", "moon_orchid", "ember_poppy"]
        self.protos = {k: _build_dense_proto(k, i * 41) for i, k in enumerate(kinds)}
        self.flowers, self.helix_meta = build_hyper_flowers(features)
        self.flower_zs = np.array([f.z for f in self.flowers], dtype=np.float32)
        self.helix_count = sum(1 for m in self.helix_meta if m[0] >= 0)

        # Warp stars (600), flying petals (160), shockwave rings (280 pts/ring)
        rng = np.random.default_rng(SEED + 333)
        ns = 580
        self.st_r = rng.uniform(1.8, 11.5, ns).astype(np.float32)
        self.st_th = rng.uniform(0.0, 2.0 * math.pi, ns).astype(np.float32)
        self.st_z0 = rng.uniform(0.0, FAR_Z, ns).astype(np.float32)
        self.st_base = rng.uniform(0.35, 1.0, ns).astype(np.float32)
        self.st_pal = np.array([
            [1.00, 0.90, 0.98], [0.70, 0.92, 1.00], [1.00, 0.54, 0.78],
            [0.84, 0.58, 1.00], [1.00, 0.88, 0.58],
        ], dtype=np.float32)[rng.integers(0, 5, ns)]

        np_p = 150
        self.pt_r = rng.uniform(1.4, 5.8, np_p).astype(np.float32)
        self.pt_th = rng.uniform(0.0, 2.0 * math.pi, np_p).astype(np.float32)
        self.pt_z0 = rng.uniform(0.0, 42.0, np_p).astype(np.float32)
        self.pt_spin = (rng.uniform(1.8, 4.6, np_p) * rng.choice([-1.0, 1.0], np_p)).astype(np.float32)
        self.pt_ph = rng.uniform(0.0, 2.0 * math.pi, np_p).astype(np.float32)
        self.pt_rgb = np.array([
            [1.00, 0.28, 0.54], [0.88, 0.42, 1.00], [1.00, 0.78, 0.44], [0.40, 0.92, 1.00],
        ], dtype=np.float32)[rng.integers(0, 4, np_p)]
        u = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
        self.petal_u, self.petal_v = u * 0.16, (1.0 - u ** 2) * 0.09
        self.ring_th = np.linspace(0.0, 2.0 * math.pi, 280, endpoint=False, dtype=np.float32)
        self.rib_ang = np.linspace(0.16 * math.pi, 0.84 * math.pi, 72, dtype=np.float32)

        # 3D Spirit Butterflies (24 flapping luminous point-cloud wings)
        nb = 24
        self.bf_r = rng.uniform(0.9, 4.0, nb).astype(np.float32)
        self.bf_r[0] = 0.65
        self.bf_th = rng.uniform(0.0, 2.0 * math.pi, nb).astype(np.float32)
        self.bf_z0 = rng.uniform(2.0, 34.0, nb).astype(np.float32)
        self.bf_z0[0] = 11.5
        self.bf_freq = rng.uniform(7.5, 12.0, nb).astype(np.float32)
        self.bf_ph = rng.uniform(0.0, 2.0 * math.pi, nb).astype(np.float32)
        self.bf_scale = rng.uniform(0.32, 0.58, nb).astype(np.float32)
        self.bf_scale[0] = 0.66
        self.bf_rgb = np.array([
            [1.00, 0.84, 0.48], [0.46, 0.94, 1.00], [1.00, 0.42, 0.72], [0.88, 0.58, 1.00],
        ], dtype=np.float32)[rng.integers(0, 4, nb)]
        self.bf_rgb[0] = np.array([1.00, 0.84, 0.46], dtype=np.float32)
        wt = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        upper_x = np.maximum(0.0, np.sin(wt * math.pi)) ** 0.75 * 1.05
        upper_y = -np.sin(wt * math.pi * 1.15) * 0.72 + (wt - 0.5) * 0.15
        lower_x = np.maximum(0.0, np.sin(wt * math.pi)) ** 0.80 * 0.70
        lower_y = np.sin(wt * math.pi * 0.92) * 0.56 + 0.12
        self.wing_x = np.concatenate([upper_x, upper_x * 0.58, lower_x, lower_x * 0.55]).astype(np.float32)
        self.wing_y = np.concatenate([upper_y, upper_y * 0.62, lower_y, lower_y * 0.62]).astype(np.float32)

        # Precomputed bloom-burst gold/ruby spark directions (260 sparks per piano/drop strike!)
        n_burst = 260
        b_th = rng.uniform(0.0, 2.0 * math.pi, n_burst).astype(np.float32)
        b_rad = rng.uniform(0.35, 1.0, n_burst).astype(np.float32) ** 0.65
        self.burst_dx = np.cos(b_th) * b_rad
        self.burst_dy = np.sin(b_th) * b_rad * 1.18
        self.burst_vz = rng.uniform(0.45, 1.35, n_burst).astype(np.float32)
        self.burst_col = np.array([
            [1.00, 0.82, 0.42], [1.00, 0.42, 0.52], [1.00, 0.94, 0.72], [0.58, 0.92, 1.00],
        ], dtype=np.float32)[rng.integers(0, 4, n_burst)]

        # Dense corkscrew helix coil samples ("stretched mosquito-coil" vine rails)
        self.ribbon_s = np.linspace(1.2, FAR_Z * 0.94, 240, dtype=np.float32)

        # Compile shaders
        self.bg_prog = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BG_FRAG)
        self.pts_prog = self.ctx.program(vertex_shader=PTS_VERT, fragment_shader=PTS_FRAG)
        self.blur_prog = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BLUR_FRAG)
        self.comp_prog = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=COMP_FRAG)

        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.bg_vao = self.ctx.vertex_array(self.bg_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.blur_vao = self.ctx.vertex_array(self.blur_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.comp_vao = self.ctx.vertex_array(self.comp_prog, [(self.quad_vbo, "2f", "in_pos")])

        # Dynamic point cloud buffer (up to 1.15M points/frame for 4,000+ blooms)
        self.max_pts = 1150000
        self.pts_vbo = self.ctx.buffer(reserve=self.max_pts * 7 * 4)
        self.pts_vao = self.ctx.vertex_array(
            self.pts_prog,
            [(self.pts_vbo, "2f 3f 1f 1f", "in_pos", "in_col", "in_alpha", "in_size")],
        )

        # HDR Framebuffers (scene full, bloom1 half, bloom2 quarter)
        self.scene_tex = self.ctx.texture((WIDTH, GARDEN_H), 4, dtype="f2")
        self.scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.scene_fbo = self.ctx.framebuffer([self.scene_tex])

        hw, hh = WIDTH // 2, GARDEN_H // 2
        self.b1a_tex = self.ctx.texture((hw, hh), 4, dtype="f2")
        self.b1b_tex = self.ctx.texture((hw, hh), 4, dtype="f2")
        self.b1a_fbo = self.ctx.framebuffer([self.b1a_tex])
        self.b1b_fbo = self.ctx.framebuffer([self.b1b_tex])

        qw, qh = WIDTH // 4, GARDEN_H // 4
        self.b2a_tex = self.ctx.texture((qw, qh), 4, dtype="f2")
        self.b2b_tex = self.ctx.texture((qw, qh), 4, dtype="f2")
        self.b2a_fbo = self.ctx.framebuffer([self.b2a_tex])
        self.b2b_fbo = self.ctx.framebuffer([self.b2b_tex])

        self.out_tex = self.ctx.texture((WIDTH, GARDEN_H), 3)
        self.out_fbo = self.ctx.framebuffer([self.out_tex])

        # HUD & Bottom code terminal (auto-detected GPU label)
        self.code = GPUCodeTerminal(source_path, gpu_label=self.gpu_label)
        self.hud_font = core.find_mono_font(18, bold=True)
        self.hud_small = core.find_mono_font(14)
        self.title_font = core.find_mono_font(56, bold=True)
        self.sub_font = core.find_mono_font(18)

    def _gather_points(self, idx: int, t: float, cam_x: float, cam_y: float, cam_z: float,
                       roll: float, fov: float) -> Tuple[np.ndarray, int]:
        low = float(self.feat.low[idx])
        high = float(self.feat.high[idx])
        bright = float(self.feat.brightness[idx])
        pulse = float(self.feat.beat_pulse[idx])
        flash = float(self.feat.impact_flash[idx])
        drama = float(self.feat.drama[idx])
        speed = float(self.feat.cam_speed[idx])

        cr, sr = math.cos(-roll), math.sin(-roll)
        cx_s, cy_s = WIDTH * 0.5, GARDEN_H * 0.50
        focus_z = 14.5 + 3.5 * math.sin(t * 0.25)

        xs_l, ys_l, cs_l, as_l, sz_l = [], [], [], [], []

        def push(sx, sy, col, alp, sz):
            xs_l.append(sx.astype(np.float32))
            ys_l.append(sy.astype(np.float32))
            cs_l.append(col.astype(np.float32))
            as_l.append(alp.astype(np.float32))
            sz_l.append(sz.astype(np.float32))

        # 1. Warp stars streaking past camera
        dz = (self.st_z0 - cam_z) % FAR_Z + 0.9
        streak = max(0.0, (speed - 2.6) * 0.28) * (1.0 + 0.55 * pulse)
        steps = 6 if streak > 0.5 else 3
        for si in range(steps):
            zc = dz + (si / max(1, steps - 1)) * streak
            wx = np.cos(self.st_th) * self.st_r * 0.88
            wy = np.sin(self.st_th) * self.st_r * 1.25
            rx, ry = wx * cr - wy * sr, wx * sr + wy * cr
            fog = np.clip(1.0 - zc / FAR_Z, 0.0, 1.0) ** 0.9
            alp = self.st_base * fog * (1.0 - 0.78 * si / max(1, steps - 1)) * (0.72 + 0.90 * high + 0.48 * pulse)
            sz = np.clip(18.0 / zc, 1.6, 5.5)
            push(cx_s + (rx * fov) / zc, cy_s + (ry * fov) / zc, self.st_pal, alp, sz)

        # 2. Perspective floor energy arcs
        rib_col = np.array([0.85 - 0.22 * bright, 0.22 + 0.30 * bright, 0.76 + 0.16 * (1.0 - bright)], dtype=np.float32)
        for rz in np.arange(math.ceil(cam_z / 4.8) * 4.8, cam_z + FAR_Z * 0.92, 4.8):
            dzz = float(rz - cam_z)
            if dzz < NEAR_Z + 0.4:
                continue
            rcx, rcy = core.tunnel_center(float(rz))
            rxw = (rcx - cam_x) + np.cos(self.rib_ang) * 4.5
            ryw = (rcy - cam_y) + np.sin(self.rib_ang) * 5.9
            rx, ry = rxw * cr - ryw * sr, rxw * sr + ryw * cr
            fog = (1.0 - dzz / (FAR_Z * 0.94)) ** 1.4
            n_r = len(rx)
            push(cx_s + (rx * fov) / dzz, cy_s + (ry * fov) / dzz,
                 np.tile(rib_col, (n_r, 1)),
                 np.full(n_r, fog * (0.20 + 0.30 * drama + 0.24 * pulse)),
                 np.full(n_r, max(2.0, min(6.5, 42.0 / dzz))))

        # 3. Double/Triple-rim 3D Shockwave Rings (epic triple ring on big piano strikes!)
        for rt, rstr in self.feat.ring_events:
            age = t - float(rt)
            if age < 0.0 or age > 1.30:
                continue
            life = age / 1.30
            rz_rel = 26.0 * (1.0 - life) + 1.15
            brx = (0.72 + 5.0 * core.ease_out_cubic(life)) * (0.9 + 0.24 * float(rstr))
            rcx, rcy = core.tunnel_center(cam_z + rz_rel)
            fade_r = ((1.0 - life) ** 1.22) * min(1.0, age / 0.035) * (0.68 + 0.50 * float(rstr))
            if float(rstr) >= 1.55:
                # Big Piano Chord Strike: triple concentric gold -> crimson -> cyan wave!
                rings_cfg = (
                    (1.00, 1.15, 6.0, np.array([1.00, 0.90, 0.52], dtype=np.float32)),
                    (0.91, 0.72, 4.4, np.array([1.00, 0.28, 0.56], dtype=np.float32)),
                    (0.83, 0.55, 3.6, np.array([0.40, 0.94, 1.00], dtype=np.float32)),
                )
            elif float(rstr) > 1.18:
                rings_cfg = (
                    (1.00, 0.98, 5.4, np.array([1.00, 0.78, 0.42], dtype=np.float32)),
                    (0.94, 0.52, 3.8, np.array([1.00, 0.78, 0.42], dtype=np.float32)),
                )
            else:
                rc = np.array([1.00 - 0.32 * bright, 0.34 + 0.48 * bright, 0.80 + 0.18 * bright], dtype=np.float32)
                rings_cfg = ((1.00, 0.92, 5.0, rc), (0.94, 0.46, 3.4, rc))
            for mul, wgt, ps, r_col in rings_cfg:
                rxw = (rcx - cam_x) + np.cos(self.ring_th) * (brx * mul)
                ryw = (rcy - cam_y) + np.sin(self.ring_th) * (brx * mul * 1.24)
                rx, ry = rxw * cr - ryw * sr, rxw * sr + ryw * cr
                n_r = len(rx)
                push(cx_s + (rx * fov) / rz_rel, cy_s + (ry * fov) / rz_rel,
                     np.tile(r_col, (n_r, 1)), np.full(n_r, wgt * fade_r), np.full(n_r, ps))

        # 4. 3D Flying Glowing Petals whipping past lens
        pvis = min(1.0, max(0.0, (drama - 0.12) * 1.28))
        if pvis > 0.04:
            p_dz = (self.pt_z0 - cam_z * 1.38) % 42.0 + 1.0
            ang_p = t * self.pt_spin + self.pt_ph
            px_c = np.cos(self.pt_th + np.sin(t * 0.4 + self.pt_ph) * 0.18) * self.pt_r * 0.86
            py_c = np.sin(self.pt_th + np.cos(t * 0.35 + self.pt_ph) * 0.18) * self.pt_r * 1.20
            cp, sp = np.cos(ang_p), np.sin(ang_p)
            fog_p = np.clip(1.0 - p_dz / 42.0, 0.0, 1.0) ** 0.88
            pa = fog_p * pvis * (0.42 + 0.42 * pulse + 0.25 * high)
            psz = np.clip(3.0 + np.abs(p_dz - focus_z) * 0.28, 2.5, 11.0)
            for pu, pv in zip(self.petal_u, self.petal_v):
                wx, wy = px_c + pu * cp - pv * sp, py_c + pu * sp + pv * cp
                rx, ry = wx * cr - wy * sr, wx * sr + wy * cr
                push(cx_s + (rx * fov) / p_dz, cy_s + (ry * fov) / p_dz, self.pt_rgb, pa, psz)

        # 4b. Quadruple 3D Corkscrew Helix Vines (exact rail holding the spiral flower garland!)
        rib_vis = 0.28 + 0.68 * core.ease_out_cubic(min(1.0, (t - 3.6) / 2.6))
        mid_e = float(self.feat.mid[idx])
        p_hit = float(self.piano_pulse[idx])
        helix_spin = t * 0.36 + 0.09 * math.sin(t * 0.55) + 0.14 * p_hit
        coil_pals = [
            np.array([1.00, 0.28, 0.54], dtype=np.float32),  # Ruby-rose coil
            np.array([0.46, 0.88, 1.00], dtype=np.float32),  # Cyan-amethyst coil
            np.array([1.00, 0.80, 0.38], dtype=np.float32),  # Golden-crimson coil
            np.array([0.78, 0.42, 1.00], dtype=np.float32),  # Electric violet coil
        ]
        s_dz = self.ribbon_s
        s_z = cam_z + s_dz
        s_cx = 1.85 * np.sin(s_z * 0.086) + 0.78 * np.sin(s_z * 0.037 + 1.2)
        s_cy = 0.58 * np.cos(s_z * 0.069 + 0.4) + 0.30 * np.sin(s_z * 0.031)
        s_fog = (1.0 - s_dz / (FAR_Z * 0.96)) ** 1.32
        for st in range(HELIX_STRANDS):
            rad_h = HELIX_BASE_R + 0.50 * np.sin(s_z * 0.082 + st * (math.pi * 0.5))
            th_h = s_z * HELIX_TWIST + st * (2.0 * math.pi / HELIX_STRANDS) + helix_spin
            # Twin braided luminous strands tracing the exact mosquito-coil path
            for sub_off, sub_w in ((0.0, 1.0), (0.045, 0.52)):
                rad_sub = rad_h * (1.0 + sub_off)
                rxw = (s_cx - cam_x) + np.cos(th_h + sub_off * 0.4) * rad_sub * HELIX_ASPECT_X
                ryw = (s_cy - cam_y) + np.sin(th_h + sub_off * 0.4) * rad_sub * HELIX_ASPECT_Y
                rx, ry = rxw * cr - ryw * sr, rxw * sr + ryw * cr
                ra = s_fog * rib_vis * sub_w * (0.72 + 0.62 * drama + 0.56 * pulse + 0.34 * mid_e + 0.80 * p_hit)
                rsz = np.clip((48.0 if sub_off == 0.0 else 30.0) / s_dz, 2.2, 7.4)
                push(cx_s + (rx * fov) / s_dz, cy_s + (ry * fov) / s_dz,
                     np.tile(coil_pals[st], (len(s_dz), 1)), ra, rsz)

        # 4c. 3D Flapping Glowing Spirit Butterflies
        n_bf_active = 1 if t < self.feat.intro_hit_t - 0.2 else len(self.bf_r)
        bf_rev = 1.0 if t < self.feat.intro_hit_t else core.ease_out_cubic(min(1.0, (t - self.feat.intro_hit_t) / 2.4))
        for bi in range(n_bf_active):
            if bi == 0 and t < self.feat.intro_hit_t + 3.0:
                bdz = max(4.2, 13.5 - t * 1.35)
                b_ang = t * 0.85
                bx = math.sin(b_ang) * 1.15
                by = math.cos(b_ang * 1.3) * 0.72 - 0.15
                bvis = min(1.0, max(0.0, (t - 0.3) / 1.2))
            else:
                bdz = float((self.bf_z0[bi] - cam_z * 0.92) % 34.0 + 2.2)
                b_ang = self.bf_th[bi] + math.sin(t * 0.55 + self.bf_ph[bi]) * 0.45
                bx = math.cos(b_ang) * float(self.bf_r[bi]) * 0.82
                by = math.sin(b_ang) * float(self.bf_r[bi]) * 1.05 + math.sin(t * 1.4 + self.bf_ph[bi]) * 0.28
                bvis = bf_rev * (max(0.0, 1.0 - bdz / 36.2) ** 0.9) * min(1.0, max(0.0, (bdz - 1.2) / 1.5))
            if bvis < 0.05:
                continue
            sc = float(self.bf_scale[bi])
            flap = math.cos(t * float(self.bf_freq[bi]) + float(self.bf_ph[bi]))
            wing_span = 0.28 + 0.72 * abs(flap)
            wing_lift = flap * 0.35
            for side in (-1.0, 1.0):
                lx = self.wing_x * sc * wing_span * side
                ly = (self.wing_y + wing_lift * self.wing_x * 0.35) * sc
                wx_b, wy_b = bx + lx, by + ly
                rx, ry = wx_b * cr - wy_b * sr, wx_b * sr + wy_b * cr
                n_w = len(lx)
                push(cx_s + (rx * fov) / bdz, cy_s + (ry * fov) / bdz,
                     np.tile(self.bf_rgb[bi], (n_w, 1)),
                     np.full(n_w, bvis * (1.10 + 0.65 * pulse + 0.42 * high)),
                     np.full(n_w, max(2.2, min(5.5, 24.0 / bdz))))

        # 4d. Golden Bloom-Burst Particle Explosions on Big Piano Strikes & Drops
        burst_times = np.concatenate([self.feat.drop_times, self.piano_strikes])
        for dt_hit in burst_times:
            age_d = t - float(dt_hit)
            if age_d < 0.0 or age_d > 1.75:
                continue
            life_d = age_d / 1.75
            is_big = any(abs(float(dt_hit) - float(ps)) < 0.1 for ps in self.piano_strikes) or abs(float(dt_hit) - self.feat.main_drop_t) < 0.35
            spread = (1.1 + 7.2 * core.ease_out_cubic(life_d)) * (1.30 if is_big else 0.95)
            b_dz = np.maximum(1.2, (15.5 if is_big else 19.0) - age_d * self.burst_vz * (11.5 if is_big else 7.8))
            bx_p = self.burst_dx * spread
            by_p = self.burst_dy * spread + (age_d ** 2) * 0.30
            rx, ry = bx_p * cr - by_p * sr, bx_p * sr + by_p * cr
            ba = ((1.0 - life_d) ** 1.30) * (1.45 if is_big else 0.95) * np.clip(b_dz / 2.2, 0.2, 1.0)
            bsz = np.clip(34.0 / b_dz, 2.4, 8.2)
            push(cx_s + (rx * fov) / b_dz, cy_s + (ry * fov) / b_dz, self.burst_col, ba, bsz)

        # 5. Dense 3D Curved-Tunnel Flowers with True Depth-of-Field Bokeh
        comp_rev = core.ease_out_cubic(max(0.0, min(1.0, (t - (self.feat.intro_hit_t - 0.35)) / 2.2)))
        i0 = int(np.searchsorted(self.flower_zs, cam_z + NEAR_Z, side="left"))
        i1 = int(np.searchsorted(self.flower_zs, cam_z + FAR_Z, side="right"))
        # Act-based color grading shift across the song's emotional chapters
        if t < 4.2:
            act_tint = np.array([1.14, 0.72, 0.76], dtype=np.float32)
        elif t < 14.56:
            p = (t - 4.2) / 10.36
            act_tint = np.array([1.08 - 0.14 * p, 0.76 + 0.10 * p, 0.84 + 0.30 * p], dtype=np.float32)
        elif t < 34.0:
            act_tint = np.array([1.06, 0.94, 1.12], dtype=np.float32)
        elif t < 40.0:
            act_tint = np.array([0.84, 0.96, 1.24], dtype=np.float32)
        else:
            act_tint = np.array([1.16, 1.04, 0.98], dtype=np.float32)
        tint = act_tint * np.array([0.92 + 0.16 * bright, 0.90 + 0.22 * bright, 1.06 - 0.10 * bright], dtype=np.float32)

        for fi in range(i0, i1):
            fl = self.flowers[fi]
            if not fl.is_hero and comp_rev <= 0.01:
                continue
            dz_f = fl.z - cam_z
            if dz_f <= NEAR_Z:
                continue
            fog = (1.0 - max(0.0, dz_f - 3.5) / (FAR_Z - 3.5)) ** 1.62
            vis = fog * min(1.0, (dz_f - NEAR_Z) / 2.0) * (1.0 if fl.is_hero else comp_rev)
            if vis < 0.03:
                continue

            # True Depth-of-Field circle of confusion (bokeh disc size)
            coc = abs(dz_f - focus_z) / 23.0
            bokeh_sz = 2.6 + (coc ** 1.2) * 8.5
            if dz_f < 6.0:
                bokeh_sz = max(bokeh_sz, 3.2 + (6.0 - dz_f) * 1.3)
            dof_dim = 1.0 / (1.0 + coc * 0.42)

            swx = math.sin(t * fl.sway_freq + fl.sway_phase) * fl.sway_amp
            swy = math.cos(t * fl.sway_freq * 0.8 + fl.sway_phase) * fl.sway_amp * 0.6
            h_st, h_th0, h_rad = self.helix_meta[fi]
            if h_st >= 0:
                # Rotate flower strictly along the spinning corkscrew helix coil!
                fcx, fcy = core.tunnel_center(fl.z)
                th_cur = h_th0 + helix_spin
                hx = fcx + math.cos(th_cur) * h_rad * HELIX_ASPECT_X + swx
                hy = fcy + math.sin(th_cur) * h_rad * HELIX_ASPECT_Y + swy
                dx_h, dy_h = hx - fl.wx, hy - fl.wy
            else:
                hx, hy = fl.wx + swx, fl.wy + swy
                dx_h, dy_h = 0.0, 0.0

            # Stems (translated along with rotating helix flowers)
            st = fl.stem_xyz
            srz = st[:, 2] - cam_z
            sm = srz > NEAR_Z
            if np.any(sm):
                sx_w = (st[sm, 0] + dx_h) - cam_x
                sy_w = (st[sm, 1] + dy_h) - cam_y
                rx = sx_w * cr - sy_w * sr
                ry = sx_w * sr + sy_w * cr
                n_s = int(np.sum(sm))
                push(cx_s + (rx * fov) / srz[sm], cy_s + (ry * fov) / srz[sm],
                     fl.stem_rgb[sm], fl.stem_alpha[sm] * vis * (0.9 + 0.5 * pulse),
                     np.full(n_s, max(2.2, min(8.0, bokeh_sz * 0.72))))

            # Adaptive LOD & calibrated brightness for ultra-dense 4,000+ flower vortex
            lod = 1 if dz_f < 18.0 else (2 if dz_f < 32.0 else 3)
            # Head bloom + dramatic surge on every big piano chord strike!
            bt = (max(0.0, min(1.0, (t - (self.feat.intro_hit_t - 0.65)) / 1.45))
                  if fl.is_hero else max(0.0, min(1.0, (FAR_Z - dz_f) / 31.0)))
            bp = core.ease_out_back(bt, 1.15)
            proto = self.protos[fl.kind]
            lpts = proto.closed_xyz[::lod] * (1.0 - bp) + proto.open_xyz[::lod] * bp
            w_pts = (lpts * fl.radius * (1.0 + 0.16 * pulse + 0.08 * low + 0.12 * flash + 0.20 * p_hit)) @ fl.basis.T
            dz_p = (fl.z + w_pts[:, 2]) - cam_z
            pm = dz_p > NEAR_Z
            if not np.any(pm):
                continue

            rxw = (hx + w_pts[pm, 0]) - cam_x
            ryw = (hy + w_pts[pm, 1]) - cam_y
            rx, ry = rxw * cr - ryw * sr, rxw * sr + ryw * cr
            cvis = np.where(proto.is_core[::lod][pm], min(1.0, max(0.15, (bp - 0.10) / 0.55)), 1.0).astype(np.float32)
            ddim = min(1.18, 15.5 / (dz_f + 5.8))
            gain = (0.76 + 0.54 * pulse + 0.28 * drama + 0.20 * high + 0.30 * flash + 0.44 * p_hit) * vis * ddim * dof_dim
            cols = np.clip(proto.rgb[::lod][pm] * tint[None, :], 0.0, 1.4)
            push(cx_s + (rx * fov) / dz_p[pm], cy_s + (ry * fov) / dz_p[pm],
                 cols, proto.alpha[::lod][pm] * cvis * gain, np.full(int(np.sum(pm)), bokeh_sz))

        if not xs_l:
            return np.zeros((0, 7), dtype=np.float32), 0
        sx = np.concatenate(xs_l)
        sy = np.concatenate(ys_l)
        cc = np.concatenate(cs_l, axis=0)
        aa = np.concatenate(as_l)
        sz = np.concatenate(sz_l)
        # Cull off-screen points
        m = (sx >= -30.0) & (sx <= WIDTH + 30.0) & (sy >= -30.0) & (sy <= GARDEN_H + 30.0)
        n = int(np.sum(m))
        if n == 0:
            return np.zeros((0, 7), dtype=np.float32), 0
        n = min(n, self.max_pts)
        buf = np.empty((n, 7), dtype=np.float32)
        buf[:, 0] = sx[m][:n]
        buf[:, 1] = sy[m][:n]
        buf[:, 2:5] = cc[m][:n]
        buf[:, 5] = aa[m][:n]
        buf[:, 6] = sz[m][:n]
        return buf, n

    def _draw_hud(self, frame: np.ndarray, idx: int, t: float) -> np.ndarray:
        # Use proper RGBA alpha_composite (Pillow 13 ignores text alpha on RGB+RGBA Draw)
        base = Image.fromarray(frame, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        pulse, drama, bright = float(self.feat.beat_pulse[idx]), float(self.feat.drama[idx]), float(self.feat.brightness[idx])

        cc = (224, 184, 244, int(70 + 65 * drama))
        m, L = 22, 22
        d.line([(m, m), (m + L, m)], fill=cc, width=2)
        d.line([(m, m), (m, m + L)], fill=cc, width=2)
        d.line([(WIDTH - m, m), (WIDTH - m - L, m)], fill=cc, width=2)
        d.line([(WIDTH - m, m), (WIDTH - m, m + L)], fill=cc, width=2)
        hud_label = f"{self.title}  //  {self.artist}" if self.artist else self.title
        d.text((36, 34), hud_label, font=self.hud_font, fill=(244, 232, 255, 200))
        tc = f"00:{int(t):02d} / 00:55"
        tw = int(self.hud_small.getlength(tc))
        d.text((WIDTH - tw - 36, 37), tc, font=self.hud_small, fill=(214, 192, 240, 180))
        d.ellipse([WIDTH - tw - 56, 39, WIDTH - tw - 45, 50], fill=(255, 58, 110, int(120 + 135 * pulse)))

        spec = self.feat.spectrum[idx]
        step = (WIDTH - 48) / len(spec)
        for b, val in enumerate(spec):
            v = float(val)
            bh = 3.0 + v * (28.0 + 24.0 * drama)
            bx = 24.0 + b * step
            frac = b / max(1, len(spec) - 1)
            col = (int(min(255, 255 - 110 * frac + 25 * bright)),
                   int(min(255, 52 + 128 * frac + 35 * bright)),
                   int(min(255, 144 + 102 * frac)), int(120 + 120 * v))
            d.rectangle([bx + 2.0, GARDEN_H - bh, bx + max(3.0, step - 7.0), GARDEN_H], fill=col)

        d.line([(0, GARDEN_H - 2), (WIDTH, GARDEN_H - 2)],
               fill=(255, int(86 + 60 * bright), int(146 + 40 * (1.0 - bright)), int(155 + 95 * pulse)), width=3)

        # Cinematic staggered intro title (0.45s..3.75s) and outro title (51.4s..54.95s)
        in_intro = 0.45 <= t <= 3.75
        in_outro = 51.40 <= t <= 54.95
        if in_intro or in_outro:
            t0_card = 51.40 if in_outro else 0.45
            dur_card = 3.55 if in_outro else 3.30
            age_c = t - t0_card
            raw_out = 1.0 if age_c < dur_card - 1.10 else max(0.0, (dur_card - age_c) / 1.10)
            fade_out = raw_out ** 1.85
            drift_out = 0.0 if age_c < dur_card - 1.10 else (1.0 - raw_out) * 18.0

            letters = list(self.title)
            n_ch = len(letters)
            gap = 20 if n_ch <= 10 else max(4, int(180 / n_ch))
            l_widths = [int(self.title_font.getlength(ch)) for ch in letters]
            total_w = sum(l_widths) + gap * max(0, n_ch - 1)
            base_x = (WIDTH - total_w) // 2
            ty_base = int(GARDEN_H * (0.44 if in_outro else 0.72))

            line_p = core.ease_out_cubic(min(1.0, max(0.0, age_c / 1.15)))
            line_max_half = max(140, min(WIDTH // 2 - 48, total_w // 2 + 28))
            line_half = int(line_max_half * line_p * (0.35 + 0.65 * fade_out))
            line_a = int(180 * line_p * fade_out)
            if line_half > 2 and line_a > 2:
                ly = ty_base + 64 - int(drift_out * 0.5)
                d.line([(WIDTH // 2 - line_half, ly), (WIDTH // 2 + line_half, ly)],
                       fill=(255, 198, 134, line_a), width=2)

            mid_idx = (n_ch - 1) * 0.5
            step_delay = min(0.105, 0.55 / max(1.0, mid_idx))
            cx_cur = base_x
            for li, (ch, lw) in enumerate(zip(letters, l_widths)):
                delay = 0.14 + abs(li - mid_idx) * step_delay
                lp = core.ease_out_cubic(min(1.0, max(0.0, (age_c - delay) / 0.78)))
                la = lp * fade_out
                if la > 0.01:
                    ly_ch = ty_base + int((1.0 - lp) * 18.0 - drift_out)
                    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                        d.text((cx_cur + ox, ly_ch + oy), ch, font=self.title_font,
                               fill=(255, 62, 118, int(65 * la)))
                    d.text((cx_cur, ly_ch), ch, font=self.title_font,
                           fill=(255, 238, 246, int(238 * la)))
                cx_cur += lw + gap

            if self.artist:
                sub_p = core.ease_out_cubic(min(1.0, max(0.0, (age_c - 0.85) / 0.85)))
                sub_a = sub_p * fade_out
                if sub_a > 0.01:
                    sub_txt = "  ".join(self.artist) if len(self.artist) <= 12 else self.artist
                    sw_t = int(self.sub_font.getlength(sub_txt))
                    sy = ty_base + 76 + int((1.0 - sub_p) * 12.0 - drift_out * 0.6)
                    d.text(((WIDTH - sw_t) // 2, sy), sub_txt, font=self.sub_font,
                           fill=(255, 198, 134, int(210 * sub_a)))
        return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.uint8)

    def _run_blur(self, src_tex, fbo_a, tex_a, fbo_b, w: int, h: int) -> None:
        self.blur_prog["u_tex"] = 0
        fbo_a.use()
        self.ctx.viewport = (0, 0, w, h)
        src_tex.use(0)
        self.blur_prog["u_dir"].value = (1.5 / w, 0.0)
        self.blur_vao.render(moderngl.TRIANGLE_STRIP)

        fbo_b.use()
        tex_a.use(0)
        self.blur_prog["u_dir"].value = (0.0, 1.5 / h)
        self.blur_vao.render(moderngl.TRIANGLE_STRIP)

    def render_frame(self, idx: int) -> np.ndarray:
        t = idx / float(self.feat.fps)
        mid = float(self.feat.mid[idx])
        bright = float(self.feat.brightness[idx])
        pulse = float(self.feat.beat_pulse[idx])
        flash = float(self.feat.impact_flash[idx])
        drama = float(self.feat.drama[idx])
        cam_z = float(self.feat.cam_z[idx])
        speed = float(self.feat.cam_speed[idx])

        fade = (max(0.08, 1.0 - (t - (DURATION - FADE_OUT_SEC)) / FADE_OUT_SEC)
                if t > DURATION - FADE_OUT_SEC
                else (0.22 + 0.78 * core.ease_out_cubic(t / 0.7) if t < 0.7 else 1.0))
        tension = ((t - (self.feat.main_drop_t - 0.62)) / 0.62
                   if self.feat.main_drop_t - 0.62 <= t < self.feat.main_drop_t else 0.0)

        cam_x, cam_y = core.tunnel_center(cam_z)
        sx_sl, sy_sl = core.tunnel_slope(cam_z)
        # Dramatic dutch roll intensifies gently during golden climax (40-44s)
        climax_roll = 0.085 * math.sin(t * 1.15) if 39.8 <= t <= 44.5 else 0.0
        roll = sx_sl * 0.72 + math.sin(t * 0.48) * 0.048 * (0.4 + mid) + climax_roll
        cam_y += sy_sl * 0.20 + math.sin(t * 1.15) * 0.06 * pulse
        p_hit = float(self.piano_pulse[idx])
        fov = BASE_FOV * (1.0 - 0.15 * tension + 0.115 * pulse + 0.065 * drama + 0.14 * flash + 0.12 * p_hit)

        # Pass 1: Volumetric Raymarched Nebula & God-Rays
        self.scene_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, GARDEN_H)
        self.ctx.disable(moderngl.BLEND)
        self.bg_prog["u_time"].value = t
        self.bg_prog["u_cam_z"].value = cam_z
        self.bg_prog["u_drama"].value = drama
        self.bg_prog["u_pulse"].value = pulse
        self.bg_prog["u_bright"].value = bright
        self.bg_prog["u_flash"].value = flash
        self.bg_prog["u_aspect"].value = WIDTH / float(GARDEN_H)
        self.bg_vao.render(moderngl.TRIANGLE_STRIP)

        # Pass 2: 3D Flowers, Shockwaves, Petals & Warp Stars (Additive HDR Bokeh)
        pts, n_pts = self._gather_points(idx, t, cam_x, cam_y, cam_z, roll, fov)
        if n_pts > 0:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.pts_vbo.write(pts.tobytes())
            self.pts_prog["u_res"].value = (float(WIDTH), float(GARDEN_H))
            self.pts_vao.render(moderngl.POINTS, vertices=n_pts)
            self.ctx.disable(moderngl.BLEND)

        # Pass 3: Two-scale separable HDR Gaussian bloom
        self._run_blur(self.scene_tex, self.b1a_fbo, self.b1a_tex, self.b1b_fbo, WIDTH // 2, GARDEN_H // 2)
        self._run_blur(self.b1b_tex, self.b2a_fbo, self.b2a_tex, self.b2b_fbo, WIDTH // 4, GARDEN_H // 4)

        # Pass 4: Radial Motion Blur, Chromatic Aberration, ACES Tone Mapping
        self.out_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, GARDEN_H)
        self.scene_tex.use(0)
        self.b1b_tex.use(1)
        self.b2b_tex.use(2)
        self.comp_prog["u_scene"] = 0
        self.comp_prog["u_bloom1"] = 1
        self.comp_prog["u_bloom2"] = 2
        self.comp_prog["u_bloom_str"].value = 0.44 + 0.22 * drama + 0.16 * pulse + 0.16 * flash + 0.18 * p_hit
        self.comp_prog["u_blur_str"].value = min(0.026, max(0.0, (speed - 9.0) * 0.0012 + flash * 0.009 + p_hit * 0.008))
        self.comp_prog["u_chroma"].value = 0.0022 * pulse + 0.0055 * flash + 0.004 * p_hit if (pulse > 0.45 or flash > 0.15 or p_hit > 0.25) else 0.0
        self.comp_prog["u_pulse"].value = min(1.3, pulse + 0.65 * p_hit)
        self.comp_prog["u_warp"].value = max(0.0, (speed - 9.5) * 0.0072 + flash * 0.06 + p_hit * 0.045)
        self.comp_prog["u_fade"].value = fade
        self.comp_prog["u_tension"].value = tension
        self.comp_prog["u_flash"].value = flash
        self.comp_prog["u_bright"].value = bright
        self.comp_prog["u_time"].value = t
        self.comp_prog["u_height"].value = float(GARDEN_H)
        self.comp_vao.render(moderngl.TRIANGLE_STRIP)

        raw = self.out_fbo.read(components=3, alignment=1)
        garden = np.frombuffer(raw, dtype=np.uint8).reshape((GARDEN_H, WIDTH, 3))[::-1]
        code_panel = self.code.render(t, pulse, drama, bright)
        if fade < 1.0:
            code_panel = np.clip(code_panel.astype(np.float32) * (0.28 + 0.72 * fade), 0, 255).astype(np.uint8)
        return self._draw_hud(np.vstack([garden, code_panel]), idx, t)

    def release(self) -> None:
        self.ctx.release()


# ---------------------------------------------------------------------------
# Render to Full HD MP4 (AMD AMF hardware encoder with libx264 fallback)
# ---------------------------------------------------------------------------


def _has_amf(ffmpeg_exe: str) -> bool:
    p = subprocess.run([ffmpeg_exe, "-encoders"], capture_output=True, text=True)
    return "h264_amf" in p.stdout


def render_previews(engine: NocturneGPUEngine, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ts in (2.0, 4.1, 7.6, 14.6, 34.5, 40.4):
        idx = min(engine.feat.total_frames - 1, int(round(ts * engine.feat.fps)))
        path = os.path.join(out_dir, f"gpu_{ts:04.1f}s.png")
        Image.fromarray(engine.render_frame(idx), mode="RGB").save(path)
        print(f"Saved GPU preview: {path}")


def render_video(
    ffmpeg_exe: str,
    mp3_path: str,
    out_mp4: str,
    source_path: str,
    fps: int,
    title: str = "UNETHICAL",
    artist: str = "FAOUZIA",
) -> None:
    print(f"[1/3] Audio terdeteksi: {os.path.basename(mp3_path)}")
    print(f"[2/3] Analisis Beat-Grid + Big Piano Strikes ({fps} FPS)...")
    feat = core.analyze_audio(ffmpeg_exe, mp3_path, fps)
    strikes = detect_piano_strikes(ffmpeg_exe, mp3_path)
    strikes, piano_pulse = enhance_hyper_features(feat, strikes)
    engine = NocturneGPUEngine(feat, source_path, strikes, piano_pulse, title=title, artist=artist)
    print(
        f"      GPU: {engine.gpu_label} | BPM: {feat.bpm:.2f} | "
        f"Bunga: {len(engine.flowers)} ({engine.helix_count} helix) | "
        f"Piano strikes: {[round(float(x), 2) for x in strikes]} | "
        f"Peak speed: {feat.cam_speed.max():.1f}"
    )
    use_amf = _has_amf(ffmpeg_exe)
    enc_label = "AMD AMF (h264_amf)" if use_amf else "CPU libx264"
    print(f"[3/3] Render GPU {WIDTH}x{HEIGHT} @ {fps} FPS via {enc_label}...")

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "trimmed_55s.wav")
        core.trim_audio_to_wav(ffmpeg_exe, mp3_path, wav_path)

        vcodec = (
            ["-c:v", "h264_amf", "-quality", "quality", "-rc", "vbr_peak",
             "-b:v", "26M", "-maxrate", "40M", "-pix_fmt", "yuv420p"]
            if use_amf
            else ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        )
        cmd = [
            ffmpeg_exe, "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24",
            "-r", str(fps), "-i", "-",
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
            for i in range(feat.total_frames):
                proc.stdin.write(engine.render_frame(i).tobytes())
                if (i + 1) % 600 == 0 or i + 1 == feat.total_frames:
                    el = time.perf_counter() - t0
                    pct = (i + 1) * 100.0 / feat.total_frames
                    print(f"      Progress: {i + 1:4d}/{feat.total_frames} ({pct:5.1f}%) | {(i + 1) / max(el, 1e-6):5.1f} fps | {el:5.1f}s")
            proc.stdin.close()
        except Exception:
            proc.kill()
            proc.wait(timeout=3)
            raise
        finally:
            engine.release()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg gagal (exit {ret})")
        print(f"Selesai! {out_mp4} ({WIDTH}x{HEIGHT} @ {fps} FPS, {time.perf_counter() - t0:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nocturne Corridor GPU — Audio-Reactive Flower Tunnel")
    parser.add_argument("--render", action="store_true", help=f"Render ulang {OUTPUT_MP4}")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Target FPS (default: 120)")
    parser.add_argument("--title", type=str, default="UNETHICAL", help="Judul intro/outro & HUD")
    parser.add_argument("--artist", type=str, default="FAOUZIA", help="Nama artis intro/outro & HUD")
    parser.add_argument("--preview", action="store_true", help="Render Full HD PNG previews")
    parser.add_argument("--no-play", action="store_true", help="Jangan buka jendela pemutar")
    args = parser.parse_args()

    folder = os.path.dirname(os.path.abspath(__file__))
    mp3_path = core.find_mp3(folder)
    out_mp4 = os.path.join(folder, OUTPUT_MP4)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    fps = max(24, min(120, args.fps))

    if args.preview:
        feat = core.analyze_audio(ffmpeg_exe, mp3_path, fps)
        strikes = detect_piano_strikes(ffmpeg_exe, mp3_path)
        strikes, piano_pulse = enhance_hyper_features(feat, strikes)
        eng = NocturneGPUEngine(
            feat, os.path.abspath(__file__), strikes, piano_pulse,
            title=args.title, artist=args.artist,
        )
        try:
            render_previews(eng, os.path.join(folder, "previews"))
        finally:
            eng.release()
        return

    if args.render or not os.path.exists(out_mp4):
        render_video(
            ffmpeg_exe, mp3_path, out_mp4, os.path.abspath(__file__), fps,
            title=args.title, artist=args.artist,
        )
        play_fps = fps
    else:
        play_fps = core._probe_video_fps(ffmpeg_exe, out_mp4)

    if not args.no_play:
        core.play_video_window(ffmpeg_exe, out_mp4, play_fps)


if __name__ == "__main__":
    main()
