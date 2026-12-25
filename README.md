# Nocturne Corridor — Audio-Reactive 3D Flower Tunnel

A portrait (`1080×1920`, up to `120 FPS`) audio-reactive 3D botanical visualizer built with Python, **ModernGL (OpenGL 3.3 GLSL shaders)**, and **NumPy/SciPy**. It automatically detects a local `.mp3` track, trims the first 55 seconds with a 2-second fade out (leaving the original file untouched), locks onto the song's beat grid, and renders a curved glowing flower corridor paired with a live scrolling syntax-highlighted view of its own source code.

![Nocturne Corridor GPU Preview](previews/final_gpu_v5_sheet.png)

## Features

- **Beat-Grid Phase-Locked Audio Engine**: Estimates constant tempo and phase using multi-band onset strength (sub-bass, mid/vocals, shimmer), detects exact sub-bass drop timestamps, and extracts spectral-centroid brightness for dynamic color grading.
- **GPU Multi-Pass Pipeline (`garden_gpu.py`)**:
  - Volumetric domain-warped nebula smoke and rotating god-rays radiating from the tunnel vanishing point.
  - **Quadruple 3D Corkscrew Helix Vortex**: **4,059 point-cloud flowers** including **1,780 blooms arranged continuously along 4 spinning spiral garlands** with twin braided luminous vines (*ruby, cyan, gold, violet*) plus a lush outer canyon across five botanical styles (*Crimson Lily*, *Velvet Rose*, *Violet Cosmos*, *Moon Orchid*, *Ember Poppy*) with true **Depth-of-Field bokeh**.
  - **Wet obsidian mirror floor** with beat-reactive ripples reflecting flowers, spiral coils, god-rays, and shockwaves.
  - **Big Piano Chord Strike Detector**: Automatically locks onto major chord attacks (`90–1800 Hz`) and triggers **triple concentric shockwave rings** (gold, crimson, cyan), **golden bloom-burst explosions (260 sparks)**, **speed whips**, and **anamorphic lens flares**.
  - **24 flapping 3D spirit butterflies**, **per-pixel radial motion blur**, **overscanned barrel lens warp**, **two-scale separable HDR Gaussian bloom (`RGBA16F`)**, **radial chromatic aberration**, **CRT scanlines**, **ACES filmic tone mapping**, and **staggered letter-by-letter intro/outro title cards**.
  - Cinematic intro title card fading out on the first intro bass hit, five emotional color acts, and dramatic dutch roll during the climax.
- **Live Source Code Terminal**: Bottom 35% displays the script's own syntax-highlighted source code (`Pygments`), numbered lines, reactive active-line highlight, and smooth scrolling finishing at `100%` right before the track ends.
- **Hardware-Accelerated Export**: Automatically uses **AMD AMF (`h264_amf`)** when available, with an automatic fallback to CPU `libx264`.

## Requirements

- Windows 10/11, Python 3.10+ (tested on Python 3.12)
- OpenGL 3.3+ compatible GPU (tested on **AMD Radeon RX 6700 XT**)
- No global `ffmpeg` install required (`imageio-ffmpeg` bundles a local binary inside `.venv`)

> [!IMPORTANT]
> Local audio files (`*.mp3`) and rendered videos (`*.mp4`) are excluded via `.gitignore`. Place your own `.mp3` file in the project root before running.

## Quick Start

1. **Create a virtual environment and install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

2. **Add an `.mp3` file** to the project folder (auto-detected; never modified).

3. **Run the GPU visualizer & export `1080×1920 @ 120 FPS`**:
   - Double-click `run_gpu.bat`, or run:
     ```powershell
     .\.venv\Scripts\python.exe garden_gpu.py
     ```
   - If `hasil_gpu_v5.mp4` already exists, it opens directly in the synchronized portrait player (`SPACE` to replay, `ESC` to exit). For the smoothest 120 Hz playback, open the generated `.mp4` in a GPU-accelerated media player (Windows Media Player, VLC, or MPV).

## CLI Options

```powershell
# Force re-render at 120 FPS (Full HD 1080x1920)
.\.venv\Scripts\python.exe garden_gpu.py --render --fps 120

# Render a 60 FPS version (recommended for TikTok/Reels/Shorts uploads)
.\.venv\Scripts\python.exe garden_gpu.py --render --fps 60

# Customize the intro/outro/HUD title and artist for any song
.\.venv\Scripts\python.exe garden_gpu.py --render --title "YOUR SONG" --artist "ARTIST NAME"

# Generate sample PNG frames into ./previews/ without encoding video
.\.venv\Scripts\python.exe garden_gpu.py --preview

# Render without launching the player window
.\.venv\Scripts\python.exe garden_gpu.py --render --no-play
```

## Project Structure

| File | Purpose |
| --- | --- |
| `garden_gpu.py` | Main ModernGL / GLSL Full HD GPU renderer, shaders, and AMD AMF exporter |
| `garden_unethical.py` | Core audio beat-grid analyzer, tunnel math, flower builder, and portrait player helpers |
| `intro_coding.py` | Optional 4-second TikTok coding intro (`1080×1920 @ 120 FPS`) simulating VS Code & `.\run_gpu.bat` launch |
| `run_gpu.bat` | Windows double-click launcher using `.venv` |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes `.venv/`, `*.mp4`, `*.mp3`, `*.wav`, and temporary preview dumps |
| `previews/` | Sample GPU PNG contact sheet |

## Output Defaults

- **Resolution**: `1080×1920` (9:16 portrait)
- **Frame Rate**: `120 fps` (configurable via `--fps`)
- **Duration**: `55.00 s` (first 55s of `.mp3` with a 2s fade-out)
- **Codec**: H.264 (`h264_amf` / `libx264`, `yuv420p`, `bt709`) + AAC `44100 Hz` stereo `192 kb/s`
