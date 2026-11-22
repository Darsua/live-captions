# Live Captions

Local GPU bilingual live transcription and English translation overlay for GNOME Wayland and PipeWire, tailored for Japanese meetings and video streams.

## Features

- **Dual-pass GPU streaming:** Runs Whisper `small` (`int8_float16`) for fast `~360ms` partial captions while `medium` refines finalized utterances asynchronously in the background.
- **Native GNOME Libadwaita UI:** Collapsible session sidebar (`Adw.OverlaySplitView`), dark-mode cards, smart auto-scroll, and live header telemetry (`State · Latency · VRAM`).
- **Japanese reading aids:** Context-aware furigana stacked cleanly via `Adw.WrapBox` + `fugashi`/`unidic-lite`, compound particle highlighting (`ので`, `のに`, `には`, ...), and offline hover dictionary popups powered by `jamdict`.
- **Workspace sessions:** Ephemeral live mode by default, or select a workspace folder to record, view, rename, delete, and resume `.jsonl` transcript sessions (with per-card hover delete).
- **Dynamic PipeWire capture:** Follows default sink monitor changes (`pactl subscribe`) automatically when switching between headphones, speakers, or Bluetooth.
- **Headless / JSON CLI:** Supports `--headless` and `--json` output for scripting.

## Pipeline

```text
PipeWire Default Sink Monitor (parec @ 16kHz + pactl watch)
                         │
                         ▼
       Energy / Adaptive-Hangover VAD (audio.py)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  Whisper small (GPU)           Whisper medium (GPU)
  ~360ms live partials          async final refinement
          │                             │
          └──────────────┬──────────────┘
                         ▼
   Libadwaita UI + Furigana + JMdict Hover + JSONL Store
```

## Requirements

- Linux with PipeWire (`parec`, `pactl`)
- GTK 4, Libadwaita (`Adw`), and system PyGObject (`python-gobject`)
- NVIDIA CUDA GPU
- `uv`

## Setup

```bash
uv venv --system-site-packages
uv sync
```

## Usage

```bash
# Launch native GNOME Libadwaita window
uv run live-captions

# Lock Japanese source language in headless JSON mode
uv run live-captions --lang ja --headless --json
```
