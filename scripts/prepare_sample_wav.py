#!/usr/bin/env python3
"""Dev utility: convert an arbitrary WAV into the 16 kHz / mono / s16le format
``FileAudioSource`` requires (docs/design.md, docs/data_flow.md Section 1).

This is *not* part of the application -- ``FileAudioSource`` deliberately does
not resample (docs/data_flow.md Section 1: "requires a pre-conformed WAV
rather than silently resampling"). This script exists only to prepare a
sample asset for the Phase 3 smoke test from whatever WAV happens to be lying
around in this repo (typically 44.1 kHz stereo), using only the Python
standard library plus numpy (both already present in ``~/pyneat``'s venv --
no ffmpeg/sox dependency).

Usage:
    python scripts/prepare_sample_wav.py <input.wav> <output.wav>
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

TARGET_RATE = 16000


def convert(input_path: Path, output_path: Path) -> None:
    with wave.open(str(input_path), "rb") as reader:
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        rate = reader.getframerate()
        n_frames = reader.getnframes()
        raw = reader.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(f"expected 16-bit samples, got {sample_width * 8}-bit")

    samples = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    samples = samples.astype(np.float64)

    if rate != TARGET_RATE:
        duration_s = len(samples) / rate
        n_target = int(round(duration_s * TARGET_RATE))
        source_times = np.arange(len(samples)) / rate
        target_times = np.arange(n_target) / TARGET_RATE
        samples = np.interp(target_times, source_times, samples)

    samples = np.clip(samples, -32768, 32767).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(TARGET_RATE)
        writer.writeframes(samples.tobytes())

    print(
        f"{input_path} ({channels}ch, {rate} Hz) -> {output_path} "
        f"(1ch, {TARGET_RATE} Hz, {len(samples) / TARGET_RATE:.2f}s)"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
