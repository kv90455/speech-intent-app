"""Audio format contract this application requires everywhere.

docs/data_flow.md Section 1: "signed 16-bit little-endian PCM, mono,
16000 Hz." ``FileAudioSource`` requires a pre-conformed WAV rather than
silently resampling (see ``scripts/prepare_sample_wav.py`` for a one-off
conversion helper) -- a format mismatch is a clear, immediate
:class:`app.errors.AudioFormatError`, not a subtly wrong transcription.
"""

from __future__ import annotations

import wave
from pathlib import Path

from app.errors import AudioFormatError

#: docs/data_flow.md Section 1 / docs/design.md Section 3 (matches what
#: ``arecord -f S16_LE -r 16000 -c 1`` produces and what the runtime's
#: WhisperPreprocessor requires -- verified against
#: ``core/src/pipeline/tensor/TensorAudio.cpp``: ``SAMPLE_RATE = 16000``, mono).
REQUIRED_SAMPLE_RATE = 16000
REQUIRED_CHANNELS = 1
REQUIRED_SAMPLE_WIDTH_BYTES = 2  # 16-bit


def validate_wav_format(wav: "wave.Wave_read", path: Path) -> None:
    """Raise :class:`AudioFormatError` if ``wav`` is not 16 kHz/mono/16-bit."""

    channels = wav.getnchannels()
    sample_width = wav.getsampwidth()
    frame_rate = wav.getframerate()

    problems = []
    if frame_rate != REQUIRED_SAMPLE_RATE:
        problems.append(f"{frame_rate} Hz (required {REQUIRED_SAMPLE_RATE} Hz)")
    if channels != REQUIRED_CHANNELS:
        problems.append(f"{channels} channel(s) (required mono)")
    if sample_width != REQUIRED_SAMPLE_WIDTH_BYTES:
        problems.append(f"{sample_width * 8}-bit samples (required 16-bit)")

    if problems:
        raise AudioFormatError(
            f"{path}: " + "; ".join(problems) + ". This application requires a "
            "pre-conformed 16 kHz mono 16-bit PCM WAV file (no automatic resampling) "
            "-- see scripts/prepare_sample_wav.py to convert one."
        )
