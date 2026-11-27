"""``FileAudioSource``: reads a WAV file via stdlib ``wave``, no resampling.

docs/data_flow.md Section 1: ``FileAudioSource.read()`` returns as fast as the
file can be read -- it does **not** simulate real-time pacing, so a 10-second
WAV processes in well under 10 seconds. This is deliberate (fast iteration
without a microphone) and is called out here, not left implicit.

``timestamp`` on each ``AudioChunk`` is the chunk's position *within the
audio stream* (``chunk_index * chunk_duration_s``), not wall-clock time --
there is no real-time capture happening, so a wall-clock timestamp would be
meaningless. ``MicrophoneAudioSource`` (Phase 9) will use real wall-clock
timestamps instead; nothing downstream depends on which convention is used,
only on timestamps being monotonically non-decreasing within one stream.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

from app.audio.base import AudioSource
from app.audio.format import validate_wav_format
from app.errors import AudioSourceError
from app.logging_setup import StageLogger
from app.types import AudioChunk

_log = StageLogger("AUDIO")

#: docs/data_flow.md Section 1: "one chunk per chunk_ms of config (default
#: 100 ms) = 3200 bytes at this format (16000 Hz x 2 bytes x 0.1 s)."
DEFAULT_CHUNK_MS = 100


class FileAudioSource(AudioSource):
    def __init__(self, path: Path, chunk_ms: int = DEFAULT_CHUNK_MS) -> None:
        self._path = Path(path)
        self._chunk_ms = chunk_ms
        self._wav: Optional["wave.Wave_read"] = None
        self._frames_per_chunk = 0
        self._chunk_index = 0

    def start(self) -> None:
        if not self._path.exists():
            raise AudioSourceError(f"audio file not found: {self._path}")
        try:
            self._wav = wave.open(str(self._path), "rb")
        except wave.Error as exc:
            raise AudioSourceError(f"{self._path}: not a readable WAV file ({exc})") from exc

        validate_wav_format(self._wav, self._path)  # raises AudioFormatError on mismatch

        self._frames_per_chunk = max(1, int(self._wav.getframerate() * self._chunk_ms / 1000))
        self._chunk_index = 0
        duration_s = self._wav.getnframes() / self._wav.getframerate()
        _log.info(f'opened "{self._path.name}" ({duration_s:.2f}s)')

    def read(self) -> Optional[AudioChunk]:
        if self._wav is None:
            raise AudioSourceError("FileAudioSource.read() called before start()")

        frames = self._wav.readframes(self._frames_per_chunk)
        if not frames:
            return None

        timestamp = self._chunk_index * (self._chunk_ms / 1000.0)
        self._chunk_index += 1
        return AudioChunk(
            pcm=frames,
            sample_rate=self._wav.getframerate(),
            channels=self._wav.getnchannels(),
            timestamp=timestamp,
        )

    def stop(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None
            _log.info(f'closed "{self._path.name}"')
