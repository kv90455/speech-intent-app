"""``EnergyVAD``: the initial, simple voice-activity detector.

docs/data_flow.md Section 2. Segments an ``AudioChunk`` stream into
``SpeechSegment``s using per-chunk RMS energy against a fixed threshold, with:

- a small ring buffer of recent *non-speech* chunks kept as leading padding
  (``padding_ms``, default 200 ms) so a soft word onset is not clipped;
- a requirement of ``trailing_silence_ms`` (default 400 ms) of *sustained*
  silence -- not just one below-threshold chunk -- before closing an
  utterance, so a brief dip mid-word does not fragment one utterance into
  several;
- a ``max_segment_ms`` safety cap (default 8000 ms, docs/data_flow.md
  Section 2) so continuous background noise misread as speech cannot grow
  the buffer unboundedly.

The energy threshold (default 350.0, raw RMS over 16-bit PCM samples, i.e.
on a 0-32768 scale) was calibrated against ``samples/sample_en.wav``
(docs/deployment.md's smoke-test asset): background noise floor there is
RMS 30-130, speech is RMS 300-4300+, giving a wide, safe margin. It is a
starting default, not a calibrated-for-every-microphone constant --
configurable via ``vad.energy_threshold`` (docs/design.md Section 9).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional

import numpy as np

from app.logging_setup import StageLogger
from app.types import AudioChunk, SpeechSegment
from app.vad.base import VoiceActivityDetector

_log = StageLogger("VAD")

DEFAULT_ENERGY_THRESHOLD = 350.0
DEFAULT_PADDING_MS = 200
DEFAULT_TRAILING_SILENCE_MS = 400
DEFAULT_MAX_SEGMENT_MS = 8000


def _rms(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    # numpy is already an established dependency of this application
    # (docs/deployment.md Section 1) -- used here rather than the stdlib
    # ``audioop`` module, which is deprecated (PEP 594) and removed in
    # Python 3.13.
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


class EnergyVAD(VoiceActivityDetector):
    def __init__(
        self,
        chunk_ms: int = 100,
        energy_threshold: float = DEFAULT_ENERGY_THRESHOLD,
        padding_ms: int = DEFAULT_PADDING_MS,
        trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS,
        max_segment_ms: int = DEFAULT_MAX_SEGMENT_MS,
    ) -> None:
        self._chunk_ms = chunk_ms
        self._energy_threshold = energy_threshold
        self._padding_chunks = max(1, round(padding_ms / chunk_ms))
        self._trailing_silence_chunks = max(1, round(trailing_silence_ms / chunk_ms))
        self._max_segment_chunks = max(1, round(max_segment_ms / chunk_ms))

        # Recent non-speech chunks, kept so a new segment can be given a
        # little leading context instead of starting exactly on the first
        # loud chunk.
        self._pre_buffer: Deque[AudioChunk] = deque(maxlen=self._padding_chunks)
        self._in_speech = False
        self._segment_chunks: List[AudioChunk] = []
        self._silence_run = 0  # consecutive below-threshold chunks while in speech

    def process(self, chunk: AudioChunk) -> Optional[SpeechSegment]:
        is_speech = _rms(chunk.pcm) >= self._energy_threshold

        if not self._in_speech:
            if is_speech:
                self._start_segment(chunk)
            else:
                self._pre_buffer.append(chunk)
            return None

        self._segment_chunks.append(chunk)
        self._silence_run = 0 if is_speech else self._silence_run + 1

        if self._silence_run >= self._trailing_silence_chunks:
            return self._close_segment(trim_trailing_silence=True)
        if len(self._segment_chunks) >= self._max_segment_chunks:
            _log.info(f"max segment duration reached ({self._max_segment_chunks * self._chunk_ms}ms) -- force-closing")
            return self._close_segment(trim_trailing_silence=False)
        return None

    def flush(self) -> Optional[SpeechSegment]:
        if not self._in_speech or not self._segment_chunks:
            self._reset()
            return None
        _log.info("end of stream while in speech -- flushing in-progress segment")
        return self._close_segment(trim_trailing_silence=False)

    def _start_segment(self, chunk: AudioChunk) -> None:
        self._in_speech = True
        self._segment_chunks = list(self._pre_buffer) + [chunk]
        self._silence_run = 0
        _log.info("speech started")

    def _close_segment(self, trim_trailing_silence: bool) -> SpeechSegment:
        chunks = self._segment_chunks
        if trim_trailing_silence:
            trim_count = max(0, self._silence_run - self._padding_chunks)
            if trim_count:
                trimmed = chunks[-trim_count:]
                chunks = chunks[:-trim_count]
                # The trimmed trailing-silence chunks are still silence --
                # reuse them as leading padding for whatever segment starts
                # next, instead of discarding useful context.
                for c in trimmed:
                    self._pre_buffer.append(c)

        segment = _build_segment(chunks, self._chunk_ms)
        duration_ms = (segment.end_ts - segment.start_ts) * 1000
        _log.info(f"speech ended ({duration_ms / 1000:.2f}s)")
        self._reset()
        return segment

    def _reset(self) -> None:
        self._in_speech = False
        self._segment_chunks = []
        self._silence_run = 0


def _build_segment(chunks: List[AudioChunk], chunk_ms: int) -> SpeechSegment:
    pcm = b"".join(c.pcm for c in chunks)
    first, last = chunks[0], chunks[-1]
    return SpeechSegment(
        pcm=pcm,
        sample_rate=first.sample_rate,
        channels=first.channels,
        start_ts=first.timestamp,
        end_ts=last.timestamp + chunk_ms / 1000.0,
    )
