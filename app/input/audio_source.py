"""``AudioTranscriptSource``: composes AudioSource -> VAD -> ASR -> Transcript.

docs/data_flow.md's "Path A (audio)": ``PCM bytes -> AudioChunk -> [VAD] ->
SpeechSegment -> [ASR] -> Transcript``. This class is the only place that
wires those three interfaces together; it does not know or care whether the
concrete ``AudioSource``/``ASR`` are the real ``FileAudioSource``/
``WhisperASR`` or ``MockAudioSource``/``MockASR`` -- keeping it symmetrical
with ``TextTranscriptSource`` (docs/design.md Section 6.6): downstream of
``TranscriptSource.read()``, text and file input are indistinguishable.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter_ns
from typing import Optional

from app.asr.base import ASR
from app.audio.base import AudioSource
from app.errors import PipelineError
from app.input.base import TranscriptSource
from app.types import SpeechSegment, Transcript
from app.vad.base import VoiceActivityDetector


class AudioTranscriptSource(TranscriptSource):
    def __init__(
        self,
        audio_source: AudioSource,
        vad: VoiceActivityDetector,
        asr: ASR,
        *,
        started: bool = False,
        show_timing: bool = False,
    ) -> None:
        """``started=True`` lets a caller (``app/__main__.py``) call
        ``audio_source.start()`` itself first, so a bad file/format fails
        fast at startup rather than on the first ``read()``. Tests
        constructing this directly with a fresh, unstarted source leave this
        ``False`` and get the lazy-start behavior."""

        self._audio_source = audio_source
        self._vad = vad
        self._asr = asr
        self._started = started
        self._stopped = False
        self._show_timing = show_timing

    def read(self) -> Optional[Transcript]:
        if self._stopped:
            return None
        if not self._started:
            # Marked before calling start(), not after: a failed start()
            # (missing file, bad format -- app/audio/format.py) must not be
            # retried on every subsequent read() call, which would turn one
            # startup error into an infinite loop instead of a clean exit.
            self._started = True
            try:
                self._audio_source.start()
            except PipelineError:
                self._stopped = True
                raise

        vad_ns = 0
        while True:
            chunk = self._audio_source.read()
            if chunk is None:
                # End of stream: flush any in-progress utterance rather than
                # silently dropping a trailing command with no recorded
                # trailing silence (app/vad/base.py's ``flush()``).
                start_ns = perf_counter_ns() if self._show_timing else None
                segment = self._vad.flush()
                if start_ns is not None:
                    vad_ns += perf_counter_ns() - start_ns
                self._audio_source.stop()
                self._stopped = True
                if segment is None:
                    return None
                return self._transcribe(segment, vad_ns)

            start_ns = perf_counter_ns() if self._show_timing else None
            segment = self._vad.process(chunk)
            if start_ns is not None:
                vad_ns += perf_counter_ns() - start_ns
            if segment is not None:
                return self._transcribe(segment, vad_ns)
            # else: no utterance closed yet, keep pulling chunks.

    def _transcribe(self, segment: SpeechSegment, vad_ns: int) -> Transcript:
        if not self._show_timing:
            return self._asr.transcribe(segment)
        start_ns = perf_counter_ns()
        transcript = self._asr.transcribe(segment)
        elapsed_ns = perf_counter_ns() - start_ns
        return replace(
            transcript,
            vad_processing_ms=vad_ns / 1_000_000,
            transcription_time_ms=elapsed_ns / 1_000_000,
        )
