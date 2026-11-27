"""``ASR``: turns a closed ``SpeechSegment`` into a ``Transcript``.

docs/data_flow.md Section 3. The real implementation
(:class:`platforms.sima.asr_backend.WhisperASR`) lives behind the
``platforms/sima`` boundary and is the only place ``pyneat`` is imported for
the audio path; :class:`app.asr.mock.MockASR` implements the same interface
with no I/O for tests and for running the pipeline without a board.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.types import SpeechSegment, Transcript


class ASR(ABC):
    @abstractmethod
    def transcribe(self, segment: SpeechSegment) -> Transcript:
        """Never raises for routine no-speech/low-confidence outcomes --
        those are represented via ``Transcript.ignored``/``ignored_reason``
        (docs/data_flow.md Section 3). Raises :class:`app.errors.ASRError`
        for genuine failures (MLA error, malformed audio)."""
