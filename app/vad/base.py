"""``VoiceActivityDetector``: turns a chunk stream into closed utterances.

docs/design.md Section 8: this is the one component in the pipeline with
meaningful internal state -- deciding "this utterance has ended" is
inherently a function of recent history, not one chunk in isolation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.types import AudioChunk, SpeechSegment


class VoiceActivityDetector(ABC):
    @abstractmethod
    def process(self, chunk: AudioChunk) -> Optional[SpeechSegment]:
        """Feed one chunk in. Returns a closed ``SpeechSegment`` iff this
        chunk closed an utterance (trailing silence or the max-duration
        safety cap); otherwise ``None``."""

    @abstractmethod
    def flush(self) -> Optional[SpeechSegment]:
        """Force-close and return any in-progress segment.

        Called when the underlying ``AudioSource`` is exhausted (e.g. end of
        a WAV file) so a trailing utterance with no recorded trailing silence
        is not silently dropped. Returns ``None`` if nothing was in progress.
        """
