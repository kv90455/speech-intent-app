"""``TranscriptSource``: the seam where audio and text input converge.

docs/design.md Section 5: anything that can produce a ``Transcript`` can drive
the whole pipeline below it. Phase 2 provides only
:class:`app.input.text_source.TextTranscriptSource`.
``AudioTranscriptSource`` (composing an ``AudioSource``, a
``VoiceActivityDetector``, and an ``ASR``) is Phase 3+ scope.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.types import Transcript


class TranscriptSource(ABC):
    @abstractmethod
    def read(self) -> Optional[Transcript]:
        """Return the next ``Transcript``, or ``None`` at end-of-stream."""
