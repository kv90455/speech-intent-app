"""``AudioSource``: where raw PCM audio chunks come from.

docs/design.md Section 4. Phase 3 provides :class:`app.audio.file_source.FileAudioSource`
and :class:`app.audio.mock.MockAudioSource`. ``MicrophoneAudioSource`` (reading a
long-running ``arecord`` subprocess) is Phase 9 scope and is not implemented here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.types import AudioChunk


class AudioSource(ABC):
    @abstractmethod
    def start(self) -> None:
        """Open/prepare the underlying audio resource."""

    @abstractmethod
    def read(self) -> Optional[AudioChunk]:
        """Return the next ``AudioChunk``, or ``None`` at end-of-stream."""

    @abstractmethod
    def stop(self) -> None:
        """Release the underlying audio resource."""
