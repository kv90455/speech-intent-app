"""``MockAudioSource``: a scripted ``AudioSource`` for tests, no file I/O.

Lets ``AudioTranscriptSource``/VAD tests exercise the full
``AudioSource -> VAD -> ASR -> Transcript`` chain without any real audio file
or hardware (docs/component_map.md: "off-board testable").
"""

from __future__ import annotations

from typing import List, Optional

from app.audio.base import AudioSource
from app.types import AudioChunk


class MockAudioSource(AudioSource):
    def __init__(self, chunks: List[AudioChunk]) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def read(self) -> Optional[AudioChunk]:
        if self._index >= len(self._chunks):
            return None
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def stop(self) -> None:
        self.stopped = True
