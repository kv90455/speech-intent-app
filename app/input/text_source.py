"""``TextTranscriptSource``: the stdin-driven ``TranscriptSource``.

docs/design.md Section 5/6.6: wraps a typed line directly as a ``Transcript``
with no VAD, no ASR, and no ``pyneat`` import anywhere on this path. This is
what lets ``--input text`` run with zero MLA interaction.

Reads via ``stream.readline()`` rather than the ``input()`` builtin so a test
can inject an ``io.StringIO`` in place of ``sys.stdin`` -- behaviorally
identical (end-of-stream is ``None`` either way), just more testable.
"""

from __future__ import annotations

import sys
from typing import IO, Optional

from app.logging_setup import StageLogger
from app.types import Transcript

_log = StageLogger("INPUT")


class TextTranscriptSource:
    """Implements ``TranscriptSource`` by reading lines from a text stream."""

    def __init__(self, default_language: str = "en", stream: Optional[IO[str]] = None) -> None:
        self._language = default_language
        self._stream: IO[str] = stream if stream is not None else sys.stdin

    def read(self) -> Optional[Transcript]:
        while True:
            line = self._stream.readline()
            if line == "":
                _log.info("end of input")
                return None
            text = line.rstrip("\n").rstrip("\r")
            if not text.strip():
                continue  # skip blank lines rather than emit an empty Transcript
            _log.info(f'"{text}"')
            return Transcript(
                text=text,
                language=self._language,
                source="text",
                no_speech_prob=None,
                avg_logprob=None,
                duration_s=0.0,
            )
