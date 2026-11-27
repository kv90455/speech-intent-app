"""``MockASR``: a scripted ``ASR`` for tests and pyneat-free pipeline wiring.

Supports the same three configurations as ``MockSLMBackend`` (Phase 2's
``app/slm/mock.py``), for consistency: a fixed list of responses consumed in
order, a callable that computes a response from the ``SpeechSegment``, or
error injection. Never touches ``pyneat``.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from app.asr.base import ASR
from app.errors import ASRError
from app.types import SpeechSegment, Transcript


class MockASR(ASR):
    def __init__(
        self,
        responses: Optional[List[str]] = None,
        response_fn: Optional[Callable[[SpeechSegment], str]] = None,
        fail: bool = False,
        language: str = "en",
    ) -> None:
        self._responses = list(responses) if responses is not None else None
        self._response_fn = response_fn
        self._fail = fail
        self._language = language
        self.calls: List[SpeechSegment] = []

    def transcribe(self, segment: SpeechSegment) -> Transcript:
        self.calls.append(segment)
        if self._fail:
            raise ASRError("MockASR configured to fail")

        if self._response_fn is not None:
            text = self._response_fn(segment)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            text = ""

        return Transcript(
            text=text,
            language=self._language,
            source="asr",
            duration_s=segment.end_ts - segment.start_ts,
        )
