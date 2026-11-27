"""Detect the configured wake word at the start of a transcript."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Iterable, Optional

from app.types import Transcript, WakeResult

#: Common ways people naturally lead into a wake word ("Hey James", "OK James") --
#: matched as an optional prefix, not part of the wake word itself.
DEFAULT_GREETINGS = ("hey", "heay", "ok", "okay", "hi")


class WakeWordDetector(ABC):
    """Determine whether a transcript starts with the wake word."""

    @abstractmethod
    def detect(self, transcript: Transcript) -> WakeResult:
        ...


class TranscriptWakeWordDetector(WakeWordDetector):
    """Match ``wake_word`` case-insensitively as a transcript prefix.

    An optional greeting ("Hey", "OK", ...) and a trailing comma/colon right after the wake
    word are both tolerated -- "Hey James, move to the kitchen" and "James move to the kitchen"
    both wake the pipeline identically.
    """

    def __init__(self, wake_word: str = "james", greetings: Optional[Iterable[str]] = None) -> None:
        normalized_wake_word = " ".join(wake_word.split())
        if not normalized_wake_word:
            raise ValueError("wake_word must be non-empty")

        greeting_list = list(DEFAULT_GREETINGS) if greetings is None else list(greetings)
        greeting_prefix = ""
        if greeting_list:
            greeting_alt = "|".join(re.escape(" ".join(g.split())) for g in greeting_list if g.strip())
            if greeting_alt:
                greeting_prefix = rf"(?:(?:{greeting_alt})\s*[,:]?\s+)?"

        self._pattern = re.compile(
            rf"^{greeting_prefix}{re.escape(normalized_wake_word)}\s*[,:]?(?:\s+|$)", re.IGNORECASE
        )

    def detect(self, transcript: Transcript) -> WakeResult:
        match = self._pattern.match(transcript.text.strip())
        if match is None:
            return WakeResult(woken=False, command_text="")
        return WakeResult(woken=True, command_text=transcript.text.strip()[match.end() :].strip())