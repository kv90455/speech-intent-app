"""``CommandRecognizer``: is this text even shaped like a supported command.

docs/component_map.md: this answers "is this a supported shape of command,"
not "what does it mean" (that is ``IntentResolver``'s job) and not "which
keywords appear" (that is ``KeywordDetector``'s job, added in Phase 7). Kept
deliberately small and separate so each concern stays independently
replaceable and testable.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Iterable

from app.command.forklift import match_forklift_command, match_reset_alias
from app.command.horn import DEFAULT_FUZZY_THRESHOLD, match_horn_intent

_COMMAND_VERB_PATTERNS = [
    re.compile(r"\bmove\b", re.IGNORECASE),
    re.compile(r"\bgo\b", re.IGNORECASE),
    re.compile(r"\bnavigate\b", re.IGNORECASE),
    re.compile(r"\bhead\b", re.IGNORECASE),
    re.compile(r"\bdrive\b", re.IGNORECASE),
    re.compile(r"\bstop\b", re.IGNORECASE),
    re.compile(r"\bhalt\b", re.IGNORECASE),
    re.compile(r"\bturn\s+on\b", re.IGNORECASE),
    re.compile(r"\bturn\s+off\b", re.IGNORECASE),
    re.compile(r"\bswitch\s+on\b", re.IGNORECASE),
    re.compile(r"\bswitch\s+off\b", re.IGNORECASE),
    re.compile(r"\bset\b", re.IGNORECASE),
]


class CommandRecognizer(ABC):
    """Answers: does this text look like a supported command shape at all."""

    @abstractmethod
    def recognize(self, text: str) -> bool:
        ...


class RuleBasedCommandRecognizer(CommandRecognizer):
    """Deterministic verb matching -- no model, no ambiguity.

    Horn commands are matched separately (``app/command/horn.py``) with alias/fuzzy tolerance
    for accented ASR output, rather than a plain bare-word regex.
    """

    def __init__(
        self,
        horn_on_aliases: Iterable[str] = (),
        horn_off_aliases: Iterable[str] = (),
        horn_fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
        reset_aliases: Iterable[str] = (),
    ) -> None:
        self._horn_on_aliases = tuple(horn_on_aliases)
        self._horn_off_aliases = tuple(horn_off_aliases)
        self._horn_fuzzy_threshold = horn_fuzzy_threshold
        self._reset_aliases = tuple(reset_aliases)

    def recognize(self, text: str) -> bool:
        if not text or not text.strip():
            return False
        if match_reset_alias(text, self._reset_aliases):
            return True
        if match_forklift_command(text) is not None:
            return True
        if any(pattern.search(text) for pattern in _COMMAND_VERB_PATTERNS):
            return True
        return (
            match_horn_intent(
                text,
                on_aliases=self._horn_on_aliases,
                off_aliases=self._horn_off_aliases,
                fuzzy_threshold=self._horn_fuzzy_threshold,
            )
            is not None
        )
