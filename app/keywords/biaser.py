"""``KeywordBiaser``: correct near-misses of the wake word before ``WakeWordDetector`` runs.

docs/component_map.md and docs/data_flow.md Section 4: the runtime's Whisper endpoint exposes no
per-token logprobs or n-best list, so keyword prioritization cannot be ASR hypothesis rescoring --
it has to operate on the transcript string after the fact, here. ``PassthroughKeywordBiaser`` is
the documented no-op; ``FuzzyWakeWordBiaser`` is the real implementation: if the word(s) right
after an optional greeting ("Hey", "OK", ...) are close enough (edit-distance ratio, plus an
explicit alias list for known consistent mis-transcriptions) to the configured wake word, they
are rewritten to the canonical wake word so ``TranscriptWakeWordDetector``'s prefix match still
fires. The greeting itself, if present, is left untouched -- ``TranscriptWakeWordDetector``
already tolerates it directly, so there is exactly one place that knows about greetings, not two
components silently agreeing on the same list by coincidence.
"""

from __future__ import annotations

import difflib
import re
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Iterable, Optional

from app.logging_setup import StageLogger
from app.types import Transcript
from app.wakeword.detector import DEFAULT_GREETINGS

_log = StageLogger("KEYWORD")

_PUNCTUATION_RE = re.compile(r"[^\w\s]")

DEFAULT_SIMILARITY_THRESHOLD = 0.6


class KeywordBiaser(ABC):
    """Rewrites ``Transcript.text`` before it reaches ``WakeWordDetector``."""

    @abstractmethod
    def bias(self, transcript: Transcript) -> Transcript:
        ...


class PassthroughKeywordBiaser(KeywordBiaser):
    """No-op: returns its input unchanged."""

    def bias(self, transcript: Transcript) -> Transcript:
        return transcript


class FuzzyWakeWordBiaser(KeywordBiaser):
    """Rewrites a leading near-miss of the wake word to the canonical spelling.

    Only ever touches the first one or two words of the transcript (the wake word is always a
    prefix -- see ``TranscriptWakeWordDetector``); everything after it, including the command
    text, is left untouched. A candidate is accepted if it exactly matches a configured alias
    (a known, consistent mis-transcription, e.g. "chains" for "James") or if its
    ``difflib.SequenceMatcher`` ratio against the wake word is at or above
    ``similarity_threshold``.
    """

    def __init__(
        self,
        wake_word: str = "james",
        aliases: Optional[Iterable[str]] = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_leading_words: int = 2,
        greetings: Optional[Iterable[str]] = None,
    ) -> None:
        normalized_wake_word = " ".join(wake_word.split())
        if not normalized_wake_word:
            raise ValueError("wake_word must be non-empty")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError(f"similarity_threshold must be within [0.0, 1.0], got {similarity_threshold}")

        self._wake_word = normalized_wake_word
        self._wake_word_lower = normalized_wake_word.lower()
        self._aliases = {alias.lower().strip() for alias in (aliases or []) if alias.strip()}
        self._threshold = similarity_threshold
        wake_word_tokens = normalized_wake_word.split()
        self._max_leading_words = max(max_leading_words, len(wake_word_tokens))
        greeting_list = DEFAULT_GREETINGS if greetings is None else greetings
        self._greetings = {_normalize(g) for g in greeting_list if g.strip()}

    def bias(self, transcript: Transcript) -> Transcript:
        stripped = transcript.text.strip()
        if not stripped:
            return transcript

        words = stripped.split()

        # A recognized greeting is left alone here -- TranscriptWakeWordDetector already
        # tolerates it as an optional prefix; only the word(s) right after it are candidates
        # for wake-word correction.
        offset = 1 if words and _normalize(words[0]) in self._greetings else 0
        remaining = words[offset:]
        limit = min(len(remaining), self._max_leading_words)

        best_span = 0
        best_score = 0.0
        for span in range(1, limit + 1):
            candidate = _normalize(" ".join(remaining[:span]))
            if not candidate:
                continue
            if candidate in self._aliases:
                score = 1.0
            elif candidate.startswith(self._wake_word_lower) and candidate != self._wake_word_lower:
                continue  # e.g. "jameson" -- a distinct, longer word, not a typo of the wake word
            else:
                score = difflib.SequenceMatcher(None, candidate, self._wake_word_lower).ratio()
            if score > best_score:
                best_score, best_span = score, span

        if best_span == 0 or best_score < self._threshold:
            return transcript

        leading = " ".join(remaining[:best_span])
        if leading.lower() == self._wake_word_lower:
            return transcript  # already exact -- nothing to correct

        corrected_words = words[:offset] + [self._wake_word] + remaining[best_span:]
        corrected_text = " ".join(corrected_words)
        _log.info(f'corrected {leading!r} -> {self._wake_word!r} (similarity {best_score:.2f})', level=2)
        return replace(transcript, text=corrected_text)


def _normalize(text: str) -> str:
    return _PUNCTUATION_RE.sub("", text).strip().lower()
