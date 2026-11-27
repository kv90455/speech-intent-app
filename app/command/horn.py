"""Shared HORN_ON/HORN_STOP phrase matching, tolerant of accent/ASR mis-transcription.

Both ``RuleBasedCommandRecognizer`` (is this command-shaped at all) and
``RuleBasedIntentResolver`` (which of the two horn intents) need the exact same phrase set and
tolerance, so it is defined exactly once here rather than duplicated.

docs/intent_schema.md: ``HORN_ON``/``HORN_STOP`` take no parameters -- there is nothing to
disambiguate, only whether the phrase was heard at all. That makes two layers of tolerance safe
here in a way they would not be for open-ended text like a location or device name:

1. **Aliases** -- an exact (case-insensitive) list of known mis-transcriptions, configured via
   ``horn.on_aliases``/``horn.off_aliases`` (see ``app/config.py``). This is the recommended fix
   for a specific, reproducible accent/ASR mismatch: run with ``--debug-level 3``, see what the
   raw transcript actually says (e.g. "moot" instead of "mute"), and add exactly that string.
2. **Fuzzy similarity** -- a ``difflib`` ratio against the canonical phrases, for variation that
   was not anticipated. Kept conservative (default threshold 0.75) because short single-word
   phrases like "mute" have very little room for a safe fuzzy margin (docs/data_flow.md's
   general principle of not guessing meaning that was not said); the alias list, not a lower
   threshold, is the intended way to handle short-word mis-transcriptions.
"""

from __future__ import annotations

import difflib
import re
from typing import Iterable, Optional, Tuple

_PUNCTUATION_RE = re.compile(r"[^\w\s]")

#: Canonical trigger phrases (docs/intent_schema.md Section 2/3).
HORN_ON_PHRASES: Tuple[str, ...] = ("horn on", "make some noise", "make noise")
HORN_STOP_PHRASES: Tuple[str, ...] = ("mute", "horn off", "horn stop")
_EXACT_HORN_ON_PHRASES = {"horn", "honk", "beep"}

DEFAULT_FUZZY_THRESHOLD = 0.75

#: A leading verb that already has its own dedicated intent (MOVE/STOP/TURN_ON/TURN_OFF/
#: SET_VALUE) is never a horn command, however textually close ("turn on" vs "horn on") --
#: without this guard a bare, deviceless "turn on" would fuzzily match "horn on".
_OTHER_VERB_PREFIX_RE = re.compile(
    r"^(?:turn|switch|set|move|go|navigate|head|drive|stop|halt)\b", re.IGNORECASE
)


def _normalize(text: str) -> str:
    return _PUNCTUATION_RE.sub("", text).strip().lower()


def match_horn_intent(
    text: str,
    on_aliases: Iterable[str] = (),
    off_aliases: Iterable[str] = (),
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> Optional[str]:
    """Returns ``"HORN_ON"``, ``"HORN_STOP"``, or ``None``."""

    candidate = _normalize(text)
    if not candidate:
        return None

    on_aliases_normalized = {_normalize(alias) for alias in on_aliases if alias.strip()}
    off_aliases_normalized = {_normalize(alias) for alias in off_aliases if alias.strip()}

    if candidate in on_aliases_normalized:
        return "HORN_ON"
    if candidate in off_aliases_normalized:
        return "HORN_STOP"

    if candidate in _EXACT_HORN_ON_PHRASES:
        return "HORN_ON"

    if _OTHER_VERB_PREFIX_RE.match(text.strip()):
        return None

    best_intent: Optional[str] = None
    best_score = 0.0
    for intent, phrases in (("HORN_ON", HORN_ON_PHRASES), ("HORN_STOP", HORN_STOP_PHRASES)):
        for phrase in phrases:
            score = difflib.SequenceMatcher(None, candidate, phrase).ratio()
            if score > best_score:
                best_score, best_intent = score, intent

    return best_intent if best_score >= fuzzy_threshold else None
