"""``RuleBasedIntentResolver``: deterministic pattern matching, no model.

This is the primary resolver in the default configuration
(docs/data_flow.md Section 7): plain text pattern matching against the
intents in docs/intent_schema.md. It never touches ``pyneat`` and never
raises. On a clear match it returns a high fixed confidence; on no match it
returns ``intent="UNKNOWN"`` with confidence ``0.0`` -- which is also exactly
the signal a ``FallbackIntentResolver`` (Phase 8) uses to decide to try an
SLM instead.

Device/location vocabulary here is intentionally small and free-text-first
(docs/intent_schema.md Section 2.1: "free text, not restricted to an enum in
the initial implementation"). It exists to demonstrate all eight intents
end-to-end, not to be an exhaustive parser.
"""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, Optional, Tuple

from app.command.forklift import match_forklift_command, match_reset_alias
from app.command.horn import DEFAULT_FUZZY_THRESHOLD, match_horn_intent
from app.types import IntentResult

_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)

_MOVE_RE = re.compile(
    r"^(?:move|go|navigate|head|drive)\s+(?:to\s+)?(?P<location>.+)$", re.IGNORECASE
)
_STOP_RE = re.compile(r"^(?:stop|halt)(?:\s+(?P<target>.+))?$", re.IGNORECASE)
_TURN_RE = re.compile(
    r"^(?:turn|switch)\s+(?P<state>on|off)\s+(?P<rest>.+)$", re.IGNORECASE
)
_SET_RE = re.compile(r"^set\s+(?P<rest>.+?)\s+to\s+(?P<value_part>.+)$", re.IGNORECASE)
_DEVICE_IN_LOCATION_RE = re.compile(
    r"^(?P<device_part>.+?)\s+in\s+(?:the\s+)?(?P<location_part>.+)$", re.IGNORECASE
)
_PERCENT_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)\s*(?:%|percent)$", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)$")

#: Known device vocabulary, mapping surface forms (including plurals/synonyms)
#: to a canonical name. Free text not in this map is still accepted verbatim
#: (docs/intent_schema.md Section 2.1) -- this map only helps split a device
#: name apart from a location phrase in front of it.
_DEVICE_WORDS: Dict[str, str] = {
    "light": "light",
    "lights": "light",
    "lamp": "lamp",
    "lamps": "lamp",
    "fan": "fan",
    "fans": "fan",
    "heater": "heater",
    "thermostat": "thermostat",
    "tv": "tv",
    "television": "tv",
    "speaker": "speaker",
    "speakers": "speaker",
    "ac": "ac",
    "air conditioner": "ac",
}

_REASON_NOT_SUPPORTED = "not a supported command"


def _strip_article(text: str) -> str:
    return _ARTICLE_RE.sub("", text.strip()).strip()


def _extract_device_and_location(rest: str) -> Tuple[Optional[str], Optional[str]]:
    """Split ``"<maybe-location> <device>"`` or ``"<device> in <location>"``.

    Returns ``(device, location)``; either may be ``None`` if not present.
    Unrecognized device vocabulary falls back to using the whole phrase
    verbatim as the device name (still schema-valid, just not location-split).
    """

    text = _strip_article(rest)
    if not text:
        return None, None

    explicit = _DEVICE_IN_LOCATION_RE.match(text)
    if explicit:
        device_part = _strip_article(explicit.group("device_part"))
        location_part = explicit.group("location_part").strip()
        device = _DEVICE_WORDS.get(device_part.lower(), device_part)
        return (device or None), (location_part or None)

    words = text.split()
    if len(words) >= 2:
        two_word = " ".join(words[-2:]).lower()
        if two_word in _DEVICE_WORDS:
            location_words = words[:-2]
            return _DEVICE_WORDS[two_word], (" ".join(location_words) or None)
    if words:
        one_word = words[-1].lower()
        if one_word in _DEVICE_WORDS:
            location_words = words[:-1]
            return _DEVICE_WORDS[one_word], (" ".join(location_words) or None)

    # No recognized device word: treat the whole phrase as the device, verbatim.
    return text, None


def _parse_value(value_part: str) -> Tuple[object, Optional[str]]:
    """Parse ``"50 percent"``/``"50%"``/``"3"``/``"on"`` into ``(value, unit)``."""

    text = value_part.strip()

    percent_match = _PERCENT_RE.match(text)
    if percent_match:
        num = percent_match.group("num")
        value: object = int(float(num)) if float(num).is_integer() else float(num)
        return value, "percent"

    number_match = _NUMBER_RE.match(text)
    if number_match:
        num = number_match.group("num")
        value = int(float(num)) if float(num).is_integer() else float(num)
        return value, None

    return text, None


def _result(intent: str, parameters: dict, confidence: float) -> IntentResult:
    raw_output = json.dumps({"intent": intent, "parameters": parameters})
    return IntentResult(
        intent=intent,
        parameters=parameters,
        confidence=confidence,
        source="rule",
        raw_output=raw_output,
    )


class RuleBasedIntentResolver:
    """Deterministic resolver for supported intents. Implements ``IntentResolver``."""

    #: Confidence returned on a clear, unambiguous pattern match.
    MATCH_CONFIDENCE = 0.95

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

    def resolve(self, command_text: str) -> IntentResult:
        text = (command_text or "").strip()
        if not text:
            return _result("UNKNOWN", {"reason": _REASON_NOT_SUPPORTED}, 0.0)

        if match_reset_alias(text, self._reset_aliases):
            return _result("RESET", {}, self.MATCH_CONFIDENCE)

        forklift = match_forklift_command(text)
        if forklift is not None:
            intent, parameters = forklift
            return _result(intent, parameters, self.MATCH_CONFIDENCE)

        stop_match = _STOP_RE.match(text)
        if stop_match:
            parameters: dict = {}
            target = stop_match.group("target")
            if target:
                parameters["target"] = target.strip()
            return _result("STOP", parameters, self.MATCH_CONFIDENCE)

        move_match = _MOVE_RE.match(text)
        if move_match:
            location = _strip_article(move_match.group("location"))
            if location:
                return _result("MOVE", {"location": location}, self.MATCH_CONFIDENCE)

        turn_match = _TURN_RE.match(text)
        if turn_match:
            state = turn_match.group("state").lower()
            device, location = _extract_device_and_location(turn_match.group("rest"))
            if device:
                parameters = {"device": device}
                if location:
                    parameters["location"] = location
                intent = "TURN_ON" if state == "on" else "TURN_OFF"
                return _result(intent, parameters, self.MATCH_CONFIDENCE)

        horn_intent = match_horn_intent(
            text,
            on_aliases=self._horn_on_aliases,
            off_aliases=self._horn_off_aliases,
            fuzzy_threshold=self._horn_fuzzy_threshold,
        )
        if horn_intent:
            return _result(horn_intent, {"device": "speaker"}, self.MATCH_CONFIDENCE)

        set_match = _SET_RE.match(text)
        if set_match:
            device, location = _extract_device_and_location(set_match.group("rest"))
            if device:
                value, unit = _parse_value(set_match.group("value_part"))
                parameters = {"device": device, "value": value}
                if location:
                    parameters["location"] = location
                if unit:
                    parameters["unit"] = unit
                return _result("SET_VALUE", parameters, self.MATCH_CONFIDENCE)

        return _result("UNKNOWN", {"reason": _REASON_NOT_SUPPORTED}, 0.0)
