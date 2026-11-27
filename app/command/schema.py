"""The intent schema contract: docs/intent_schema.md, made executable.

This module owns the supported intents, their required/optional
parameters, and the eleven ordered validation rules from
docs/intent_schema.md Section 5. It is pure Python/JSON logic with no
``pyneat`` dependency and no dependency on any other part of this
application — ``app/command/extractor.py`` is the only caller.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Set, Tuple

#: The supported intents (docs/intent_schema.md Section 2). ``UNKNOWN`` is
#: a first-class member, not a fallback bucket bolted on afterward.
INTENTS: Set[str] = {
    "MOVE",
    "STOP",
    "TURN_ON",
    "TURN_OFF",
    "SET_VALUE",
    "HORN_ON",
    "HORN_STOP",
    "STATUS_SYNC",
    "TOGGLE",
    "ADJUST_LIGHT",
    "RESET",
    "UNKNOWN",
}

#: Parameters each intent *requires* (docs/intent_schema.md Section 2 table).
REQUIRED_PARAMETERS: Dict[str, Set[str]] = {
    "MOVE": {"location"},
    "STOP": set(),
    "TURN_ON": {"device"},
    "TURN_OFF": {"device"},
    "SET_VALUE": {"device", "value"},
    "HORN_ON": {"device"},
    "HORN_STOP": {"device"},
    "STATUS_SYNC": set(),
    "TOGGLE": {"device"},
    "ADJUST_LIGHT": {"device", "direction"},
    "RESET": set(),
    "UNKNOWN": set(),
}

#: Parameters each intent *may* additionally carry (docs/intent_schema.md Section 2 table).
#: ``UNKNOWN``'s only optional parameter is ``reason`` (docs/intent_schema.md Section 2.0) --
#: no other key is defined for it. ``HORN_ON``/``HORN_STOP``'s ``device`` is always "speaker" --
#: fixed, not free text, but still carried as a parameter for symmetry with TURN_ON/TURN_OFF.
OPTIONAL_PARAMETERS: Dict[str, Set[str]] = {
    "MOVE": set(),
    "STOP": {"target"},
    "TURN_ON": {"location"},
    "TURN_OFF": {"location"},
    "SET_VALUE": {"location", "unit"},
    "HORN_ON": set(),
    "HORN_STOP": set(),
    "STATUS_SYNC": {"device", "status"},
    "TOGGLE": set(),
    "ADJUST_LIGHT": set(),
    "RESET": set(),
    "UNKNOWN": {"reason"},
}

#: Union of required + optional, per intent -- anything else is stripped (rule 11).
ALLOWED_PARAMETERS: Dict[str, Set[str]] = {
    intent: REQUIRED_PARAMETERS[intent] | OPTIONAL_PARAMETERS[intent] for intent in INTENTS
}

#: Parameters normalized to lower_snake_case free text (docs/intent_schema.md Section 2.1).
_SLUG_PARAMETERS: Set[str] = {"location", "device"}

#: Parameters that must be a plain string (after slug normalization where applicable).
_STRING_PARAMETERS: Set[str] = {"location", "device", "unit", "target", "reason", "status", "direction"}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class SchemaValidationError(Exception):
    """Raised by :func:`parse_and_validate` on the first failing rule.

    Always caught by ``CommandExtractor`` (docs/data_flow.md Section 8: "never
    raises") and translated into ``StructuredCommand(valid=False, error=...)``.
    Never allowed to propagate out of ``app/command/extractor.py``.
    """

    def __init__(self, rule: str, detail: str) -> None:
        super().__init__(f"{rule}: {detail}")
        self.rule = rule
        self.detail = detail


def normalize_slug(value: str) -> str:
    """``lower_snake_case`` normalization (docs/intent_schema.md Section 2.1).

    ``"the Kitchen"`` -> ``"kitchen"``, ``"living room"`` -> ``"living_room"``.
    """

    lowered = value.strip().lower()
    slug = _SLUG_RE.sub("_", lowered)
    return slug.strip("_")


def _strip_code_fence(raw: str) -> str:
    """Best-effort recovery for a model that wraps JSON in a code fence.

    docs/intent_schema.md Section 5, rule 2: models sometimes do this despite
    being told not to; stripping a leading/trailing ``` fence (optionally
    ```json) is attempted before giving up on the string as invalid JSON.
    """

    text = raw.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines:
        lines = lines[1:]  # drop opening fence line (``` or ```json)
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_and_validate(raw_output: str) -> Tuple[str, Dict[str, Any]]:
    """Run every rule in docs/intent_schema.md Section 5, in order.

    Returns ``(intent, parameters)`` on success, with parameters filtered to
    only the keys allowed for that intent (rule 11) and ``location``/``device``
    normalized to ``lower_snake_case`` (Section 2.1). Raises
    :class:`SchemaValidationError` naming the first failing rule otherwise.
    """

    # Rule 1: empty_output
    if raw_output is None or not raw_output.strip():
        raise SchemaValidationError("empty_output", "raw output is empty or whitespace-only")

    candidate = _strip_code_fence(raw_output)

    # Rule 2: not_json
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError("not_json", f"could not parse as JSON: {exc}") from exc

    # Rule 3: not_object
    if not isinstance(parsed, dict):
        raise SchemaValidationError(
            "not_object", f"parsed JSON is a {type(parsed).__name__}, not an object"
        )

    # Rule 4: missing_intent
    if "intent" not in parsed:
        raise SchemaValidationError("missing_intent", "no 'intent' key")

    intent = parsed["intent"]

    # Rule 5: unknown_intent (case-sensitive; "move" is rejected, not coerced)
    if intent not in INTENTS:
        raise SchemaValidationError(
            "unknown_intent", f"{intent!r} is not one of {sorted(INTENTS)}"
        )

    # Rule 6: missing_parameters_key
    if "parameters" not in parsed:
        raise SchemaValidationError("missing_parameters_key", "no 'parameters' key")

    parameters = parsed["parameters"]

    # Rule 7: parameters_not_object
    if not isinstance(parameters, dict):
        raise SchemaValidationError(
            "parameters_not_object",
            f"'parameters' is a {type(parameters).__name__}, not an object",
        )

    # Rule 8: extra_top_level_key
    extra_top_level = set(parsed.keys()) - {"intent", "parameters"}
    if extra_top_level:
        raise SchemaValidationError(
            "extra_top_level_key", f"unexpected top-level key(s): {sorted(extra_top_level)}"
        )

    # Rule 9: missing_required_parameter (checked against the *original* parameters,
    # before any extra-key stripping, so a required key can never be hidden by rule 11)
    required = REQUIRED_PARAMETERS[intent]
    missing = required - set(parameters.keys())
    if missing:
        raise SchemaValidationError(
            "missing_required_parameter",
            f"{intent} requires {sorted(required)}, missing {sorted(missing)}",
        )

    # Rule 11: extra_parameter_key -- stripped (not a hard failure). Applied before rule 10
    # so a hallucinated, unrecognized key's type is never scrutinized: it is discarded
    # entirely, not partially validated (docs/intent_schema.md Section 5, rule 11).
    allowed = ALLOWED_PARAMETERS[intent]
    cleaned: Dict[str, Any] = {key: value for key, value in parameters.items() if key in allowed}

    # Rule 10: wrong_parameter_type -- checked only on the surviving, recognized keys.
    for key, value in list(cleaned.items()):
        if key in _STRING_PARAMETERS:
            if not isinstance(value, str):
                raise SchemaValidationError(
                    "wrong_parameter_type",
                    f"'{key}' must be a string, got {type(value).__name__}",
                )
            cleaned[key] = normalize_slug(value) if key in _SLUG_PARAMETERS else value
        elif key == "value":
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise SchemaValidationError(
                    "wrong_parameter_type",
                    f"'value' must be a number or string, got {type(value).__name__}",
                )

    if intent == "STATUS_SYNC":
        device = cleaned.get("device")
        status = cleaned.get("status")
        if device is not None and device not in {"front_light", "interior_light", "horn"}:
            raise SchemaValidationError("invalid_parameter", "unsupported synchronization device")
        if status is not None and (device is None or status not in {"on", "off", "full"}):
            raise SchemaValidationError("invalid_parameter", "status requires a device and on, off, or full")
        if status == "full" and device != "front_light":
            raise SchemaValidationError("invalid_parameter", "full is only supported for the front light")
    elif intent == "TOGGLE" and cleaned["device"] not in {"front_light", "interior_light"}:
        raise SchemaValidationError("invalid_parameter", "unsupported toggle device")
    elif intent == "ADJUST_LIGHT" and (cleaned["device"] not in {"front_light", "interior_light"}
                                       or cleaned["direction"] not in {"brighter", "dimmer"}):
        raise SchemaValidationError("invalid_parameter", "unsupported lighting adjustment")

    return intent, cleaned
