"""Map a compact SLM classification to the existing validated command schema."""

from __future__ import annotations

import json
import re

from app.slm.base import SLMBackend
from app.types import IntentResult

_COMMANDS = {
    "front_on": ("TURN_ON", {"device": "front_light"}),
    "front_off": ("TURN_OFF", {"device": "front_light"}),
    "front_full": ("SET_VALUE", {"device": "front_light", "value": "full"}),
    "front_toggle": ("TOGGLE", {"device": "front_light"}),
    "interior_on": ("TURN_ON", {"device": "interior_light"}),
    "interior_off": ("TURN_OFF", {"device": "interior_light"}),
    "interior_toggle": ("TOGGLE", {"device": "interior_light"}),
    "horn_on": ("HORN_ON", {"device": "speaker"}),
    "horn_off": ("HORN_STOP", {"device": "speaker"}),
    "reset": ("RESET", {}),
    "sync_all": ("STATUS_SYNC", {}),
    "sync_front": ("STATUS_SYNC", {"device": "front_light"}),
    "sync_front_on": ("STATUS_SYNC", {"device": "front_light", "status": "on"}),
    "sync_front_off": ("STATUS_SYNC", {"device": "front_light", "status": "off"}),
    "sync_front_full": ("STATUS_SYNC", {"device": "front_light", "status": "full"}),
    "sync_interior": ("STATUS_SYNC", {"device": "interior_light"}),
    "sync_interior_on": ("STATUS_SYNC", {"device": "interior_light", "status": "on"}),
    "sync_interior_off": ("STATUS_SYNC", {"device": "interior_light", "status": "off"}),
    "sync_horn": ("STATUS_SYNC", {"device": "horn"}),
    "sync_horn_on": ("STATUS_SYNC", {"device": "horn", "status": "on"}),
    "sync_horn_off": ("STATUS_SYNC", {"device": "horn", "status": "off"}),
    "front_dark": ("ADJUST_LIGHT", {"device": "front_light", "direction": "brighter"}),
    "front_bright": ("ADJUST_LIGHT", {"device": "front_light", "direction": "dimmer"}),
    "cabin_dark": ("ADJUST_LIGHT", {"device": "interior_light", "direction": "brighter"}),
    "cabin_bright": ("ADJUST_LIGHT", {"device": "interior_light", "direction": "dimmer"}),
}

_PROMPT = """Classify a vehicle cockpit voice command into exactly one label:
front_on, front_off, front_full, front_toggle, interior_on, interior_off, interior_toggle,
horn_on, horn_off, reset, sync_all, sync_front, sync_front_on, sync_front_off,
sync_front_full, sync_interior, sync_interior_on, sync_interior_off, sync_horn,
sync_horn_on, sync_horn_off, unknown. Sync reports a status; it is not switching.
For visibility complaints use front_dark, front_bright, cabin_dark, cabin_bright.
"it's too dark", "it's too dark outside", "visibility is low", "I cannot see anything" => front_dark.
"it's too bright", "it's too bright outside", "lights are blinding me" => front_bright.
"it's too dark in the cabin", "cabin is too dark", "cannot see anything in cabin" => cabin_dark.
"it's too bright in the cabin", "cabin is too bright", "cabin lights are blinding me" => cabin_bright.
"es ist zu dunkel" => front_dark. Cabin/interior refers to cabin, not outside.
Reply with the label only. If uncertain or unrelated, reply unknown."""

_LIGHTING_PROMPT = ("Classify the request as TOO_DARK or TOO_BRIGHT. Only output the label. "
                    "Darkness and poor visibility mean TOO_DARK. Excess brightness and blinding "
                    "lights mean TOO_BRIGHT.")

_LIGHT_ACTION_PROMPT = ("Classify the cockpit command. Output only one label: front_on, front_off, "
                        "interior_on, interior_off, horn_on, horn_off, unknown. Cabin lights are "
                        "interior lights; headlights are front lights. If uncertain output unknown.")
_HORN_PROMPT = ("Classify the horn command. Output only HORN_ON, HORN_OFF, or UNKNOWN. "
                "HORN_ON means sound or honk the horn. HORN_OFF means stop or silence the horn. "
                "If unrelated output UNKNOWN.")
_STATUS_RESET_PROMPT = ("Classify the cockpit request as STATUS, RESET, or UNKNOWN. STATUS means "
                        "report current state. RESET means reset all functions. Output only the label.")
_STATUS_RESET_WORDS = re.compile(r"\b(?:status|reset|restart|reboot)\b", re.IGNORECASE)
_GLOBAL_STATUS_REQUEST = re.compile(
    r"(?:was\s+ist\s+(?:der|das)\s+status|"
    r"(?:give|report|tell|show|update)\s+(?:me\s+)?(?:the\s+)?(?:current\s+)?status)\s*[.!?]*",
    re.IGNORECASE,
)
_GLOBAL_RESET_REQUEST = re.compile(
    r"(?:please\s+)?(?:reset|restart|reboot)(?:\s+(?:everything|all(?:\s+the)?\s+functions|"
    r"(?:the\s+)?system))?(?:\s+please)?\s*[.!]*",
    re.IGNORECASE,
)
_HORN_WORDS = re.compile(r"\b(?:horn|honk|beep|hupe|hupen)\b", re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(?:not|never|no|don['’]?t|do\s+not|doesn['’]?t|didn['’]?t|"
    r"shouldn['’]?t|won['’]?t|wouldn['’]?t|nicht|kein|keine|keinen)\b",
    re.IGNORECASE,
)
_FRONT_WORDS = re.compile(r"\b(?:front\s*lights?|frontlicht|headlights?|headlamps?|fernlicht)\b", re.IGNORECASE)
_INTERIOR_WORDS = re.compile(
    r"\b(?:interior|cabin|cab|cockpit|overhead|innenlicht|innenbeleuchtung|innenraum|kabine)\b",
    re.IGNORECASE,
)
_LIGHT_WORDS = re.compile(r"\b(?:lights?|lighting|lamps?|beleuchtung|licht|innenlicht|innenbeleuchtung|frontlicht|frontlights?|headlights?|headlamps?)\b", re.IGNORECASE)
_ON_WORDS = re.compile(r"\b(?:on|activate|enable|illuminate|an|ein|einschalten)\b", re.IGNORECASE)
_OFF_WORDS = re.compile(r"\b(?:off|deactivate|disable|extinguish|aus|ausschalten)\b", re.IGNORECASE)
_UNSAFE_COMPOUND = re.compile(
    r"\b(?:if|unless|whether|when|would|should|could've|couldve|before|after|"
    r"and|then|also|or|but|wenn|falls|bevor|danach|und|oder|aber)\b|[;]",
    re.IGNORECASE,
)
_NO_VISIBILITY = re.compile(r"\b(?:i\s+)?(?:cannot|can['’]?t|can not)\s+see\s+anything\b", re.IGNORECASE)
_DARK = re.compile(r"\b(?:too\s+dark|visibility\s+is\s+low|zu\s+dunkel)\b", re.IGNORECASE)
_BRIGHT = re.compile(r"\b(?:too\s+bright|bright\s+outside|(?:lights?\s+(?:are|is)\s+)?blinding\s+me|zu\s+hell)\b", re.IGNORECASE)
_CABIN = re.compile(r"\b(?:cabin|cab|cockpit|innenraum|kabine)\b", re.IGNORECASE)
_OUTSIDE = re.compile(r"\b(?:outside|outdoors|draußen|draussen)\b", re.IGNORECASE)
_RHETORICAL_BRIGHT = re.compile(r"isn['’]?t\s+it\s+too\s+bright\s+in\s+here\s*[?.!]*", re.IGNORECASE)
_RHETORICAL_DARK = re.compile(r"isn['’]?t\s+it\s+too\s+dark\s+(?:in\s+)?here\s*[?.!]*", re.IGNORECASE)
_EXPLICIT_BRIGHT_OFF = re.compile(
    r"(?:it['’]s|its|it\s+is)\s+(?:too\s+bright(?:\s+outside)?|bright\s+outside)\s*[.!]*",
    re.IGNORECASE,
)


def _lighting_complaint(text: str):
    """Independently check location and polarity; reject ambiguous utterances."""
    text = text.lower()
    visibility = _NO_VISIBILITY.search(text)
    without_visibility = _NO_VISIBILITY.sub("", text)
    if _NEGATION.search(without_visibility):
        return None
    rhetorical = _RHETORICAL_BRIGHT.fullmatch(text.strip()) or _RHETORICAL_DARK.fullmatch(text.strip())
    if ("?" in text and not rhetorical) or re.search(
        r"\b(?:if|whether|when|was|were|would|yesterday|said)\b", text
    ):
        return None
    dark = bool(_DARK.search(text) or visibility)
    bright = bool(_BRIGHT.search(text))
    cabin, outside = bool(_CABIN.search(text)), bool(_OUTSIDE.search(text))
    if dark == bright or cabin and outside:
        return None
    # Do not reinterpret a specific switching or synchronization request as a complaint.
    if re.search(r"\b(?:turn|switch|toggle|reset|synchronize|sync|on|off|einschalten|ausschalten)\b", text):
        return None
    return ("interior_light" if cabin else "front_light", "brighter" if dark else "dimmer")


def is_cockpit_command(intent: str, parameters: dict) -> bool:
    return any(intent == expected_intent and parameters == expected_parameters
               for expected_intent, expected_parameters in _COMMANDS.values())


def _grounded(intent: str, parameters: dict, text: str) -> bool:
    """Require explicit evidence for a model-produced device and action.

    This is deliberately conservative; an LLM classification is not proof
    that an ambiguous or unrelated utterance was actually a command.
    """
    text = text.lower()
    if intent == "ADJUST_LIGHT":
        return _lighting_complaint(text) == (parameters.get("device"), parameters.get("direction"))
    if _NEGATION.search(text):
        return False
    if _UNSAFE_COMPOUND.search(text):
        return False
    if intent == "RESET":
        return bool(_GLOBAL_RESET_REQUEST.fullmatch(text.strip()) or
                    re.fullmatch(r"neustart\s*[.!]*", text.strip()))
    if intent == "STATUS_SYNC" and not parameters:
        return bool(_GLOBAL_STATUS_REQUEST.fullmatch(text.strip()) or
                    re.fullmatch(r"(?:status\s+synchronization|statusabgleich|synchronize|sync|status)\s*[.!?]*", text.strip()))
    device = parameters.get("device")
    if intent in {"HORN_ON", "HORN_STOP"}:
        device = "horn"
    terms = {
        "front_light": r"\b(?:front\s*lights?|frontlicht|headlights?|headlamps?|high beam|hi beam|hai beam|fernlicht)\b",
        "interior_light": r"\b(?:interior|cabin|cab|cockpit|overhead|innenlicht|innenbeleuchtung|innenraum|kabine)\b",
        "horn": r"\b(?:horn|honk|beep|hupe|hupen)\b",
    }
    if device and not re.search(terms.get(device, r"(?!)"), text):
        return False
    sync = bool(re.search(r"\b(?:sync|synchronize|synchronise|synchronization|synchronisieren|abgleichen|statusabgleich)\b", text))
    if (intent == "STATUS_SYNC") != sync:
        return False
    if device in {"front_light", "interior_light"} and intent in {"TURN_ON", "TURN_OFF"}:
        if not _LIGHT_WORDS.search(text):
            return False
        if bool(_FRONT_WORDS.search(text)) == bool(_INTERIOR_WORDS.search(text)):
            return False
        on, off = bool(_ON_WORDS.search(text)), bool(_OFF_WORDS.search(text))
        return on != off and (on if intent == "TURN_ON" else off)
    status = parameters.get("status") if intent == "STATUS_SYNC" else {
        "TURN_ON": "on", "TURN_OFF": "off", "HORN_ON": "on", "HORN_STOP": "off",
        "TOGGLE": "toggle", "SET_VALUE": "full",
    }.get(intent)
    evidence = {
        "on": r"\b(?:on|activate|honk|beep|sound|an|ein|einschalten|hupe|hupen)\b",
        "off": r"\b(?:off|stop|silence|mute|aus|ausschalten|stoppen)\b",
        "toggle": r"\b(?:toggle|change|wechseln|umschalten)\b",
        "full": r"\b(?:full|high beam|hi beam|hai beam|both|fernlicht|beide)\b",
    }
    if status is None:
        return not any(re.search(pattern, text) for pattern in evidence.values())
    # Conflicting explicit states must never be treated as an unambiguous command.
    if not re.search(evidence[status], text) and not (intent == "HORN_ON" and re.fullmatch(r"\s*horn\s*[.!?]*", text)):
        return False
    if status == "on" and re.search(evidence["off"], text):
        return False
    if status == "off" and re.search(r"\b(?:on|an|ein|einschalten)\b", text):
        return False
    return True


class CockpitRuleResolver:
    """Reject generic robot intents so they can be classified by the fallback."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver

    def resolve(self, command_text: str) -> IntentResult:
        if _NEGATION.search(command_text):
            return IntentResult(intent="UNKNOWN", confidence=0.0, source="rule",
                                raw_output='{"intent":"UNKNOWN","parameters":{}}')
        result = self._resolver.resolve(command_text)
        if is_cockpit_command(result.intent, result.parameters):
            return result
        return IntentResult(intent="UNKNOWN", confidence=0.0, source="rule",
                            raw_output='{"intent":"UNKNOWN","parameters":{}}')


class CockpitSLMResolver:
    def __init__(self, backend: SLMBackend, language: str = "en") -> None:
        if language not in {"en", "de"}:
            raise ValueError("cockpit SLM language must be en or de")
        self._backend = backend
        self._language = language

    def resolve(self, command_text: str) -> IntentResult:
        lighting = _lighting_complaint(command_text)
        light_action = (not lighting and _LIGHT_WORDS.search(command_text) is not None
                        and (_ON_WORDS.search(command_text) is not None or _OFF_WORDS.search(command_text) is not None))
        prompt = (f"{_LIGHTING_PROMPT} Command: {command_text}" if lighting else
                  f"{_LIGHT_ACTION_PROMPT}\nCommand: {command_text}" if light_action else
                  f"{_HORN_PROMPT} Command: {command_text}" if _HORN_WORDS.search(command_text) else
                  f"{_STATUS_RESET_PROMPT} Command: {command_text}" if _STATUS_RESET_WORDS.search(command_text) else
                  f"{_PROMPT}\nLanguage: {self._language}\nCommand: {command_text}")
        result = self._backend.generate(
            prompt=prompt,
            max_new_tokens=8,
        )
        label = result.strip().lower()
        if prompt.startswith(_STATUS_RESET_PROMPT):
            label = {"status": "sync_all", "reset": "reset"}.get(label, label)
        if lighting and label in {"too_dark", "too_bright"}:
            device, _ = lighting
            label = ("cabin" if device == "interior_light" else "front") + "_" + label.removeprefix("too_")
        entry = _COMMANDS.get(label)
        rejection_reason = "unknown_or_invalid_label" if entry is None else None
        if entry and not _grounded(entry[0], entry[1], command_text):
            entry = None
            rejection_reason = "ungrounded_or_ambiguous"
        if (entry == _COMMANDS["front_bright"]
                and _EXPLICIT_BRIGHT_OFF.fullmatch(command_text.strip())):
            entry = _COMMANDS["front_off"]
        intent, parameters = entry if entry else ("UNKNOWN", {})
        return IntentResult(
            intent=intent, parameters=dict(parameters), confidence=0.9 if entry else 0.0,
            source="slm", raw_output=json.dumps({"intent": intent, "parameters": parameters}),
            slm_output=result[:256], slm_rejection_reason=rejection_reason,
        )