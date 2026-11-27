"""Conservative English and German forklift command matching shared by pipeline stages."""

from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple

_DEVICE = r"(?:front lights?|interior (?:lights?|lighting)|cabin (?:lights?|lighting)|horn)"
_LIGHT = r"(?:front light|interior light(?:ing)?)"
# Common ASR spellings for the spoken phrase "high beam". Keep these exact
# to avoid interpreting unrelated similar phrases as a light command.
_HIGH_BEAM = r"(?:high|hi|hai|full) beam"
_STATE = rf"(?:on|off|full(?: level)?|{_HIGH_BEAM}|both)"
_STATUS_QUERY = re.compile(
    r"(?:what(?:\s+is|['’]s)\s+the\s+status|report\s+(?:me\s+)?the\s+status|"
    r"wie\s+ist\s+der\s+status|wie\s+sieht(?:['’]s|s|\s+es)\s+aus)",
    re.IGNORECASE,
)


def _device(text: str) -> str:
    return {"front light": "front_light", "front lights": "front_light",
            "interior light": "interior_light", "interior lights": "interior_light",
            "interior lighting": "interior_light", "cabin light": "interior_light",
            "cabin lights": "interior_light", "cabin lighting": "interior_light", "horn": "horn"}[text]


def _state(text: str) -> str:
    return text if text in {"on", "off"} else "full"


def match_reset_alias(text: str, aliases: Iterable[str]) -> bool:
    """Match an entire configured alias, not a question or a longer phrase."""
    candidate = re.sub(r"\s+", " ", text.strip().lower()).strip(" .!")
    return bool(candidate) and any(
        candidate == re.sub(r"\s+", " ", alias.strip().lower()).strip(" .!")
        for alias in aliases
    )


def match_forklift_command(text: str) -> Optional[Tuple[str, dict]]:
    """Return a structured intent only for an unambiguous supported phrase."""
    text = re.sub(r"\s+", " ", text.strip().lower()).strip(" .!?")
    text = re.sub(r"\bfrontlight\b", "front light", text)
    text = re.sub(r"\binteriorlight(?:ing)?\b", "interior light", text)
    # Whisper can split German compounds into separate words ("innen Licht").
    text = re.sub(r"\binnen\s+(licht|beleuchtung)\b", r"innen\1", text)
    if _STATUS_QUERY.fullmatch(text):
        return "STATUS_SYNC", {}
    if re.fullmatch(r"turn on (?:the )?head\s*light", text):
        return "TURN_ON", {"device": "front_light"}
    german = {
        "frontlicht an": ("TURN_ON", {"device": "front_light"}),
        "frontlicht aus": ("TURN_OFF", {"device": "front_light"}),
        "frontlicht wechseln": ("TOGGLE", {"device": "front_light"}),
        "innenbeleuchtung an": ("TURN_ON", {"device": "interior_light"}),
        "innenlicht an": ("TURN_ON", {"device": "interior_light"}),
        "innenbeleuchtung aus": ("TURN_OFF", {"device": "interior_light"}),
        "innenlicht aus": ("TURN_OFF", {"device": "interior_light"}),
        "innenlicht wechseln": ("TOGGLE", {"device": "interior_light"}),
        "innenbeleuchtung wechseln": ("TOGGLE", {"device": "interior_light"}),
        "fernlicht": ("SET_VALUE", {"device": "front_light", "value": "full"}),
        "beide": ("SET_VALUE", {"device": "front_light", "value": "full"}),
        "hupe": ("HORN_ON", {"device": "speaker"}),
        "hupen": ("HORN_ON", {"device": "speaker"}),
        "hupe aus": ("HORN_STOP", {"device": "speaker"}),
        "hupen aus": ("HORN_STOP", {"device": "speaker"}),
        "neustart": ("RESET", {}),
    }
    if text in german:
        return german[text]
    german_light = re.fullmatch(
        r"(?:(?:das|die) )?(?P<device>frontlicht|innenlicht|innenbeleuchtung) "
        r"(?P<action>einschalten|ausschalten|umschalten)", text,
    )
    if german_light:
        device = "front_light" if german_light.group("device") == "frontlicht" else "interior_light"
        intent = {"einschalten": "TURN_ON", "ausschalten": "TURN_OFF", "umschalten": "TOGGLE"}[
            german_light.group("action")
        ]
        return intent, {"device": device}
    german_sync = re.fullmatch(
        r"(?P<device>frontlicht|innenlicht|innenbeleuchtung) (?:abgleichen|synchronisieren)"
        r"(?:\s*[, :]\s*(?P<status>an|aus|fernlicht|beide))?", text,
    )
    if german_sync:
        device = "front_light" if german_sync.group("device") == "frontlicht" else "interior_light"
        status = german_sync.group("status")
        params = {"device": device}
        if status:
            value = {"an": "on", "aus": "off", "fernlicht": "full", "beide": "full"}[status]
            if value == "full" and device != "front_light":
                return None
            params["status"] = value
        return "STATUS_SYNC", params
    if re.fullmatch(r"(?:reset|restart|reboot)", text):
        return "RESET", {}

    if re.fullmatch(r"(?:status synchronization|statusabgleich|synchronize|sync|status)", text):
        return "STATUS_SYNC", {}

    sync = re.fullmatch(
        rf"(?:synchronize|synchronise|sync|status(?: synchronization)?(?: of)?)\s+"
        rf"(?:the )?(?P<device>{_DEVICE})(?:\s*[, :]\s*(?P<status>{_STATE}))?",
        text,
    )
    if sync:
        device = _device(sync.group("device"))
        params = {"device": device}
        if sync.group("status"):
            status = _state(sync.group("status"))
            if status == "full" and device != "front_light":
                return None
            params["status"] = status
        return "STATUS_SYNC", params

    if text == "both" or re.fullmatch(_HIGH_BEAM, text):
        return "SET_VALUE", {"device": "front_light", "value": "full"}
    if re.fullmatch(rf"(?:the )?front light (?:full(?: level)?|{_HIGH_BEAM}|both)", text):
        return "SET_VALUE", {"device": "front_light", "value": "full"}

    toggle = re.fullmatch(rf"(?:change|toggle|switch) (?:the )?(?P<device>{_LIGHT})", text)
    if toggle:
        return "TOGGLE", {"device": _device(toggle.group("device"))}

    light = re.fullmatch(
        rf"(?:(?:turn|switch) (?P<before>on|off) (?:the )?(?P<device1>{_LIGHT})|"
        rf"(?:turn |switch )?(?:the )?(?P<device2>{_LIGHT}) (?P<after>on|off))",
        text,
    )
    if light:
        status = light.group("before") or light.group("after")
        device = _device(light.group("device1") or light.group("device2"))
        return ("TURN_ON" if status == "on" else "TURN_OFF"), {"device": device}

    return None