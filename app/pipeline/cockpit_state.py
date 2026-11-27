"""Cockpit command state, optionally saved across application launches."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

from app.errors import CockpitStorageError
from app.types import StructuredCommand

_DEFAULTS = {"front_light": "off", "interior_light": "off", "horn": "off"}
_VALID_STATUSES = {
    "front_light": {"off", "on", "full"},
    "interior_light": {"off", "on"},
    "horn": {"off", "on"},
}


def default_state_path() -> Path:
    state_home = os.environ.get("XDG_STATE_HOME", "")
    base = Path(state_home) if state_home and Path(state_home).is_absolute() else Path.home() / ".local" / "state"
    return base / "speech-intent-app" / "cockpit-status.json"


class CockpitState:
    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = Path(path).expanduser() if path is not None else None
        self._statuses = dict(_DEFAULTS)
        self._persisted = False
        if self._path is not None:
            self._statuses = self._load()

    def _load(self) -> dict:
        try:
            with self._path.open(encoding="utf-8") as source:
                statuses = json.load(source)
        except FileNotFoundError:
            return dict(_DEFAULTS)
        except (OSError, ValueError, UnicodeError) as exc:
            raise CockpitStorageError(f"cannot read cockpit status from {self._path}: {exc}") from exc

        if not isinstance(statuses, dict) or set(statuses) != set(_DEFAULTS) or any(
            not isinstance(statuses[key], str) or statuses[key] not in allowed
            for key, allowed in _VALID_STATUSES.items()
        ):
            raise CockpitStorageError(f"invalid cockpit status in {self._path}; saved data was not modified")
        self._persisted = True
        return statuses

    def _save(self, statuses: dict) -> None:
        if self._path is None:
            return
        temporary = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._path.parent,
                                             prefix=".cockpit-status-", delete=False) as target:
                temporary = Path(target.name)
                json.dump(statuses, target, sort_keys=True)
                target.write("\n")
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self._path)
        except OSError as exc:
            raise CockpitStorageError(f"cannot save cockpit status to {self._path}: {exc}") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def snapshot(self) -> dict:
        return dict(self._statuses)

    def apply(self, command: StructuredCommand) -> StructuredCommand:
        if not command.valid:
            return command

        if command.intent == "ADJUST_LIGHT":
            device = command.parameters["device"]
            direction = command.parameters["direction"]
            current = self._statuses[device]
            if device == "front_light" and direction == "brighter" and current != "off":
                command = replace(command, intent="SET_VALUE", parameters={"device": device, "value": "full"})
            elif device == "front_light" and direction == "dimmer" and current == "full":
                command = replace(command, intent="TURN_ON", parameters={"device": device})
            else:
                command = replace(command, intent="TURN_ON" if direction == "brighter" else "TURN_OFF",
                                  parameters={"device": device})

        intent, params = command.intent, command.parameters
        statuses = self.snapshot()
        device = params.get("device")
        relevant = True
        update = True
        if intent == "RESET":
            statuses = dict(_DEFAULTS)
        elif intent == "STATUS_SYNC":
            if "status" in params:
                statuses[device] = params["status"]
            else:
                update = False
        elif intent in {"HORN_ON", "HORN_STOP"}:
            statuses["horn"] = "on" if intent == "HORN_ON" else "off"
        elif intent in {"TURN_ON", "TURN_OFF"} and device in {"front_light", "interior_light"} and "location" not in params:
            statuses[device] = "on" if intent == "TURN_ON" else "off"
        elif intent == "TOGGLE" and device in {"front_light", "interior_light"}:
            statuses[device] = "on" if statuses[device] == "off" else "off"
        elif intent == "SET_VALUE" and device == "front_light" and params.get("value") == "full" and "location" not in params:
            statuses[device] = "full"
        else:
            relevant = False

        if relevant and update:
            if not self._persisted or statuses != self._statuses:
                self._save(statuses)
                self._persisted = self._path is not None
            self._statuses = statuses
        return replace(command, statuses=self.snapshot()) if relevant else command