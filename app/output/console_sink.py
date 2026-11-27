"""``ConsoleCommandSink``: the Phase 2 output -- pretty-printed JSON to stdout.

``JsonlCommandSink`` (appending a run log for later evaluation, docs/data_flow.md
Section 9) is deferred to a later phase; not needed to demonstrate the
pipeline end to end.
"""

from __future__ import annotations

import json
from typing import IO, Optional

from app.logging_setup import StageLogger, get_debug_level
from app.output.base import CommandSink
from app.types import StructuredCommand

_log = StageLogger("OUTPUT")


def command_payload(command: StructuredCommand) -> dict:
    """Build the ordered display/log payload without changing the command contract."""
    actions = {
        "TURN_ON": "on", "TURN_OFF": "off", "HORN_ON": "on", "HORN_STOP": "off",
        "TOGGLE": "toggle", "RESET": "reset", "STATUS_SYNC": "synchronize",
        "SET_VALUE": "set_value", "MOVE": "move", "STOP": "stop",
    }
    payload = {
        "intent": command.intent,
        "parameters": command.parameters,
        "action": actions.get(command.intent),
    }
    if command.statuses is not None:
        payload["statuses"] = command.statuses
    if command.transcription is not None:
        payload["transcription"] = command.transcription
    payload["valid"] = command.valid
    payload["source"] = command.source
    for key in ("vad_processing_ms", "transcription_time_ms", "parsing_time_ms"):
        value = getattr(command, key)
        if value is not None:
            payload[key] = round(value, 3)
    payload["slm_time_ms"] = round(command.slm_time_ms, 3) if command.slm_time_ms is not None else "NA"
    components = (command.vad_processing_ms, command.transcription_time_ms, command.parsing_time_ms)
    payload["total_time_ms"] = round(sum(components), 3) if all(value is not None for value in components) else "NA"
    return payload


class ConsoleCommandSink(CommandSink):
    def __init__(self, stream: Optional[IO[str]] = None, session_log=None) -> None:
        import sys

        self._stream = stream if stream is not None else sys.stdout
        self._session_log = session_log

    def publish(self, command: StructuredCommand) -> None:
        payload = command_payload(command)
        if self._session_log is not None:
            self._session_log.record("command", payload)
        debug_level = get_debug_level()
        should_print = True
        if debug_level == 1:
            should_print = command.valid and command.confidence >= 0.8
        elif debug_level == 2:
            should_print = command.valid and command.confidence >= 0.8 or command.intent == "UNKNOWN"

        if should_print:
            if command.valid:
                print("\033[2J\033[H", end="", file=self._stream)
            print(json.dumps(payload, indent=2, ensure_ascii=False), file=self._stream)
        _log.info("command emitted" if command.valid else "command emitted (invalid)", level=3)
