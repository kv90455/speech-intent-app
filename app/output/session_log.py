"""Per-launch JSON Lines audit of emitted commands and ignored SLM requests."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.errors import OutputError


def default_log_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "logs"


class SessionLog:
    def __init__(self, directory: Optional[Path] = None) -> None:
        directory = Path(directory).expanduser() if directory is not None else default_log_directory()
        try:
            directory.mkdir(parents=True, exist_ok=True)
            prefix = "speech-intent-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
            fd, name = tempfile.mkstemp(prefix=prefix, suffix=".jsonl", dir=directory)
            self.path = Path(name)
            self._file = os.fdopen(fd, "w", encoding="utf-8")
        except OSError as exc:
            raise OutputError(f"cannot create session log in {directory}: {exc}") from exc

    def record(self, event: str, data: dict) -> None:
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **data}
        try:
            self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._file.flush()
        except OSError as exc:
            raise OutputError(f"cannot write session log {self.path}: {exc}") from exc

    def close(self) -> None:
        self._file.close()