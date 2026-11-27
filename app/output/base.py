"""``CommandSink``: what happens to an already-validated ``StructuredCommand``.

By the time a ``CommandSink`` sees a command, ``CommandExtractor`` has already
guaranteed ``valid``/``error`` are set correctly (docs/data_flow.md Section 8)
-- a sink's job is delivery, not validation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.types import StructuredCommand


class CommandSink(ABC):
    @abstractmethod
    def publish(self, command: StructuredCommand) -> None:
        ...
