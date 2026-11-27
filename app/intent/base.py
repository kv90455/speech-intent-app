"""``IntentResolver``: the best-effort "what does this command mean" step.

docs/data_flow.md Section 7: an ``IntentResolver`` is *not* a validation
boundary. It is allowed to be wrong -- that is exactly what
``IntentResult.confidence`` admits. ``app/command/extractor.py`` is the only
component that decides whether a result is safe to publish.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.types import IntentResult


class IntentResolver(ABC):
    @abstractmethod
    def resolve(self, command_text: str) -> IntentResult:
        ...
