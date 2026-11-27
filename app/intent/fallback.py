"""``FallbackIntentResolver``: composes two resolvers behind one interface.

docs/component_map.md: implements the exact same ``IntentResolver`` interface
as its two children, so swapping a rule-only configuration for a
rule-then-SLM one is a one-line change in configuration, with no change to
anything downstream of ``IntentResolver``.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter_ns

from app.errors import SLMError
from app.intent.base import IntentResolver
from app.logging_setup import StageLogger
from app.types import IntentResult

_log = StageLogger("INTENT")


class FallbackIntentResolver(IntentResolver):
    def __init__(
        self,
        primary: IntentResolver,
        secondary: IntentResolver,
        min_confidence: float = 0.8,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._min_confidence = min_confidence

    def resolve(self, command_text: str) -> IntentResult:
        result = self._primary.resolve(command_text)
        if result.intent != "UNKNOWN" and result.confidence >= self._min_confidence:
            _log.info(f"resolved via {result.source} (confidence={result.confidence:.2f})")
            return result

        _log.info(
            f"low confidence ({result.confidence:.2f} < {self._min_confidence}) "
            "-- falling back to secondary resolver"
        )
        started = perf_counter_ns()
        try:
            secondary = self._secondary.resolve(command_text)
        except SLMError as exc:
            _log.error(f"secondary resolver failed: {exc}")
            secondary = IntentResult(
                intent="UNKNOWN",
                parameters={},
                confidence=0.0,
                source="slm_error",
                raw_output=None,
            )
        elapsed_ms = (perf_counter_ns() - started) / 1_000_000
        return replace(secondary, slm_time_ms=elapsed_ms)
