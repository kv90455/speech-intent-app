"""``CommandExtractor``: the pipeline's one schema-validation boundary.

docs/data_flow.md Section 8: "no raw SLM output ever reaches a
``CommandSink``." This module is where that rule is enforced -- for *every*
``IntentResult``, regardless of ``source`` ("rule" or "slm"), never raising.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.command.schema import SchemaValidationError, parse_and_validate
from app.logging_setup import StageLogger
from app.types import IntentResult, StructuredCommand

_log = StageLogger("EXTRACT")


class CommandExtractor(ABC):
    """Turns a best-effort ``IntentResult`` into a schema-valid ``StructuredCommand``."""

    @abstractmethod
    def extract(self, intent_result: IntentResult) -> StructuredCommand:
        ...


class JsonCommandExtractor(CommandExtractor):
    """Validates ``IntentResult.raw_output`` against docs/intent_schema.md.

    ``source``/``confidence`` are copied from the input ``IntentResult`` onto
    the resulting ``StructuredCommand`` unchanged -- this class validates
    shape, it does not re-derive or second-guess them
    (docs/data_flow.md Section 8).
    """

    def extract(self, intent_result: IntentResult) -> StructuredCommand:
        try:
            intent, parameters = parse_and_validate(intent_result.raw_output)
        except SchemaValidationError as exc:
            _log.warning(f"rejected ({exc.rule}): {exc.detail}")
            return StructuredCommand(
                intent="UNKNOWN",
                parameters={},
                valid=False,
                error=str(exc),
                source=intent_result.source,
                confidence=intent_result.confidence,
                slm_time_ms=intent_result.slm_time_ms,
            )

        _log.info(f"intent={intent} parameters={parameters}")
        return StructuredCommand(
            intent=intent,
            parameters=parameters,
            valid=True,
            error=None,
            source=intent_result.source,
            confidence=intent_result.confidence,
            slm_time_ms=intent_result.slm_time_ms,
        )
