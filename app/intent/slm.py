"""``SLMIntentResolver``: the SLM-backed resolver, against any ``SLMBackend``.

Phase 2 only ever constructs this with :class:`app.slm.mock.MockSLMBackend`
(docs/design.md Section 6.6, docs/component_map.md). The real backend
(``platforms/sima/slm_backend.py``, calling ``pyneat.GenAIModel``) is Phase 8
scope and is not implemented here.

Per docs/data_flow.md Section 7 and docs/component_map.md's note on
``IntentResolver``/``CommandExtractor``: this class deliberately does
**not** run full schema validation. It does a cheap, best-effort parse only
(valid JSON? recognized ``intent`` value?) to produce a rough ``confidence``
for ``FallbackIntentResolver``'s threshold check. The full, authoritative
validation of ``raw_output`` happens exactly once, downstream, in
``app/command/extractor.py`` -- never here, so there is never a second,
possibly-drifted copy of that logic.
"""

from __future__ import annotations

import json

from app.command.schema import INTENTS
from app.intent.base import IntentResolver
from app.logging_setup import StageLogger
from app.slm.base import SLMBackend
from app.types import IntentResult

_log = StageLogger("SLM")

#: docs/intent_schema.md Section 4. Kept as one constant referenced by both
#: the resolver and (in a later phase) any evaluation harness, so the prompt
#: used in production and the prompt used to score accuracy cannot drift.
INTENT_SYSTEM_PROMPT = """\
You are a command interpreter for a robot. Read the user's command and respond with exactly
one JSON object and nothing else — no explanation, no markdown, no code fences.

The JSON object must have exactly two keys: "intent" and "parameters".

"intent" must be exactly one of: MOVE, STOP, TURN_ON, TURN_OFF, SET_VALUE, HORN_ON, HORN_STOP, STATUS_SYNC, TOGGLE, RESET, UNKNOWN.

Parameters by intent:
- MOVE: {"location": <string>}
- STOP: {} or {"target": <string>}
- TURN_ON: {"device": <string>} optionally with "location"
- TURN_OFF: {"device": <string>} optionally with "location"
- SET_VALUE: {"device": <string>, "value": <number or string>} optionally with "location", "unit"
- HORN_ON: {"device": "speaker"} -- use this for "horn on" or "make some noise"
- HORN_STOP: {"device": "speaker"} -- use this for "mute" or "horn off"
- STATUS_SYNC: {} or {"device": "front_light" | "interior_light" | "horn"}, optionally with
    "status": "on" | "off" | "full". Use only a stated status; "full" is only for front_light.
    Synchronization records/retrieves status; it is not a switching command.
- TOGGLE: {"device": "front_light" | "interior_light"}
- RESET: {} -- use for reset, restart, or reboot
- UNKNOWN: {} or {"reason": <string>} — "reason" is the ONLY parameter UNKNOWN may have; do not
  add any other key under "parameters" when you use UNKNOWN.

If the command does not clearly match a supported intent, respond with UNKNOWN. Do not guess a
location, device, or status that was not mentioned.

Respond with the JSON object only.
"""

#: Rough confidence assigned when the lightweight sanity check passes. Not a
#: measured/calibrated value -- see docs/design.md Section 12 ("to be
#: measured" items) for what remains open once a real SLM is wired in.
_LIGHTWEIGHT_MATCH_CONFIDENCE = 0.9


class SLMIntentResolver(IntentResolver):
    def __init__(self, backend: SLMBackend, max_new_tokens: int = 96) -> None:
        self._backend = backend
        self._max_new_tokens = max_new_tokens

    def resolve(self, command_text: str) -> IntentResult:
        raw_output = self._backend.generate(
            prompt=f"Command: {command_text}",
            system_prompt=INTENT_SYSTEM_PROMPT,
            max_new_tokens=self._max_new_tokens,
        )
        intent, parameters, confidence = self._lightweight_parse(raw_output)
        _log.info(f"lightweight parse -> intent={intent} confidence={confidence:.2f}")
        return IntentResult(
            intent=intent,
            parameters=parameters,
            confidence=confidence,
            source="slm",
            raw_output=raw_output,
        )

    @staticmethod
    def _lightweight_parse(raw_output: str):
        """Best-effort only. Not schema validation -- see module docstring."""

        try:
            parsed = json.loads((raw_output or "").strip())
        except (json.JSONDecodeError, AttributeError):
            return "UNKNOWN", {}, 0.0

        if not isinstance(parsed, dict):
            return "UNKNOWN", {}, 0.0

        intent = parsed.get("intent")
        if intent not in INTENTS:
            return "UNKNOWN", {}, 0.0

        parameters = parsed.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {}

        return intent, parameters, _LIGHTWEIGHT_MATCH_CONFIDENCE
