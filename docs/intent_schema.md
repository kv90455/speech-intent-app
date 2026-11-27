# Intent Schema — Structured Command Contract

This is the one contract every command must satisfy before it reaches a `CommandSink`
(`docs/data_flow.md` §8-9), regardless of whether it was produced by
`RuleBasedIntentResolver` or `SLMIntentResolver`. It is enforced entirely in
`app/command/extractor.py` and `app/command/schema.py`, with no `pyneat` dependency — this is
plain Python/JSON validation, off-board testable.

## 1. Top-level shape

```json
{
  "intent": "MOVE",
  "parameters": { "location": "kitchen" }
}
```

Exactly two top-level keys, always: `intent` (string, one of the values below) and
`parameters` (object, may be empty `{}`). Nothing else is accepted at the top level — an SLM
that adds e.g. `"confidence": 0.9` or `"explanation": "..."` at the top level fails validation
(`extra top-level key`) and the command becomes `UNKNOWN` (see §5); confidence is tracked
separately in `IntentResult.confidence`/`StructuredCommand.confidence`, which is a pipeline-level
field, not part of what the model is asked to emit.

## 2. Supported intents

| Intent | Meaning | Required parameters | Optional parameters |
|---|---|---|---|
| `MOVE` | Move to a location | `location: str` | — |
| `STOP` | Halt current action | — | `target: str` |
| `TURN_ON` | Activate a device | `device: str` | `location: str` |
| `TURN_OFF` | Deactivate a device | `device: str` | `location: str` |
| `SET_VALUE` | Set a device attribute to a value | `device: str`, `value: number \| str` | `location: str`, `unit: str` |
| `HORN_ON` | Sound the horn | `device: str` (always `"speaker"`) | — |
| `HORN_STOP` | Silence the horn | `device: str` (always `"speaker"`) | — |
| `STATUS_SYNC` | Record a reported status, or retrieve the current status | — | `device: str`, `status: str` |
| `TOGGLE` | Toggle a cockpit light | `device: str` | — |
| `ADJUST_LIGHT` | Internal semantic request to make a light brighter or dimmer | `device: str`, `direction: str` | — |
| `RESET` | Reset all cockpit statuses to off | — | — |
| `UNKNOWN` | Command could not be resolved | — | `reason: str` |

For `STATUS_SYNC`, `device` is `front_light`, `interior_light`, or `horn`. An optional
`status` requires a device and is `on`, `off`, or `full`; `full` is valid only for the
front light. With no status, synchronization retrieves the record without changing it.
`TOGGLE` accepts only `front_light` or `interior_light`.
`ADJUST_LIGHT` accepts those same devices and `direction` of `brighter` or `dimmer`.
After validation the pipeline resolves it against the recorded state and publishes a concrete
`TURN_ON`, `TURN_OFF`, or front-light `SET_VALUE` command; it does not publish the internal
adjustment intent. Front light levels are stepped `off` ↔ `on` ↔ `full` and clamped at the
ends; interior-light adjustments turn it on or off.

After validation the pipeline includes a `statuses` snapshot in the published command for
cockpit commands, synchronization, and reset. This snapshot is pipeline output metadata, not
part of the model's JSON contract above. The app saves the record locally after each change
and restores it on startup. It is not a hardware readback or proof of actuation and can be
stale. With no saved record all three devices initially start `off`. A toggle changes `off` to `on`, and `on` or `full`
to `off`. A front light `high beam` or `both` command sets its status to `full`.

`UNKNOWN` is not a fallback bucket the model is asked to avoid — it is a first-class, always-
valid intent. The system prompt (§4) explicitly tells the model to emit it rather than guess.

### 2.0 `UNKNOWN`'s parameters, made explicit

`UNKNOWN` has exactly one allowed parameter, and it is always optional:

- `reason: str` — free text, informational only, never validated against an enum or fixed set of
  values. Any string is accepted, including an empty string. It is never required — `{}` and
  `{"reason": "..."}` are both valid `parameters` for `UNKNOWN`.

No other parameter key is defined for `UNKNOWN`. If the model (or, hypothetically, a future rule
pattern) attaches any other key under `UNKNOWN`'s `parameters` — e.g. a hallucinated `location`
carried over from a partially-matched phrase — rule 11 in §5 strips it and logs a warning; it
does not fail validation on its own, because `reason` is the only *required-shape* concern for
`UNKNOWN` and there is none.

### 2.0.1 Two distinct origins of `UNKNOWN` — do not conflate them

`UNKNOWN` reaches a `StructuredCommand` through exactly two different paths, and they populate
different fields:

- **Semantic `UNKNOWN`** — an `IntentResolver` (rule-based or SLM) examined the command in good
  faith and concluded it does not match `MOVE`/`STOP`/`TURN_ON`/`TURN_OFF`/`SET_VALUE`. This is a
  normal, expected outcome, not a failure. Its `raw_output` (e.g.
  `{"intent": "UNKNOWN", "parameters": {"reason": "not a supported command"}}`) passes every rule
  in §5 cleanly, so `CommandExtractor` produces `StructuredCommand(intent="UNKNOWN", valid=True,
  error=None, parameters={"reason": "..."}, ...)`. The `reason` text, if present, is the
  resolver's/model's own explanation and is preserved.
- **Validation-failure `UNKNOWN`** — `CommandExtractor` itself rejected `raw_output` outright
  under one of the rules in §5 (bad JSON, wrong types, missing required parameter for a
  *non*-`UNKNOWN` intent, etc.), regardless of what the resolver originally claimed. This is
  `StructuredCommand(intent="UNKNOWN", valid=False, error="<rule_name>: <detail>",
  parameters={}, ...)` — `parameters` is always reset to `{}` here (any partially-parsed
  fragments are discarded, not surfaced, since the object as a whole failed shape validation, not
  just one field), and the human-readable diagnostic lives in `error`, not in a `reason`
  parameter.

The two cases are told apart by `valid`, not by `intent` alone (`intent` is `"UNKNOWN"` in both).
A `CommandSink` or log consumer that wants to distinguish "the model correctly said it didn't
know" from "the pipeline itself couldn't parse the model's answer" reads `valid`/`error`, not
`parameters.get("reason")`.

### 2.1 Parameter types and normalization

- **`location`**: string, normalized to `lower_snake_case` (lowercased, spaces -> `_`,
  non-alphanumeric characters other than `_` stripped) — `"the Kitchen"` -> `"kitchen"`,
  `"living room"` -> `"living_room"`. Free text, not restricted to an enum in the initial
  implementation (a configurable location vocabulary is a natural later extension, not required
  for Phase 1's documents-only scope, and not required for the pipeline to function).
- **`device`**: string, same `lower_snake_case` normalization — `"the lights"` -> `"lights"`.
  Same rationale as `location`: free text now, an enum is a config-driven extension later.
- **`value`**: `number` if the text contains a parseable number (int or float), else the
  normalized string — `"50%"` -> `50` with `unit="percent"`; `"on"`/`"off"` used as a bare value
  for `SET_VALUE` (rather than `TURN_ON`/`TURN_OFF`) is not expected but is not rejected either;
  it is passed through as the string `"on"`/`"off"`.
- **`unit`**: free string when present (`"percent"`, `"celsius"`, ...); omitted entirely rather
  than set to `null` when there is no unit.
- **`target`** (for `STOP`): free string naming what to stop, when the utterance specifies one
  ("stop moving" -> `{"intent": "STOP", "parameters": {"target": "moving"}}`); omitted for a bare
  "stop".
- **`reason`** (for `UNKNOWN`): see §2.0 — free string, informational only, never validated
  against an enum, always optional.

`HORN_ON`/`HORN_STOP` always carry `{"device": "speaker"}` — fixed, not free text (there is no
other device to disambiguate), but present for symmetry with `TURN_ON`/`TURN_OFF`'s `device`.

## 3. Examples

```json
"move to the kitchen"
  -> {"intent": "MOVE", "parameters": {"location": "kitchen"}}

"stop"
  -> {"intent": "STOP", "parameters": {}}

"turn on the living room light"
  -> {"intent": "TURN_ON", "parameters": {"device": "light", "location": "living_room"}}

"turn off the fan"
  -> {"intent": "TURN_OFF", "parameters": {"device": "fan"}}

"set the living room light to 50 percent"
  -> {"intent": "SET_VALUE", "parameters": {"device": "light", "location": "living_room", "value": 50, "unit": "percent"}}

"horn on" / "make some noise"
  -> {"intent": "HORN_ON", "parameters": {"device": "speaker"}}

"mute" / "horn off"
  -> {"intent": "HORN_STOP", "parameters": {"device": "speaker"}}

"what's the weather like"
  -> {"intent": "UNKNOWN", "parameters": {"reason": "not a supported command"}}
```

The last example demonstrates `IntentResolver`'s own contract in isolation: called directly with
that text, it correctly reports `UNKNOWN`. In the assembled pipeline, `CommandRecognizer`
(`docs/data_flow.md` §6) filters exactly this kind of text out *before* `IntentResolver` is ever
invoked — a phrase with no recognized command verb never reaches an `IntentResolver`, real or
mocked, so no SLM inference is spent on it. A phrase that *does* contain a command verb but still
cannot be fully resolved (e.g. `"turn on"` with no device named) passes `CommandRecognizer` and
reaches `IntentResolver`, which is the more common way `UNKNOWN` is actually reached end to end.

## 4. SLM prompt contract

`SLMIntentResolver` sends a fixed system prompt (below) plus the command text as the user turn.
The model is never asked to explain itself, only to emit one JSON object; `enable_thinking=False`
is set on the `GenerationRequest` (`docs/design.md` §3.1) so `.reasoning` is not populated and
`.text` should already be exactly one JSON object.

```text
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
```

This lives as a constant, `INTENT_SYSTEM_PROMPT`, in `app/intent/slm.py` — one place, referenced
by both the resolver and (in Phase 8/9) any evaluation harness, so the prompt used in production
and the prompt used to score accuracy can never silently drift apart.

## 5. Validation rules (`CommandExtractor` / `app/command/schema.py`)

Applied in order; the first failing rule determines the outcome. Every failure produces
`StructuredCommand(intent="UNKNOWN", valid=False, error="<rule name>: <detail>", ...)` — never an
exception (`docs/data_flow.md` §8).

1. **`empty_output`** — raw string is empty or whitespace-only.
2. **`not_json`** — raw string does not parse as JSON. A best-effort recovery strips a leading
   ```` ```json ```` / trailing ```` ``` ```` code fence (models do this despite instructions not
   to) before giving up.
3. **`not_object`** — parsed JSON is not a JSON object (e.g. a bare string or array).
4. **`missing_intent`** — no `"intent"` key.
5. **`unknown_intent`** — `"intent"` value is not one of the schema values (case-sensitive;
   `"move"` is rejected, not silently uppercased — the model was told the exact casing).
6. **`missing_parameters_key`** — no `"parameters"` key (an empty `{}` is fine; a missing key is
   not, since it may indicate a malformed object rather than an intentionally empty one).
7. **`parameters_not_object`** — `"parameters"` is not a JSON object.
8. **`extra_top_level_key`** — any key besides `intent`/`parameters` is present.
9. **`missing_required_parameter`** — a required parameter for the given intent (§2) is absent.
10. **`wrong_parameter_type`** — a present parameter does not match its expected type after the
    normalization in §2.1 is applied (e.g. `value` for `SET_VALUE` that is neither numeric nor a
    plain string, such as a nested object).
11. **`extra_parameter_key`** — a parameter not listed for that intent in §2 is present. This is
    logged as a warning and the extra key is **stripped**, not treated as a hard failure — the
    intent and its required parameters are still usable, so discarding noise is more useful than
    discarding a correct answer over one hallucinated extra field. This is the one rule that
    downgrades rather than rejects; it is called out explicitly here so it is not mistaken for an
    oversight.
  12. **`invalid_parameter`** — a synchronization or toggle device/status is not an allowed
    combination as specified in §2.

Rule 11 is the only "coerce and continue" rule; all others are hard failures. This asymmetry is
intentional: silently keeping a plausible answer that has one harmless extra field is
useful, while silently keeping an answer with a hallucinated *required* field (e.g. inventing a
location the user never said) is exactly the failure mode this schema exists to prevent — Section
26 of the original request required strict JSON validation with no silent coercion of meaning.

## 6. `RuleBasedIntentResolver` and this schema

The rule-based resolver produces `IntentResult`s that already satisfy this schema by
construction (it only ever emits the fixed intent names and expected parameter keys). It is not
exempted from `CommandExtractor` (`docs/data_flow.md` §8) — the same validation function runs
regardless of `source`, so there is exactly one place that guarantees schema conformance, and a
future change to the rule-based resolver that accidentally produced a malformed result would be
caught by the same code path as a malformed SLM response, not silently passed through.

## 7. Extending the schema

Adding a sixth intent (say, `SET_MODE`) is a three-place, additive change:

1. Add the entry to the table in §2 and its parameter rules to `app/command/schema.py`.
2. Add its example to the system prompt in §4 (`app/intent/slm.py`).
3. Optionally add a pattern to `RuleBasedIntentResolver` if it should be resolvable without the
   SLM.

No existing intent's validation changes, and `CommandExtractor`'s rule list (§5) is intent-count
agnostic — rules 1-8 apply uniformly; only the required/optional parameter lookup in rules 9-11
is keyed by intent name.
