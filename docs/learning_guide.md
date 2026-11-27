# Learning Guide

Suggested reading order through this codebase, for someone who wants to understand the whole
pipeline rather than just run it. Each stop names what to read, what it does, why it exists as
its own piece, and something small to try. This order deliberately gets a full, working (if
trivial) pipeline running in your hands before touching any hardware-dependent code, so every
later stop can be explored by running the app rather than only reading it.

The order below reflects `app/`'s actual dependency direction: types before logic, pure logic
before hardware adapters, and the text input path before the audio path — because text input has
no VAD/ASR/microphone in the way, it is the fastest path to seeing the whole pipeline move.

## 1. `app/types.py` — the data structures

Start here. Every stage of the pipeline is a function/class that turns one of these dataclasses
into another: `AudioChunk`, `SpeechSegment`, `Transcript`, `WakeResult`, `IntentResult`,
`StructuredCommand`. Read their field lists before reading any component — the fields *are* the
contract each component honors (`docs/data_flow.md` walks every transition between them field by
field).

**Try**: construct a `Transcript` by hand in a REPL and pass it through nothing yet — just get
comfortable with the shape before any logic touches it.

## 2. `docs/intent_schema.md` and `app/command/schema.py` — what a valid answer looks like

Read the schema doc in full, then the schema module that enforces it. Knowing the destination
(`StructuredCommand`, always one of eight intents, always schema-valid) before reading anything
about how transcripts get there makes every later stage's purpose obvious: each one exists only
to get a piece of text closer to this shape.

**Try**: hand-write a few JSON strings (a valid `MOVE`, a `TURN_ON` missing its required
`device`, one with an extra top-level key) and run them through `CommandExtractor` directly to
see which validation rule (`docs/intent_schema.md` §5) catches each one.

## 3. `app/input/base.py`, `app/input/text_source.py` — the `TranscriptSource` seam

This is the abstraction that lets you exercise everything below it without a microphone or the
MLA. Read `TranscriptSource.read() -> Optional[Transcript]`, then `TextTranscriptSource`, which
wraps a stdin line as a `Transcript` with no VAD, no ASR, and `source="text"`. This is the seam
referenced throughout `docs/design.md` §5 — understanding it now means every stop after this one
can be tried with `--input text` and a keyboard, no hardware required.

**Try**: run `python -m app --input text` (once Phase 2 exists) and type a phrase; watch which
log tags fire and which don't, compared to the full log example in `docs/data_flow.md`
("Logging at every transition").

## 4. `app/wakeword/detector.py` — wake word matching on text

Small and self-contained: prefix-matches the configured wake phrase against `Transcript.text`
and splits off the command text. Notice it takes a `Transcript`, not audio — this is *why*
`TextTranscriptSource` can drive it directly (`docs/component_map.md`, "WakeWordDetector operates
on text, not audio").

**Try**: type `"James move to the kitchen"` vs. two separate lines, `"James"` then
`"move to the kitchen"`, once the `wake_active_until` window (`docs/design.md` §8) exists, and
compare behavior.

## 5. `app/command/recognizer.py` and `app/keywords/detector.py` — is this a command, and which words matter

Two small, separate concerns worth reading side by side precisely because they're separate:
`CommandRecognizer` answers "is this even a supported shape of command" (a bool gate);
`KeywordDetector` answers "which configured keywords appear here" (informational, logged, not
gating — `docs/component_map.md`, "KeywordDetector is observational, not gating"). Neither
decides *what the command means* — that's intent resolution, next.

## 6. `app/intent/rule_based.py` — the deterministic resolver

Read this before the SLM resolver. It is the primary path (`docs/data_flow.md` §7) and it is
plain pattern matching against the schema from stop 2 — no model, no confidence ambiguity, just
"does this text clearly say MOVE/STOP/TURN_ON/TURN_OFF/SET_VALUE." Its `IntentResult.confidence`
being either a fixed high value or exactly `0.0` is what makes the fallback threshold in the next
stop simple to reason about.

**Try**: find a phrasing that the rule-based resolver gets wrong or misses, and think about
whether it belongs as a new rule-based pattern or should fall through to the SLM.

## 7. `app/intent/fallback.py` — composing two resolvers as one

`FallbackIntentResolver` is short (`docs/component_map.md` shows the whole method body) but is
the key composability example in this codebase: it implements the exact same `IntentResolver`
interface as its two children, so `main.py` can swap `RuleBasedIntentResolver` alone for
`FallbackIntentResolver(primary=..., secondary=..., min_confidence=...)` without changing
anything else. This is the pattern to imitate if you add a third resolution strategy later.

## 8. `app/slm/base.py`, `app/slm/mock.py`, `app/intent/slm.py` — the SLM path, off-board first

Read the `SLMBackend` interface and `MockSLMBackend` before the real one. `MockSLMBackend` can
return canned JSON or apply the same rule-based logic as stop 6 — either way, it lets you read
and test `SLMIntentResolver`'s prompt-building and response-parsing logic (which calls back into
`CommandExtractor` from stop 2) without touching the board at all.

**Try**: point `SLMIntentResolver` at `MockSLMBackend` configured to return a deliberately broken
JSON string, and confirm it degrades to `UNKNOWN` per the validation rules, not an exception.

## 9. `platforms/sima/slm_backend.py` — where this actually touches the MLA

Now the hardware adapter. This file is short by design: build a `pyneat.GenerationRequest`, set
`system_prompt`/`prompt`/`max_new_tokens`/`enable_thinking=False`, call `.run()`, return
`.text`. Compare it line-for-line against `docs/design.md` §3.1 — there is nothing in this file
that isn't in that snippet, which is the point: the interface (stop 8) is the important design
work, and the adapter is almost entirely typing.

## 10. `app/audio/base.py`, `app/audio/mock.py`, `app/audio/file_source.py` — audio, off-board first

Same pattern as stops 8-9: read the `AudioSource` interface and a mock/file implementation
before the microphone one. `FileAudioSource` reads a WAV via stdlib `wave` — no hardware, no
`pyneat` — and is genuinely useful on its own for regression-testing a fixed set of sample
utterances (`docs/deployment.md` §8's model-comparison workflow uses exactly this).

## 11. `app/vad/energy_vad.py` — deciding where an utterance starts and ends

The one component in this pipeline with meaningful internal state (`docs/design.md` §8 explains
why: closing an utterance is inherently a function of recent history). Read `process()` and
trace through what happens on a sequence of chunks: silence, speech, silence again. This is also
where the `max_segment_ms` safety cap lives (`docs/data_flow.md` §2) — worth tracing what happens
if speech never stops for that long.

## 12. `app/asr/base.py`, `app/asr/mock.py`, `app/asr/confidence.py` — ASR, off-board first, then confidence gating

Read the `ASR` interface and mock first, then `confidence.py`, which is the ~15-line adaptation
of the Studio's `asr_metadata.analyze_transcription` thresholds (`docs/design.md` §11) that
decides whether a `Transcript` gets tagged `ignored`/`ignored_reason` before ever reaching the
wake-word detector.

## 13. `platforms/sima/asr_backend.py` — where this touches the MLA for speech

Mirrors stop 9's shape: build a `GenerationRequest` with an audio tensor/`language`/`asr_task`, call
`.run()`, read back `.text`/`.language`/`.no_speech_prob`/`.avg_logprob`. Read
`platforms/sima/validate.py` alongside it to see the pre-flight directory check
(`docs/design.md` §6.3) that runs before this class is ever constructed.

## 14. `app/input/audio_source.py` — `AudioTranscriptSource`, tying VAD+ASR together

Now that VAD (stop 11) and ASR (stops 12-13) both exist, read the class that composes them
behind the same `TranscriptSource` interface from stop 3. Confirm for yourself that this class is
the *only* place `VoiceActivityDetector.process()` and `ASR.transcribe()` are called from
(`docs/component_map.md`, "AudioTranscriptSource is the only consumer of...").

## 15. `app/pipeline/pipeline.py` and `main.py` — the whole thing, assembled

Everything above is a small class; this is the ~30-40 line function that wires them into the
`handle(transcript)` loop shown in `docs/design.md` §5, plus `main.py`'s argument parsing, config
loading, model validation, and warm-up sequence (`docs/design.md` §6.2,
`docs/deployment.md` §5). By this point every line here should be recognizable as "stop N,
called."

## 16. `app/output/console_sink.py`, `app/output/jsonl_sink.py` — what happens to a validated command

The simplest stop, saved for last on purpose: by now it should be obvious why `CommandSink` only
ever receives an already-`valid=True`-checked `StructuredCommand` (stop 2's rule: "no raw SLM
output ever reaches a `CommandSink`," `docs/data_flow.md` §8).

## 17. Timing and performance

Once the above is comfortable, look at `GenerationMetrics` usage in the two `platforms/sima/`
backends and in `JsonlCommandSink`'s run-log fields. This is the natural point to start measuring
the "to be measured" items from `docs/design.md` §12 — actual load times, first-inference
latency, and (if you swap in a larger SLM per `docs/deployment.md` §8) memory headroom under
co-residency.

## Suggested first exercises, in order

1. Run `--input text`, type a few phrases, and match each log line against
   `docs/data_flow.md`'s "Logging at every transition" example.
2. Feed `CommandExtractor` a handful of hand-written broken JSON strings and confirm each one
   maps to the validation rule you'd expect (`docs/intent_schema.md` §5).
3. Add one new rule-based pattern to `RuleBasedIntentResolver` for a phrasing it currently misses,
   and watch the fallback stop triggering for that phrase in the logs.
4. Run the same WAV file through `--input file` with two different `--slm-model` values and diff
   the two `JsonlCommandSink` logs.
5. Only after 1-4: run `--input microphone` and say a command out loud.
