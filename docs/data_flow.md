# Data Flow

Two producer paths — audio and text — converge on `Transcript` and share every stage after that.
This document walks the whole chain, transition by transition: data type, ownership, format,
expected size, timing, and possible errors. Data structures referenced here live in
`app/types.py`; the JSON contract for `StructuredCommand` is specified separately in
[docs/intent_schema.md](intent_schema.md).

```text
Path A (audio):
  PCM bytes -> AudioChunk -> [VAD] -> SpeechSegment -> [ASR] -> Transcript
Path B (text):
  stdin line -> Transcript                                    (direct)

Both paths converge:
  Transcript -> [KeywordBiaser] -> Transcript
             -> [WakeWordDetector] -> WakeResult (woken, command_text)
             -> [CommandRecognizer] -> bool
             -> [IntentResolver, with SLM fallback] -> IntentResult
             -> [CommandExtractor] -> StructuredCommand
             -> [CommandSink] -> external action
```

## 1. PCM bytes -> `AudioChunk`

- **Producer**: `MicrophoneAudioSource` (reads `arecord` stdout) or `FileAudioSource` (reads a
  WAV file via stdlib `wave`).
- **Type**: `AudioChunk(pcm: bytes, sample_rate: int, channels: int, timestamp: float)`.
- **Ownership**: each chunk is a fresh, immutable value; the source does not retain a reference
  after `read()` returns it.
- **Format**: signed 16-bit little-endian PCM, mono, 16000 Hz — matches what `arecord -f S16_LE
  -r 16000 -c 1` produces and what the runtime's `WhisperPreprocessor` requires for its PCM tensor
  path (`SAMPLE_RATE = 16000`, mono required — verified in `core/src/pipeline/tensor/TensorAudio.cpp`).
- **Expected size**: one chunk per `chunk_ms` of config (default 100 ms) = 3200 bytes at this
  format (16000 Hz x 2 bytes x 0.1 s).
- **Timing**: `MicrophoneAudioSource.read()` blocks until `arecord` has written a full chunk —
  effectively real-time paced by the hardware. `FileAudioSource.read()` returns as fast as the
  file can be read; it does **not** simulate real-time pacing, so a 10-second WAV processes in
  well under 10 seconds. This is a deliberate choice for fast iteration in Phase 4 and is called
  out in the code, not left implicit.
- **Possible errors**: `AudioSourceError` if `arecord` is missing or the configured device does
  not exist (`MicrophoneAudioSource`); `AudioFormatError` if a WAV file's sample rate/channel
  count does not match config and cannot be safely resampled (`FileAudioSource` — the initial
  implementation requires a pre-conformed WAV rather than silently resampling, so a format
  mismatch is a clear error, not a subtly wrong transcription).

## 2. `AudioChunk` -> `[VAD]` -> `SpeechSegment`

- **Consumer/producer**: `EnergyVAD.process(chunk) -> Optional[SpeechSegment]`.
- **Type**: `SpeechSegment(pcm: bytes, sample_rate: int, channels: int, start_ts: float, end_ts: float)`
  — the concatenation of every chunk from speech-start to speech-end (plus a small fixed padding
  in each direction, configurable, default 200 ms, so a soft word onset/offset is not clipped).
- **Ownership**: `EnergyVAD` owns an internal accumulation buffer between calls; it returns a copy
  as a `SpeechSegment` only when an utterance closes, and clears its buffer immediately after.
  Callers never see or mutate the VAD's internal buffer.
- **Format**: same PCM format as the input chunks (16-bit mono, 16 kHz); `SpeechSegment` never
  changes sample rate or encoding.
- **Expected size**: highly variable — a short command ("stop") might be 4000-8000 ms of buffered
  silence-padding plus ~0.5-1 s of speech; a longer command ("move to the kitchen and turn on the
  light") might be 2-4 s. There is a configurable `max_segment_ms` (default 8000) as a safety cap
  so a stuck-open VAD (e.g. continuous background noise misread as speech) cannot grow the buffer
  unboundedly; on the cap being hit, the segment is force-closed and emitted as-is.
- **Timing**: `process()` is called once per chunk and returns `None` on every call except the
  one that closes an utterance — so most calls are O(1) and cheap; the segment-closing call
  includes the cost of copying the accumulated buffer (a few hundred KB at most).
- **Possible errors**: none expected in normal operation; a segment that is entirely silence
  padding with no chunk ever classified as "speech" is not emitted at all (this is what the VAD
  is for — Phase 5 documents this as the reason VAD exists ahead of ASR: it prevents Whisper
  from being invoked, and burning MLA time, on background noise).

## 3. `SpeechSegment` -> `[ASR]` -> `Transcript`

- **Consumer/producer**: `ASR.transcribe(segment) -> Transcript`. In the real implementation
  (`WhisperASR`, `platforms/sima/asr_backend.py`) this converts the 16-bit PCM segment to a
  float32 audio tensor and calls `pyneat.ASRModel.run()` (see `docs/design.md` §3.1); the mock implementation
  (`MockASR`) returns a preconfigured or generator-driven transcript with no I/O.
- **Type**: `Transcript(text: str, language: str, source: str, no_speech_prob: Optional[float],
  avg_logprob: Optional[float], duration_s: float)`.
- **Ownership**: a fresh, immutable value per call; nothing downstream mutates it (`KeywordBiaser`
  returns a *new* `Transcript` with corrected text rather than mutating in place, so the original
  ASR output remains available for logging even after biasing).
- **Format**: `text` is UTF-8, unnormalized Whisper output (may include punctuation and casing);
  `language` is a two-letter code or `"auto"`'s resolved detection; `no_speech_prob` and
  `avg_logprob` are the two confidence signals the runtime actually exposes (see
  `docs/design.md` §3 — no segments, no per-token logprobs, no n-best list are available).
- **Expected size**: `text` is typically 1-15 words for this application's command-style
  utterances.
- **Timing**: dominated by MLA inference; not yet measured on this board (`docs/design.md` §12).
  `Transcript` timing is captured via the pipeline's own wall-clock measurement around the
  `transcribe()` call plus `GenerationResult.metrics` (`time_to_first_token_s`,
  `tokens_per_second`) when the real backend is used.
- **Possible errors**: `ASRError` wraps any exception from `pyneat.ASRModel.run()` (MLA failure,
  malformed audio) with the segment's duration attached for diagnostics. A transcript whose
  `no_speech_prob`/`avg_logprob` fail the configured thresholds (defaults borrowed from the
  Studio's `asr_metadata.py`: `no_speech_prob > 0.6`, `avg_logprob <= -1.0`) is tagged
  `Transcript.ignored = True, ignored_reason = "no_speech" | "low_confidence"` rather than raising
  — a quiet/noisy segment is an expected outcome, not an exceptional one, and the pipeline simply
  does not proceed past a transcript so tagged.

## 3'. stdin line -> `Transcript` (the text path)

- **Producer**: `TextTranscriptSource.read()`.
- **Type**: identical `Transcript`, with `source="text"`, `language=cfg.default_language`,
  `no_speech_prob=None`, `avg_logprob=None`, `duration_s=0.0`.
- **Ownership/format**: the raw line, stripped of the trailing newline, is used as `text`
  verbatim — no normalization here, so behavior differs from ASR output only in whatever
  normalization Whisper itself would have applied (e.g. casing), which is intentional: it lets a
  developer type exactly the phrase they want the downstream pipeline to see.
- **Timing**: effectively instantaneous; blocks on the user, not on any model.
- **Possible errors**: `EOFError` on stdin close (e.g. piped input exhausted, or `Ctrl+D`) is
  treated as end-of-stream, causing `read()` to return `None`, the same signal `AudioTranscriptSource`
  gives at the end of a file. The pipeline's outer loop treats both identically.

## 4. `Transcript` -> `[KeywordBiaser]` -> `Transcript`

- **Type in/out**: `Transcript -> Transcript` (text field possibly rewritten; all other fields
  copied through unchanged).
- **Initial implementation**: `PassthroughKeywordBiaser` — returns its input unchanged. This
  exists as a documented no-op specifically so that adding real biasing later is a drop-in
  replacement, not an interface change (see `docs/component_map.md` for why true ASR rescoring is
  not possible with this runtime, and why biasing must happen here, at the string level).
- **Timing/errors**: negligible cost; no errors expected from the passthrough. A future biasing
  implementation's error handling (e.g. a malformed keyword lexicon) is out of scope for Phase 1.

## 5. `Transcript` -> `[WakeWordDetector]` -> `WakeResult`

- **Type**: `WakeResult(woken: bool, command_text: str)`.
- **Behavior**: matches the configured wake phrase (default `"James"`) as a prefix (case-
  insensitive, whitespace-normalized) of `transcript.text`. If present, `woken=True` and
  `command_text` is everything after the phrase, stripped. If the transcript is *not* prefixed
  with the wake phrase but a wake word was heard recently (the `wake_active_until` state from
  `docs/design.md` §8), the whole transcript is treated as `command_text` with `woken=True`
  inherited from that pending state. Otherwise `woken=False` and `command_text=""`.
- **Possible errors**: none — an unmatched transcript is a normal outcome (`woken=False`), not an
  exception. This is the `NO_WAKE_WORD` case in the error/outcome taxonomy below, and it is a
  *result*, not a raised error, precisely because "the user was just talking to someone else" is
  the expected common case for a continuously-listening system.

## 6. `command_text` -> `[CommandRecognizer]` -> `bool`

- **Type**: `str -> bool`.
- **Behavior**: deterministic matching against configured command patterns (e.g. requiring at
  least one recognized verb: move/stop/turn on/turn off/set). Returns `False` for text that does
  not look like a supported command ("hello", "what's the weather").
- **Possible errors**: none; `False` is the expected outcome for out-of-scope input
  (`UNSUPPORTED_COMMAND` in the taxonomy below).

## 7. `command_text` -> `[IntentResolver, with fallback]` -> `IntentResult`

`IntentResolver`'s job stops at producing a best-effort `IntentResult`. It is **not** a
validation boundary and it does not need to fully agree with the schema in
`docs/intent_schema.md` — that is exclusively `CommandExtractor`'s job, in Section 8. This
separation is deliberate: an `IntentResolver` answers "what does this command probably mean,"
`CommandExtractor` answers "is this actually a well-formed, schema-conformant command." Keeping
them as two classes with two different failure philosophies (best-effort vs. strict) is what
lets `CommandExtractor` be the single place that guarantees a `StructuredCommand` is safe to act
on, regardless of which resolver produced the `IntentResult` feeding it.

- **Type**: `IntentResult(intent: str, parameters: dict, confidence: float, source: str,
  raw_output: Optional[str])`. `raw_output` is the resolver's unprocessed candidate — for the
  rule-based path, the JSON string it would itself emit; for the SLM path, the model's raw text,
  byte-for-byte, before any parsing. `raw_output` is what Section 8 actually validates; `intent`/
  `parameters` on the `IntentResult` are the resolver's own best guess, used only for the
  confidence-threshold decision in this section, never passed directly to a `CommandSink`.
- **Primary**: `RuleBasedIntentResolver` — deterministic keyword/regex matching against the
  intent schema (`docs/intent_schema.md`); always returns `source="rule"` and a confidence of
  either a high fixed value (clear match) or 0.0 (`intent="UNKNOWN"`). Because it only ever
  constructs `intent`/`parameters` values that are already schema-conformant by construction, its
  `raw_output` trivially passes Section 8's validation — but it is not exempt from going through
  Section 8 (see §8's note on this).
- **`SLMIntentResolver`**: builds the constrained prompt from `docs/intent_schema.md` §4, calls
  `SLMBackend.generate(...)`, and gets back a raw string. It does a **lightweight, best-effort**
  parse only — attempt `json.loads`, check that an `"intent"` key is present and its value is one
  of the eight known intent names — purely to assign a rough `confidence` (e.g. `0.9` if that
  lightweight check passes, `0.0` if the string is not JSON or names an unrecognized intent) and
  to fill `intent`/`parameters` on the `IntentResult` for logging/telemetry. It does **not** run
  the full rule list from `docs/intent_schema.md` §5 (no required-parameter check, no extra-key
  stripping, no type coercion) — that would duplicate, and could drift from, `CommandExtractor`.
  `SLMIntentResolver.raw_output` is always the model's untouched text, so Section 8 sees exactly
  what the model produced.
- **Fallback trigger**: if `primary.resolve(...).confidence < intent.min_confidence` (config,
  default 0.8), `FallbackIntentResolver` calls `SLMIntentResolver` and returns its `IntentResult`
  instead.
- **Expected size/timing**: SLM path is dominated by MLA inference (measured via
  `GenerationMetrics`, `docs/design.md` §12); rule path is microseconds.
- **Possible errors**: `SLMError` wraps any exception from `pyneat.GenAIModel.run()`; if raised,
  `FallbackIntentResolver` catches it and returns `IntentResult(intent="UNKNOWN", confidence=0.0,
  source="slm_error", raw_output=None)` rather than propagating — a hardware/runtime failure
  degrades to "unknown command," not a crash.

## 8. `IntentResult` -> `[CommandExtractor]` -> `StructuredCommand`

`CommandExtractor` is the **only** schema-validation boundary in the pipeline — the single place
that decides whether a command is well-formed enough to act on. It is called exactly once per
utterance, on `IntentResult.raw_output`, regardless of `source`.

- **Type**: `StructuredCommand(intent: str, parameters: dict, valid: bool, error: Optional[str],
  source: str, confidence: float)`.
- **Behavior**: parses `IntentResult.raw_output` as JSON and runs the full ordered rule list from
  `docs/intent_schema.md` §5 (empty output, not-JSON, not-an-object, missing/unknown `intent`,
  missing/wrong-type `parameters`, extra top-level keys, missing required parameters, wrong
  parameter types, extra parameter keys) — the same rule list, the same code path, whether
  `raw_output` came from `RuleBasedIntentResolver` or `SLMIntentResolver`. The rule-based path is
  not special-cased or skipped: it is schema-conformant by construction, so it is expected to
  sail through every rule, but it still goes through them, so a future bug in the rule-based
  resolver that accidentally produced a malformed result would be caught the same way a malformed
  SLM response is. `source` and `confidence` on the resulting `StructuredCommand` are carried
  over from the input `IntentResult` unchanged — `CommandExtractor` validates *shape*, it does
  not re-derive or second-guess confidence.
- **Possible errors**: never raises; a validation failure produces `StructuredCommand(intent=
  "UNKNOWN", valid=False, error="<reason>", ...)`. This is the load-bearing rule of the whole
  pipeline: **no raw SLM output ever reaches a `CommandSink`.** `IntentResolver` (Section 7) may
  be wrong about what a command means; only `CommandExtractor` (this section) decides whether the
  result is safe to publish.

## 9. `StructuredCommand` -> `[CommandSink]` -> external action

- **Type**: `StructuredCommand -> None` (side effect only).
- **`ConsoleCommandSink`**: pretty-prints the JSON to stdout.
- **`JsonlCommandSink`**: appends one JSON object per line to a run-log file, including per-stage
  timings and the resolved model names, for later scoring against a fixed test phrase set
  (`docs/design.md` §"Measurement hooks" in the plan; formalized once Phase 10 is reached).
- **Possible errors**: `OutputError` on a sink-level failure (e.g. disk full writing the JSONL
  file); this does not unwind the whole pipeline — the utterance was still correctly resolved,
  only its delivery failed, so it is logged and the pipeline continues listening.

## Error / outcome taxonomy

Distinct outcomes are modeled as distinct values, not a single `except Exception: pass`:

| Name | Where it originates | Represents |
|---|---|---|
| `NO_SPEECH` | `EnergyVAD` / confidence gate on `Transcript` | Silence, or speech-shaped noise below confidence threshold |
| `ASR_ERROR` | `WhisperASR` | MLA/runtime failure during transcription |
| `NO_WAKE_WORD` | `WakeWordDetector` | Transcript did not begin with (or follow) the configured wake phrase — expected, not exceptional |
| `UNSUPPORTED_COMMAND` | `CommandRecognizer` | Transcript matched the wake word but not a known command shape |
| `SLM_ERROR` | `SLMIntentResolver` / `SiMaSLMBackend` | MLA/runtime failure during intent resolution |
| `INVALID_INTENT` | `CommandExtractor` | Parsed JSON names an intent outside the schema |
| `INVALID_PARAMETERS` | `CommandExtractor` | Missing, mistyped, or extra parameters for the given intent |
| `OUTPUT_ERROR` | `CommandSink` | The validated command could not be delivered |

Each has its own exception class in `app/errors.py` (all deriving from a common
`PipelineError`) or, where the outcome is routine rather than exceptional (`NO_SPEECH`,
`NO_WAKE_WORD`, `UNSUPPORTED_COMMAND`), a plain returned value/flag instead of a raised
exception — matching Section 37 of the original request ("do not simply catch everything as
`Exception` and continue silently").

## Logging at every transition

Every stage above logs its input/output at `INFO` level with a stage tag, matching the target
end-to-end log format:

```text
[AUDIO] chunk received
[VAD] speech started
[VAD] speech ended (1.4s)
[ASR] transcribing...
[ASR] "James move to the kitchen"  (no_speech_prob=0.02 avg_logprob=-0.31)
[WAKE] detected — command="move to the kitchen"
[COMMAND] supported
[INTENT] resolving (rule)...
[INTENT] low confidence (0.3) — falling back to SLM
[SLM] backend=sima model=LFM2.5-350M-a16w4
[SLM] inference complete (ttft=0.18s tps=42.1)
[EXTRACT] intent=MOVE location=kitchen
[OUTPUT] command emitted
```

This is not incidental — per the original request's Section 27, the logs are part of the
educational design, and the tags above (`[AUDIO]`, `[VAD]`, `[ASR]`, `[WAKE]`, `[COMMAND]`,
`[INTENT]`, `[SLM]`, `[EXTRACT]`, `[OUTPUT]`) map one-to-one to the stages in this document.
