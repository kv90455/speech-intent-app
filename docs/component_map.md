# Component Map

Every component in the pipeline, its interface, its data, and whether it needs this specific
board. "Off-board testable" means: importable and unit-testable on a laptop with Python 3.11 and
`PyYAML`, no MLA, no ALSA device required.

| Component | Input | Output | Hardware dependent? | Replaceable? | Off-board testable? |
|---|---|---|---|---|---|
| `AudioSource` | — | `AudioChunk` | Depends on implementation | Yes | Depends on implementation |
| `MicrophoneAudioSource` | — (reads `arecord` stdout) | `AudioChunk` | Yes — needs ALSA + capture device | Yes | No |
| `FileAudioSource` | WAV file path | `AudioChunk` | No | Yes | Yes |
| `MockAudioSource` | in-memory PCM / generator | `AudioChunk` | No | Yes | Yes |
| `VoiceActivityDetector` | `AudioChunk` | `Optional[SpeechSegment]` | No | Yes | Yes |
| `EnergyVAD` | `AudioChunk` | `Optional[SpeechSegment]` | No | Yes | Yes |
| `ASR` | `SpeechSegment` | `Transcript` | Depends on implementation | Yes | Depends on implementation |
| `WhisperASR` (`platforms/sima`) | `SpeechSegment` | `Transcript` | **Yes — MLA via `pyneat.ASRModel`** | Yes | No |
| `MockASR` | `SpeechSegment` | `Transcript` (canned/echoed text) | No | Yes | Yes |
| `TranscriptSource` | — | `Optional[Transcript]` | Depends on implementation | Yes | Depends on implementation |
| `AudioTranscriptSource` | composes `AudioSource` + `VAD` + `ASR` | `Optional[Transcript]` | Inherits from its `ASR`/`AudioSource` | Yes | Yes, with mocks |
| `TextTranscriptSource` | stdin line | `Transcript` (`source="text"`) | No | Yes | Yes |
| `KeywordBiaser` | `Transcript` | `Transcript` (text possibly corrected) | No | Yes | Yes |
| `PassthroughKeywordBiaser` | `Transcript` | `Transcript` (unchanged) | No | Yes | Yes |
| `WakeWordDetector` | `Transcript` | `WakeResult` (`woken: bool`, `command_text: str`) | No | Yes | Yes |
| `TranscriptWakeWordDetector` | `Transcript` | `WakeResult` | No | Yes | Yes |
| `KeywordDetector` | `str` (command text) | `list[str]` (matched keyword ids) | No | Yes | Yes |
| `RuleBasedKeywordDetector` | `str` | `list[str]` | No | Yes | Yes |
| `CommandRecognizer` | `str` (command text) | `bool` | No | Yes | Yes |
| `RuleBasedCommandRecognizer` | `str` | `bool` | No | Yes | Yes |
| `IntentResolver` | `str` (command text) | `IntentResult` | Depends on implementation | Yes | Depends on implementation |
| `RuleBasedIntentResolver` | `str` | `IntentResult` (`source="rule"`) | No | Yes | Yes |
| `SLMIntentResolver` | `str` | `IntentResult` (`source="slm"`, best-effort — not schema-validated) | **Yes — via its `SLMBackend`** | Yes | Yes, with `MockSLMBackend` |
| `FallbackIntentResolver` | `str` | `IntentResult` (delegates to primary, then secondary) | Inherits from its children | Yes | Yes, with mocks |
| `SLMBackend` | `prompt: str` (+ `system_prompt`, `max_new_tokens`) | `str` (raw model output) | Depends on implementation | Yes | Depends on implementation |
| `SiMaSLMBackend` (`platforms/sima`) | `prompt: str` | `str` | **Yes — MLA via `pyneat.GenAIModel`** | Yes | No |
| `MockSLMBackend` | `prompt: str` | `str` (canned/rule-based JSON) | No | Yes | Yes |
| `CommandExtractor` | `IntentResult` (validates `.raw_output`; carries `.source`/`.confidence` forward) | `StructuredCommand` — **the only schema-validation boundary** | No | Yes | Yes |
| `JsonCommandExtractor` | `IntentResult` | `StructuredCommand` (validated, or `UNKNOWN` + error) | No | Yes | Yes |
| `CommandSink` | `StructuredCommand` | external action | Depends on implementation | Yes | Depends on implementation |
| `ConsoleCommandSink` | `StructuredCommand` | stdout | No | Yes | Yes |
| `JsonlCommandSink` | `StructuredCommand` | appended `.jsonl` line | No | Yes | Yes |
| `SpeechCommandPipeline` (orchestrator) | `Transcript` (via a `TranscriptSource`) | calls `CommandSink.publish()` | Inherits from its components | N/A — this *is* the composition | Yes, with mocks |
| `Config` | `config.yaml` + CLI args | typed config object | No | N/A | Yes |

## Notes on specific rows

**`AudioTranscriptSource` is the only consumer of `VoiceActivityDetector` and `ASR`.** It is
constructed once per run with whichever concrete `AudioSource` and `ASR` the CLI/config select;
`--input file` and `--input microphone` differ only in which `AudioSource` is passed in, not in
any pipeline logic.

**`WakeWordDetector` operates on text, not audio**, by explicit design choice (see
`docs/design.md` §8 and the original request's Section 16). This is what makes
`TextTranscriptSource` a full citizen of the pipeline rather than a special case: everything
from `WakeWordDetector` downward cannot tell whether a `Transcript` came from Whisper or from a
keyboard.

**`KeywordBiaser` is pass-through in the initial implementation.** The runtime's Whisper
endpoint (verified against `core/src/genai/GenAIServer.cpp` and
`/usr/include/sima_lmm/whisper_model.hpp`) exposes only utterance-level `no_speech_prob` and
`avg_logprob` — no segments, no per-token logprobs, no n-best alternatives. Keyword
prioritization (e.g. preferring configured "James" over acoustically similar "names") therefore
cannot be ASR hypothesis rescoring; it must operate on the transcript string after the fact. The
interface is fixed now (`bias(transcript) -> transcript`) so a fuzzy/phonetic implementation can
replace `PassthroughKeywordBiaser` later without touching `WakeWordDetector`,
`CommandRecognizer`, or anything downstream.

**`KeywordDetector` is observational, not gating.** It reports which configured keywords appear
in the command text (for logging: `[KEYWORD] matched: turn_on, light, kitchen`) but the decision
of whether a command is *supported* is `CommandRecognizer`'s job, and the decision of *what it
means* is `IntentResolver`'s job. Keeping detection, recognition, and resolution as three
separate small classes — rather than one "understand the command" god-function — is what keeps
each one independently testable and independently replaceable.

**`FallbackIntentResolver` is a composite, not a special case.** It implements the same
`IntentResolver` interface as its two children:

```python
class FallbackIntentResolver(IntentResolver):
    def __init__(self, primary: IntentResolver, secondary: IntentResolver, min_confidence: float):
        ...
    def resolve(self, command_text: str) -> IntentResult:
        result = self.primary.resolve(command_text)
        if result.confidence >= self.min_confidence:
            return result
        return self.secondary.resolve(command_text)
```

This is why `IntentResult` must carry `confidence` and `source` from the first implementation of
`IntentResolver` (`docs/data_flow.md` §5), even before an SLM-backed resolver exists to fall back
to. Swapping `RuleBasedIntentResolver` alone for `FallbackIntentResolver(primary=RuleBasedIntentResolver(...),
secondary=SLMIntentResolver(...), min_confidence=0.8)` is a one-line change in `main.py`/config;
`CommandExtractor` and everything after it is unaffected either way.

**`IntentResolver` and `CommandExtractor` have different jobs and different failure
philosophies, and neither substitutes for the other.** An `IntentResolver` (rule-based, SLM, or
`FallbackIntentResolver` composing both) produces a best-effort `IntentResult` — it is allowed to
be wrong, and its `confidence` field is exactly the admission that it might be.
`CommandExtractor` is the one place that decides whether a candidate result is well-formed enough
to publish; it runs unconditionally on `IntentResult.raw_output`, for every `source` value, with
the full rule list from `docs/intent_schema.md` §5. `SLMIntentResolver` in particular only does a
cheap sanity check (parses as JSON, has a recognized `intent` value) to estimate its own
confidence — it deliberately does not run the full validation rule list itself, so there is never
a second, possibly-drifted copy of that logic living inside a resolver.

**Two backends are "depends on implementation" for hardware and off-board testability**: `ASR`
and `SLMBackend`. Every other component's hardware column is a flat No, which is intentional —
the MLA dependency is deliberately confined to exactly two adapter classes in `platforms/sima/`.
