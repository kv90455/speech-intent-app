# Design — Speech-to-Intent Reference Application

Status: Phase 1 (documents only). No application code exists yet. This document is the
architecture that Phases 2-10 implement incrementally.

## 1. Goal

A small, single-process reference application on the SiMa Modalix DevKit that turns spoken
or typed natural-language commands into a validated structured JSON command:

```text
"James, move to the kitchen"
    -> {"intent": "MOVE", "parameters": {"location": "kitchen"}}
```

It is a command-understanding pipeline, not a chatbot. The on-device SLM is used as an intent
parser / fallback classifier, not for open-ended generation. See
[docs/intent_schema.md](intent_schema.md) for the exact output contract.

This is a companion project to `apps/examples/genai/neat-genai-studio`
(`apps/examples/genai/neat-genai-studio/ARCHITECTURE.md`), not a replacement for it and not a
modification of it. The Studio is used only as prior art: it proves Whisper and an SLM both run
on this board, and its source is the authority this document cites for facts about the runtime.
Nothing here imports Studio code or requires the Studio to be running.

## 2. Process and runtime model

One Python process, one thread of control:

```text
python -m app --input {text|file|microphone} [--config configs/lfm350.yaml]
```

There is no server, no client, no HTTP, no second process, and no browser. The process:

1. Parses CLI args and loads `config.yaml`.
2. Decides, from `--input`, which backends this run actually needs (Section 6.6): `--input
   text` needs neither ASR nor SLM constructed until intent resolution needs one; `--input
   file`/`--input microphone` need the ASR backend for their `TranscriptSource`. The SLM backend
   is only constructed if the configured `IntentResolver` chain can reach an `SLMIntentResolver`
   at all (i.e. `intent.fallback: slm` in config) — a rule-only configuration never constructs
   it.
3. Validates and constructs exactly the backends decided in step 2 (Section 6), and runs one
   warm-up inference per SiMa-backed model actually constructed (Section 6.2).
4. Constructs the selected `TranscriptSource` (Section 4) from the backends built in step 2.
5. Loops: `read()` a `Transcript`, run it through the pipeline, print/emit the result.
6. On `Ctrl+C` or end of input, shuts down cleanly (no background threads to join beyond the
  optional `arecord` subprocess, which is terminated).

Compare with the Studio's four-hop chain (browser -> Flask -> `pyneat.GenAIServer` HTTP ->
MLA) documented in its `ARCHITECTURE.md` §2: that exists because the Studio has a browser client
that needs HTTPS for camera/microphone permissions, and because Flask needs to reach the model
server without exposing raw HTTP on a mixed-content page. This application has a terminal as
its only client, so none of that is needed — the pipeline calls `pyneat` directly, in the same
process, on the same thread that read the input.

## 3. The `pyneat` API surface actually used

Verified by introspecting the installed package (`~/pyneat`, `pyneat` 0.4.0, platform 2.1.3,
ABI 4) and by reading `core/src/genai/` in this repository. This is the complete list; nothing
else from `pyneat`'s ~260 top-level symbols is used.


| Symbol                         | Used for                                                                                                                                        |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `pyneat.ASRModel(model_dir)`   | Whisper, loaded once at startup                                                                                                                 |
| `pyneat.GenAIModel(model_dir)` | SLM, loaded once at startup                                                                                                                     |
| `pyneat.GenerationRequest()`   | Built per call: `.audio`, `.language`, `.asr_task` for ASR; `.system_prompt`, `.prompt`, `.max_new_tokens` for the SLM |
| `pyneat.GenerationResult`      | Returned by `.run()`: `.text`, `.language`, `.no_speech_prob`, `.avg_logprob`, `.reasoning`, `.finish_reason`, `.metrics`                       |
| `pyneat.GenerationMetrics`     | `.time_to_first_token_s`, `.tokens_per_second`, `.generated_tokens` — same shape for ASR and SLM                                                |
| `pyneat.ASRTask.Transcribe`    | Passed as `request.asr_task`                                                                                                                    |

`pyneat.prewarm_runtime()` exists (verified in the installed package, `pyneat` 0.4.0) but is
**not used** by this application. It is `gst_init_once()` under a Python-facing name
(`core/src/gst/GstInit.cpp`): it registers GStreamer custom metadata types, camera/JPEG-demux
bridge elements, and log-suppression handlers. It has nothing to do with the MLA or with
`ASRModel`/`GenAIModel`, and calling it would be pure overhead for a process that opens no
GStreamer pipeline and touches no camera. The corresponding earlier draft of this document was
wrong to imply it warms up model/MLA state; that line has been removed. The actual MLA
connection init path is documented in Section 6.2 below — it requires no explicit call from this
application at all.

Both model classes expose the same two methods used here: `.run(request) -> GenerationResult`
and `.model_id() -> str`. `.stream(...)` exists on both but is not used — this application is not
interactive-token-streaming to a UI, so blocking `.run()` is simpler and is exactly what "prefer
correctness and clarity before performance" calls for.

Everything else in the application — audio capture, VAD, wake-word matching, command
recognition, rule-based resolution, JSON validation — is plain Python with no `pyneat` import.
Only two files import it: `platforms/sima/asr_backend.py` and `platforms/sima/slm_backend.py`.

### 3.1 The two call sites, in full

```python
# platforms/sima/asr_backend.py
samples = np.frombuffer(segment.pcm, dtype="<i2").astype(np.float32)
samples *= 1.0 / 32768.0
audio = pyneat.Tensor.from_numpy(samples, copy=True, memory=pyneat.TensorMemory.CPU)
spec = pyneat.AudioSpec()
spec.sample_rate = segment.sample_rate
spec.channels = segment.channels
spec.interleaved = True
audio.semantic.audio = spec
req = pyneat.GenerationRequest()
req.audio = audio                    # float32 PCM, mono 16 kHz
req.language = self._language        # "auto" or e.g. "en"
req.asr_task = pyneat.ASRTask.Transcribe
result = self._model.run(req)
# result.text, result.language, result.no_speech_prob, result.avg_logprob, result.metrics
```

```python
# platforms/sima/slm_backend.py
req = pyneat.GenerationRequest()
req.system_prompt = INTENT_SYSTEM_PROMPT      # see docs/intent_schema.md
req.prompt = f"Command: {command_text}"
req.max_new_tokens = self._max_new_tokens      # config, default 96
req.enable_thinking = False                    # no reasoning needed for short JSON
result = self._model.run(req)
# result.text (raw JSON candidate), result.reasoning, result.metrics
```

The PCM tensor path avoids writing and decoding a temporary WAV. `audio_file` remains available
in the Neat API but is not used by this application. The input audio still comes from 16-bit,
16 kHz mono chunks; tensor samples are converted to float32 in the range [-1, 1).

## 4. Component architecture

Every stage is a small class implementing a narrow interface. Interfaces are shown as Python
`abc.ABC`s but the real requirement is duck-typing simplicity, not formal inheritance.

```python
# app/audio/base.py
class AudioSource(ABC):
    def start(self) -> None: ...
    def read(self) -> Optional[AudioChunk]: ...   # None at end-of-stream
    def stop(self) -> None: ...

# app/vad/base.py
class VoiceActivityDetector(ABC):
    def process(self, chunk: AudioChunk) -> Optional[SpeechSegment]: ...
    # Returns a completed SpeechSegment when trailing silence closes an utterance,
    # else None (still accumulating, or still silent).

# app/asr/base.py
class ASR(ABC):
    def transcribe(self, segment: SpeechSegment) -> Transcript: ...

# app/input/base.py  (see Section 5)
class TranscriptSource(ABC):
    def read(self) -> Optional[Transcript]: ...

# app/keywords/biaser.py
class KeywordBiaser(ABC):
    def bias(self, transcript: Transcript) -> Transcript: ...   # may rewrite .text

# app/wakeword/detector.py
class WakeWordDetector(ABC):
    def detect(self, transcript: Transcript) -> WakeResult: ...  # (woken: bool, command_text: str)

# app/keywords/detector.py
class KeywordDetector(ABC):
    def detect(self, text: str) -> list[str]: ...

# app/command/recognizer.py
class CommandRecognizer(ABC):
    def recognize(self, text: str) -> bool: ...

# app/intent/base.py
class IntentResolver(ABC):
    # Best-effort only. Returns a candidate IntentResult; does not guarantee schema conformance.
    def resolve(self, command_text: str) -> IntentResult: ...

# app/slm/base.py
class SLMBackend(ABC):
    def generate(self, prompt: str, system_prompt: str = "", max_new_tokens: int = 96) -> str: ...

# app/command/extractor.py
class CommandExtractor(ABC):
    # The only schema-validation boundary in the pipeline. Takes the full IntentResult (not
    # just the raw string) because the resulting StructuredCommand carries source/confidence
    # forward unchanged (docs/data_flow.md Section 8) — extractor validates *shape* only, it
    # does not invent or re-derive those two fields. Validation itself is applied to
    # intent_result.raw_output. Never raises.
    def extract(self, intent_result: IntentResult) -> StructuredCommand: ...

# app/output/base.py
class CommandSink(ABC):
    def publish(self, command: StructuredCommand) -> None: ...
```

Data structures (`AudioChunk`, `SpeechSegment`, `Transcript`, `WakeResult`, `IntentResult`,
`StructuredCommand`) are plain `@dataclass`es in `app/types.py`; their exact fields and the
transitions between them are specified in [docs/data_flow.md](data_flow.md).

## 5. Input sources converge on `Transcript`

This is the seam that makes text input a first-class alternative to the microphone without any
duplicated downstream logic.

`WakeWordDetector.detect()` operates on transcript **text**, not audio — that was true before
text input was in scope (an acoustic wake-word model was explicitly deferred; see Section 8).
Because of that, anything that can produce a `Transcript` can drive the entire pipeline below it.

```python
class TranscriptSource(ABC):
    def read(self) -> Optional[Transcript]: ...
```

Two implementations, both under `app/input/`:

- `AudioTranscriptSource(audio_source, vad, asr)` — the only place `VoiceActivityDetector`
and `ASR` are invoked from. `read()` pulls chunks from `audio_source`, feeds each to `vad`,
and when `vad.process()` returns a completed `SpeechSegment`, calls `asr.transcribe()` and
returns the `Transcript` (`source="asr"`). One class, reused for microphone, file, and mock
audio by constructing it with a different `AudioSource`.
- `TextTranscriptSource()` — `read()` blocks on `input()`, and wraps the line directly as
`Transcript(text=line, language=cfg.default_language, source="text", no_speech_prob=None, avg_logprob=None)`. No VAD, no ASR, no MLA touch at all.

The pipeline's run loop is input-agnostic:

```python
while running:
    transcript = source.read()          # the only line that differs by --input
    if transcript is None:
        continue
    pipeline.handle(transcript)         # identical for every input source
```

`pipeline.handle()` — `KeywordBiaser -> WakeWordDetector -> CommandRecognizer -> IntentResolver (with SLM fallback) -> CommandExtractor -> CommandSink` — is one function with one parameter
type (`Transcript`). There is no `if text_mode:` anywhere below `TranscriptSource`; the only
place that differs by `--input` is which `TranscriptSource` `main.py` constructs.

`Transcript.source` exists only for logging and later evaluation (e.g. filtering a JSONL run log
to text-only test sessions). No component branches on it.

Text mode is intentionally a development and testing aid, not a production interaction mode: it
lets every downstream stage — wake word, keyword biasing, command recognition, rule-based and
SLM intent resolution, fallback, extraction, validation, output — be exercised by typing at a
prompt, with no microphone and (if the rule-based resolver is confident) no MLA inference at all.

## 6. Model lifecycle



### 6.1 Why there is no `ModelManager`

The Studio's `ModelManager` (`apps/examples/genai/neat-genai-studio/src/python/server/model_manager.py`,
~900 lines) exists to host **arbitrary models chosen at runtime** from a catalog, evict the
previous one to fit a memory budget, learn load-time ETAs, and roll back failed loads without
restarting the process — because a browser user can ask to load any downloaded model at any
moment.

This application chooses exactly two models, once, at startup, from configuration
(Section 9). There is nothing to evict and nothing to schedule. The only piece of that manager
worth keeping is the idea of a synchronous warm-up call so load failures surface at boot instead
of on the first real utterance (Section 6.2) — about ten lines instead of nine hundred.

### 6.2 Lazy load and the warm-up call

Both `ASRModel` and `GenAIModel` construct cheaply: the constructor only calls
`inspect_model_directory()` (path/config validation, Section 6.3), it does not touch the MLA.
Evidence: `ASRModel::Impl::load()` in `core/src/genai/ASRModel.cpp` is only invoked from inside
`run()` (and `stream()`), guarded by a `load_mutex` and an early return if `whisper_model` is
already set. The real accelerator load happens on the **first** `run()` call.

Consequence: the application performs one throwaway inference per model immediately after
construction —

```text
[MODEL] ASR: whisper-small-a16w8  loading...
[MODEL] ASR: whisper-small-a16w8  ready (12.4s)
[MODEL] SLM: LFM2.5-350M-a16w4    loading...
[MODEL] SLM: LFM2.5-350M-a16w4    ready (4.1s)
```

so that a bad model, a full MLA, or a runtime error is reported clearly at startup rather than
mid-conversation, and so the first real utterance is not slower than the rest.

The actual MLA connection is opened inside that first `run()`, not by any call this application
makes: `ASRModel::Impl::load()` and `VisionLanguageModel::Impl::load()` both call
`internal::ensure_llima_runtime_connected()` before constructing their respective model object
(`core/src/genai/ASRModel.cpp:43`, `core/src/genai/VisionLanguageModel.cpp:356`), and that
function is wrapped in `std::call_once` (`core/src/genai/GenAIInternal.cpp:189-196`), so the
first model to load — whichever it is — pays the one-time cost of `connect_mla_rt({})` and the
rest of the runtime setup, and every model after it (in this process) reuses that connection.
There is no `pyneat` symbol this application needs to call to "start" the MLA connection; it is
an implicit side effect of the first real `.run()`, which is exactly why the warm-up call above
exists — to make that implicit, one-time cost happen at a predictable point (startup) instead of
on an arbitrary first utterance.

### 6.3 Model validation

`inspect_model_directory()` (`core/src/genai/GenAIInternal.cpp`) is the authority and already
enforces everything needed to reject an incompatible artifact:

- the directory must exist;
- it must contain a `devkit/` subdirectory;
- it must contain an `elf_files/` subdirectory;
- it must contain **exactly one** of `devkit/vlm_config.json` or `devkit/whisper_config.json`
(both present, or neither, is a `std::runtime_error`);
- that config file must parse as JSON.

`ASRModel` additionally rejects a directory whose classified task is not ASR; `GenAIModel`
accepts either task (ASR or VisionLanguage) via its internal `std::variant`.

`platforms/sima/validate.py` reproduces these same checks in Python **before** constructing the
model, purely to turn a C++exception message into one naming the specific missing/duplicate
file (e.g.++ `"whisper-small-a16w8: missing devkit/whisper_config.json — is this an ASR model?"`++).
It does not replace or race the C++ check; pyneat remains the authority, and a mismatch between
the two checks is itself a bug to fix in `validate.py`, not something the app papers over.

### 6.4 Co-residency: verified from source

Both models are expected to be resident in the same process for the whole run. This is not an
assumption:

- `ensure_llima_runtime_connected()` (`core/src/genai/GenAIInternal.cpp`) is wrapped in
`std::call_once` and calls `connect_mla_rt({})` **exactly once per process**, regardless of how
many `ASRModel`/`GenAIModel` instances exist. Every model in the process shares that one
connection.
- `GenAIModel::Impl::model` is a `std::variant<VisionLanguageModel, ASRModel>` over the same
underlying machinery.
- `GenAIServer` (the Studio's own multi-model host) keeps a map of many such models in one
process — this is the same mechanism, just without the catalog/eviction logic wrapped around
it.

The limiting resource is memory, not the API. On this board: 11 GiB total RAM,
`whisper-small-a16w8` at 1.1 GB and `LFM2.5-350M-a16w4` at 805 MB — comfortable. A larger SLM
(e.g. `gemma-4-E2B-it-GPTQ-a16w4` at 6.5 GB) is still expected to coexist with Whisper but is the
configuration to watch first if memory pressure appears; this is a "to be measured" item
(Section 12), not a blocker.

### 6.5 The board services this application does not touch

`simaai-appcomplex.service` (MLA initialization + shared-memory server) runs as a system service
independent of this application, confirmed running via `systemctl`. `ensure_llima_runtime_connected()`
connects to it; nothing in this application starts, stops, or resets it, and nothing here
requires root or system-service permissions. This mirrors the Studio's own stated policy of never
restarting board runtime services on a model-load failure.

### 6.6 Text mode never touches ASR

`--input text` must not construct `WhisperASR`/`ASRModel` at all, not merely "not call it." This
matters because construction is not free even before the MLA connects — Section 6.3's directory
validation, and eventually the process's own startup log lines, would be misleading noise for a
run that will never transcribe anything. Concretely:

- `main.py` builds an `AudioTranscriptSource` (which owns the `ASR` instance) only when `--input`
  is `file` or `microphone`. For `--input text`, it builds a `TextTranscriptSource` instead and
  the `ASR`/`WhisperASR` class is never imported into a live object — no `ASRModel(...)` call, no
  model-directory validation for the ASR model, no `[MODEL] ASR: ... loading...` log line.
- The one thing `--input text` *can* still construct is the SLM backend, and only if intent
  resolution is configured to need one (`intent.fallback: slm`). A configuration with
  `intent.primary: rule_based` and no fallback constructs neither model and can run
  `python -m app --input text` with zero MLA interaction whatsoever — this is what makes text
  mode usable as a true off-board-equivalent smoke test on the board itself, not just a
  convenience for typing instead of speaking.
- This is enforced by construction order in `main.py`, not by a runtime `if input_mode ==
  "text": skip` guard inside the ASR backend — the guard is "don't build the object," not "build
  it and don't use it." Phase 2's implementation (Section "Phase 2" below) verifies this with a
  unit test asserting that `--input text` with a rule-only config never imports/constructs
  anything from `platforms/sima/`.

## 7. Hardware boundary: `app/` vs `platforms/sima/`

```text
app/            generic Python — runs unmodified on a laptop with mock backends
platforms/sima/ the only code that imports pyneat or touches the MLA
```


| Directory                                                                                   | Contents                                              | Requires Modalix?                          |
| ------------------------------------------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------ |
| `app/audio/`, `app/vad/`, `app/input/`                                                      | AudioChunk plumbing, VAD, TranscriptSource            | No                                         |
| `app/asr/base.py`, `app/asr/mock.py`                                                        | `ASR` interface, mock implementation                  | No                                         |
| `app/keywords/`, `app/wakeword/`, `app/command/`, `app/intent/` (except `slm.py`'s backend) | pure string/JSON logic                                | No                                         |
| `app/slm/base.py`, `app/slm/mock.py`                                                        | `SLMBackend` interface, mock implementation           | No                                         |
| `app/output/`, `app/pipeline/`, `app/config.py`, `app/types.py`, `app/errors.py`            | orchestration, config, data types                     | No                                         |
| `platforms/sima/asr_backend.py`                                                             | `pyneat.ASRModel` wrapper implementing `ASR`          | **Yes**                                    |
| `platforms/sima/slm_backend.py`                                                             | `pyneat.GenAIModel` wrapper implementing `SLMBackend` | **Yes**                                    |
| `platforms/sima/validate.py`                                                                | model-directory pre-checks                            | No (pure filesystem/JSON)                  |
| `app/audio/microphone.py`                                                                   | `arecord` subprocess                                  | Needs ALSA + a capture device, not the MLA |


Everything in `app/` is importable and unit-testable on any machine with Python 3.11 and
`PyYAML`; the mock ASR and mock SLM backends (Section 8 of `docs/component_map.md`) let the full
pipeline run end-to-end off-board. Only `platforms/sima/` and `app/audio/microphone.py` require
this specific board.

## 8. Minimal state

The system deliberately avoids a pipeline-wide state machine. Two small, local pieces of state
exist, each justified independently:

1. **Inside** `EnergyVAD`: an `in_speech` flag and a trailing-silence sample counter. Deciding
  "this utterance has ended" is inherently a function of *recent history*, not of one chunk in
   isolation — there is no way to make this stateless without changing what a chunk means.
2. **Inside the pipeline orchestrator**: a `wake_active_until` timestamp. The target interaction
  allows the wake phrase and the command to arrive as either one utterance ("James move to
   the kitchen") or two separate ones ("James" ... "move to the kitchen"). A short window
   after a bare wake word lets the next utterance be treated as the command without requiring the
   wake phrase to be repeated.

Both are plain attributes on the object that owns them, not a shared enum threaded through every
function call. No acoustic wake-word engine, no multi-turn dialogue state, and no session concept
exist yet — none are required by the phases in scope.

## 9. Model swappability

Models are named in configuration and never referenced by name in pipeline code:

```yaml
models_dir: /media/nvme/llima/models
asr:
  backend: sima            # sima | mock
  model: whisper-small-a16w8
  language: auto
slm:
  backend: sima            # sima | mock
  model: LFM2.5-350M-a16w4
  max_new_tokens: 96
intent:
  primary: rule_based
  fallback: slm
  min_confidence: 0.8
wakeword:
  phrase: "James"
keywords: []
```

```bash
python -m app --config configs/lfm350.yaml
python -m app --slm-model LFM2.5-1.2B-Instruct-Autoround-a16w4
python -m app --asr-model whisper-small-a16w8
```

`main.py` resolves the selection, runs `platforms/sima/validate.py` against it, constructs the
backends, and logs:

```text
[MODEL] ASR: whisper-small-a16w8
[MODEL] SLM: LFM2.5-350M-a16w4
```

Switching models is a process restart, not a dynamic manager — consistent with Section 21/35 of
the original request (no dynamic catalog in the initial implementation). Candidates present on
this board today: ASR — `whisper-small-a16w8`; SLM — `LFM2.5-350M-a16w4`,
`LFM2.5-1.2B-Instruct-Autoround-a16w4`, `LFM2.5-1.2B-Thinking-Autoround-a16w4`,
`gemma-4-E2B-it-GPTQ-a16w4`.

## 10. Command-line interface

```bash
python -m app --input text                           # stdin loop; no hardware, no MLA
python -m app --input file --audio samples/test.wav   # WAV through VAD + ASR
python -m app --input microphone                       # default; arecord + VAD + ASR
```

`--audio` is only valid with `--input file`; any other combination is a startup `ValueError`
naming the conflict, not a silently ignored flag. `--config`, `--asr-model`, `--slm-model` apply
uniformly across all three `--input` values, since they configure the ASR/SLM backends, not the
transcript source.

## 11. Reused, adapted, and deliberately not reused


| Existing Studio component                                                                                        | Reused?                                  | Why / how                                                                                                                                                                                          |
| ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Knowledge that `pyneat.ASRModel` / `pyneat.GenAIModel` exist and their call shape                                | Reused (as documentation, not code)      | Learned by reading `core/src/genai/`, not by importing Studio Python                                                                                                                               |
| `whisper_config.json` / `devkit/vlm_config.json` directory convention                                            | Reused (as a fact about model artifacts) | Same convention `platforms/sima/validate.py` checks for; not a shared implementation                                                                                                               |
| Confidence gating idea (`no_speech_prob > 0.6`, `avg_logprob <= -1.0`) from `asr_metadata.analyze_transcription` | Adapted                                  | Re-implemented as ~15 lines in `app/asr/confidence.py` with the same thresholds as sane defaults, configurable; not imported from the Studio so this app never breaks if the Studio's module moves |
| `<think>` / reasoning stripped before use, from the Studio's `_answer_part`                                      | Adapted                                  | `GenerationResult.reasoning` is already separate from `.text` in this API, so the equivalent logic is a one-line "use `.text`, ignore `.reasoning` for structured extraction" — no port needed     |
| `server/main.py`'s SIGTERM -> KeyboardInterrupt -> `finally:` teardown pattern                                   | Adapted                                  | Reused as a pattern (clean shutdown releases the MLA models via the last reference going out of scope), not as code                                                                                |
| `ModelManager` (catalog, eviction, warm-check-with-rollback, ETA learning)                                       | **Not reused**                           | Solves a "many models, chosen at runtime" problem this app doesn't have (Section 6.1)                                                                                                              |
| Flask app, Socket.IO, browser UI, HTTPS                                                                          | **Not reused**                           | No browser client exists; a terminal needs none of this                                                                                                                                            |
| Control API (`:9997`)                                                                                            | **Not reused**                           | No second process to control                                                                                                                                                                       |
| RAG / Milvus                                                                                                     | **Not reused**                           | This is a command-understanding problem, not knowledge retrieval (Section 34 of the original request)                                                                                              |
| Piper TTS                                                                                                        | **Not reused**                           | Output is a structured command, not speech (Section 33)                                                                                                                                            |
| Board camera support                                                                                             | **Not reused**                           | No vision requirement                                                                                                                                                                              |
| Model catalog / Hugging Face hub downloader                                                                      | **Not reused**                           | Models are configured explicitly, not discovered/downloaded at runtime (Section 35)                                                                                                                |




## 12. Deferred to later phases (not guessed at now)

- Actual model load times and first-inference latency on this board (Phase 6/8; the warm-up call
and `GenerationMetrics` already provide the measurement, just not yet exercised).
- Fuzzy/phonetic keyword biasing behavior (`KeywordBiaser` is pass-through until a later phase;
see [docs/component_map.md](component_map.md)).
- Acoustic wake-word detection (current design is transcript-level only, by explicit choice).
- Any benchmark automation across model configurations (the data is capturable; the harness is
out of scope for Phase 1).



## 13. Why this is simpler than Neat GenAI Studio

The Studio needs a browser, so it needs Flask, HTTPS, Socket.IO, and a same-origin proxy. It
hosts arbitrary models chosen at runtime, so it needs a catalog, a Hugging Face downloader, and a
`ModelManager` with eviction, settle delays, warm checks, and ETA learning. It speaks and listens
conversationally, so it needs Piper TTS, a sentence-chunking worker, and a second virtual
environment. It answers open-ended questions, so it needs RAG and a vector database.

This application has one user at a terminal, two models fixed at startup, and one kind of output
(a structured command). Removing the problems above removes essentially all of the Studio's
infrastructure. What remains is roughly a dozen small classes, one linear pipeline function, and
two files that import `pyneat`.