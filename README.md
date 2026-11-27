# Speech Intent App

This project runs a speech-to-command pipeline from either:

- text input (`--input text`)
- a WAV file (`--input file --audio ...`)
- a live microphone (`--input microphone --device ...`)

The launch mode is selected by the CLI arguments passed to `python -m app`.

For host SDK installation, Modalix DevKit setup, model preparation, and an
engineer handover checklist, see the [Modalix setup and KT guide](docs/modalix_kt.md).

## Requirements

- Python 3
- `PyYAML`
- `numpy`
- `arecord` for live microphone capture
- `pyneat` and the deployed SiMa SLM for the default configuration
- Optional: a deployed Whisper model for the SiMa ASR backend

## Default usage

### 1) Text mode

Use this to validate commands without audio hardware. The default configuration still
requires the deployed SiMa SLM and `pyneat`:

```bash
cd /home/sima/Documents/projects/speech-intent-app
python3 -m app --input text
```

Then type commands prefixed with the wake word `James`, such as:

```text
James front light on
James interior light off
```

### Forklift cockpit status

The English forklift phrases in `Speech_Commands.txt` use the configured wake word, for
example `James front light on`, `James high beam`, `James change interior light`,
`James honk`, and `James horn off`. The emitted command includes a `statuses` snapshot
of the front light, interior light, and horn. They start `off`; the front light can also be
`full`. The rules also accept `full beam`. Unmatched paraphrases such as
`turn off the cabin lights` and `turn off the interior lights` are sent to the SLM;
the actual model must classify them successfully before any command is emitted.

`James synchronize front light, off` records an externally reported state without issuing
a switching command. `James synchronize front light` or `James status synchronization`
retrieves the recorded snapshot without changing it. `James what is the status`,
`James report me the status`, `James wie ist der Status`, and `James wie sieht's aus`
also retrieve all three recorded statuses; `wie sieht's aus` is interpreted as a status
query in this app. These phrases are recognized by rules without invoking the SLM.
`James reset`, `James restart`, and
`James reboot` reset all three recorded statuses to `off`.

The app loads the last saved record at startup and saves changes immediately, including
reported synchronization states and resets. The default file is
`$XDG_STATE_HOME/speech-intent-app/cockpit-status.json`, or
`~/.local/state/speech-intent-app/cockpit-status.json` when `XDG_STATE_HOME` is unset.
Use `--state-file PATH` to select a different file. If no file exists, all states start
`off`. If a saved file is invalid or cannot be read or written, the app reports an error
instead of silently replacing it with defaults. Use a separate state file per forklift;
multiple running instances must not share the same file.

This is the last recorded state, not hardware control or a hardware-confirmed status.
It may be stale after a restart. Do not use it as a safety interlock.

### Experimental bilingual SLM fallback

The cockpit app accepts joined ASR forms such as `frontlight on` and the documented
German phrases using deterministic rules. The default configuration sends unmatched
wake-word utterances to an experimental semantic fallback and ignores unsupported results.
It selects
SiMa's precompiled [LFM2.5-1.2B-Instruct-Autoround-a16w4](https://huggingface.co/simaai/LFM2.5-1.2B-Instruct-Autoround-a16w4)
under `models_dir` and requires the Neat `pyneat` runtime. Set `asr.language` to `en` or
`de`; if it is `auto`, `default_language` selects the classifier language. Startup fails
explicitly if the selected runtime or model is unavailable. Use
[configs/rule_only.yaml](configs/rule_only.yaml) for offline rule-only operation; semantic
requests such as `it's too dark` will be ignored in that mode.

The microphone launcher uses the default configuration, including SLM fallback. The
minimal [configs/with_sima_slm.yaml](configs/with_sima_slm.yaml) configuration can also be
selected explicitly:

```bash
python -m app --input text --config configs/with_sima_slm.yaml
bash scripts/launch_microphone.sh --config configs/with_sima_slm.yaml
```

The fallback receives wake-word-prefixed text that the cockpit rules cannot resolve; it
emits only allowlisted cockpit commands, and a conservative word-evidence check rejects
unsupported, contradictory, negated, or ungrounded outputs. This check is not a guarantee of
correct interpretation. For light actions, a focused prompt supports English and German
paraphrases, but a separate check still requires recognizable evidence of the device and
action, and rejects ambiguous, multi-action, and negated requests. Unseen synonyms may still
be ignored; the SLM does not guarantee recognition of every future paraphrase. Unknown results and model errors are ignored without changing
status. Model and rule confidence values are fixed heuristics, not calibrated probabilities.
The SLM can also interpret global status requests such as `give me the status` and global
reset requests such as `reset everything`. Status queries do not switch or overwrite state;
a global reset sets all three recorded states to `off`. Ambiguous or device-specific reset
requests are not treated as global resets.
With this fallback enabled, darkness or poor-visibility requests increase the recorded
front-light level one step (`off` → `on` → `full`); brightness or blinding-light requests
decrease it (`full` → `on` → `off`). Repeated requests at either end stay at that level.
The phrases `it's too bright`, `it's too bright outside`, and `it's bright outside`
(also `it is ...`) turn the front light off directly from any level; other brightness
complaints retain the step-down behavior.
`isn't it too dark here?` is treated as a request to increase the front-light level.
Requests mentioning the cabin instead turn its interior light on for darkness or off for
brightness, without changing the front light. The SLM must classify the request successfully;
unsupported or ambiguous variations are ignored. These transitions use the last recorded
state, which may not match the actual lights.
The system must not directly control safety-critical forklift functions without independent
validation, appropriate safeguards, and hardware feedback.

On the connected DevKit, a small initial sample of the 1.2B model took approximately
54–100 ms per warm inference, excluding ASR; this is not a worst-case guarantee, and
some German synchronization paraphrases were not classified correctly. Runtime logs warn
if a call exceeds 150 ms. The SLM is warmed at startup; model loading or eviction can still
cause multi-second calls. Benchmark end-to-end latency and classification accuracy on the
target under realistic audio and workload before enabling it in production.

To evaluate a fixed English/German paraphrase and negative-control sample directly against
the deployed SLM on the DevKit, run `python -m scripts.evaluate_slm` from the project
directory in the Neat environment. It prints the model output, accepted intent, rejection
reason, timing, and a summary; exit status is nonzero if any case fails. This bypasses
the rule parser and does not change saved cockpit status. The sample is not a guarantee
for unseen phrases, live ASR, or safety-critical operation.

For ASR, the app sends an in-memory float32 PCM tensor to Neat rather than writing a
temporary WAV. In a small warmed DevKit comparison, three English samples improved from
approximately 229–240 ms to 190–206 ms median transcription time; one German sample
improved from 264 ms to 230 ms. Transcripts and confidence classifications matched for
those samples. This is not a guarantee for other recordings or runtime loads. The app
still synchronously persists changed cockpit statuses; repeated commands that do not change
an already-saved status skip the redundant write.

### 2) File mode

Use an existing WAV file that is already in the supported format:

- 16 kHz
- mono
- 16-bit PCM

Example:

```bash
cd /home/sima/Documents/projects/speech-intent-app
python3 -m app --input file --audio samples/move_to_kitchen.wav
```

The app validates the WAV format before processing. If the file is not in the required format, it exits with a clear error rather than trying to silently resample it.

### 3) Live microphone mode

Use a live ALSA/Pulse capture device. The device can be passed as a CLI argument or set in config.

```bash
cd /home/sima/Documents/projects/speech-intent-app
python3 -m app --input microphone --device hw:0,0
```

### Debug verbosity

You can control how much logging is printed with `--debug-level`:

- `1` = only high-confidence results
- `2` = high-confidence results and unsupported inputs
- `3` = everything currently printed

Examples:

```bash
python3 -m app --input text --debug-level 1
python3 -m app --input text --debug-level 2
python3 -m app --input microphone --device hw:0,0 --debug-level 3
```

Or with the system default device:

```bash
cd /home/sima/Documents/projects/speech-intent-app
python3 -m app --input microphone --device default
```

### Easy Launch

To activate the Neat Python environment, detect the first ALSA capture device,
and start the app with debug level 1, run this on the DevKit from the project
directory:

```bash
bash scripts/launch_microphone.sh
```

The launcher uses ALSA's `plughw` device form to adapt the microphone to the
app's mono 16 kHz input format. Set `MIC_DEVICE` to override auto-detection.

### German commands

For German speech, launch the separate German microphone script from the project directory:

```bash
bash scripts/launch_microphone_de.sh
```

It uses [configs/default_de.yaml](configs/default_de.yaml), which sets both the Whisper
transcription language and the SLM language to `de`. The wake word remains `James`, with
`Hey` or `Hallo` accepted as greetings. For example, say `Hallo James, Frontlicht an`,
`Hey James, Fernlicht`, `Hey James, Innenlicht aus`, or `Hey James, Hupe aus`.
See [Speech_Commands.txt](Speech_Commands.txt) for the documented German commands and
status synchronization phrases. The English launcher and configuration remain unchanged.
German mode recognizes the observed Whisper spellings `innen Licht` for `Innenlicht`,
`Hupen aus` and `Hooper aus` for `Hupe aus`, and the exact alias `Hooper` for `Hupe`. Because `Hooper`
can also be a name, remove it from `horn.on_aliases` in the German configuration if it
causes false activations.
German mode also treats the exact transcript `Neustadt` as the reset command `Neustart`.
Because Neustadt is also a place name, remove it from `intent.reset_aliases` in the German
configuration if that ambiguity is not acceptable. The alias resets all recorded statuses.
Both launchers share the same default cockpit status and logs; `--state-file` and
`--log-dir` can select alternatives. The German launcher accepts the same arguments and
`MIC_DEVICE`, `DEBUG_LEVEL`, and `PYNEAT_ACTIVATE` environment overrides as the English one.
Changing language does not reset the stored status. SLM fallback remains experimental and
requires the deployed SiMa model and Neat runtime.

The microphone launcher enables `--show-timing` by default. Add the flag
when running the app directly to include timing in each printed command:

- `vad_processing_ms`: total time spent in VAD processing calls since the
  previous segment, including any silence processed while waiting for speech;
  excludes time waiting for audio. It is not the duration of the speech segment.
- `transcription_time_ms`: wall-clock time for the ASR transcribe call, including
  PCM tensor preparation, model inference, and result processing. It excludes warm-up.
- `transcription`: the original ASR text, before keyword correction.
- `parsing_time_ms`: time from before keyword biasing and wake-word detection
  through command extraction; excludes audio capture, VAD, ASR, and output.
- `total_time_ms`: sum of `vad_processing_ms`, `transcription_time_ms`, and
  `parsing_time_ms`, calculated before rounding. It is `"NA"` when any component is
  unavailable, including text input or runs without `--show-timing`. SLM time is already
  included in parsing and is not added again. This is processing time, not end-to-end
  latency: it excludes audio capture/waiting, spoken duration, trailing-silence delay,
  and output; VAD processing may include silence since the previous segment.

VAD and transcription fields are only present for audio input. Timings are
printed for commands that pass the existing output filters, not ignored segments.

Each emitted command also includes `slm_time_ms`: elapsed wall time for the fallback
resolver, including model inference and response handling, or `"NA"` if no SLM was called.
This field is shown even without `--show-timing`. If an SLM result is ignored, its elapsed
time is logged without emitting a command.

Command output is ordered as intent, parameters, action, statuses, transcription,
validity, source, and available timing fields. The device is shown once in `parameters`;
`action` is a display summary, and the validated `parameters` remain unchanged. For example, the horn's existing device value
is `speaker`; the actual cockpit record is `statuses.horn`. `SET_VALUE` displays action
`set_value` and keeps the selected value in `parameters`.

Each app launch creates a separate JSON Lines log in the project directory's `logs/` folder,
regardless of the current working directory. The path is printed on startup. Use `--log-dir` to choose another
directory. The log records launch details, emitted commands, and transcripts sent to the
SLM that were ignored, including their reason and SLM time. Ignored SLM requests are also
printed at debug level 1. For the cockpit classifier, ignored records include the model's
output label (up to 256 characters) and whether it was unknown or failed grounding. Log
files can contain spoken or typed text; they are created with
owner-only permissions and remain on disk until removed. Store them appropriately. Failure
to create or write a log stops the app rather than silently dropping records.

If you prefer config-based setup, set this in your YAML file:

```yaml
audio:
  chunk_ms: 100
  device: hw:0,0
```

Then run:

```bash
python3 -m app --input microphone
```

## Detect the microphone device

To check which ALSA capture devices are available:

```bash
arecord -l
```

You should see entries like:

```text
card 0: WEBCAM [C270 HD WEBCAM], device 0: USB Audio [USB Audio]
```

That means the webcam microphone is available as:

```bash
hw:0,0
```

## Quick device test

Confirm the mic is recording correctly:

```bash
arecord -D hw:0,0 -f S16_LE -r 16000 -c 1 -d 5 /tmp/webcam_test.wav
aplay /tmp/webcam_test.wav
```

If the recording plays back, the device is working.

## Config examples

### Default config

```yaml
default_language: en

intent:
  primary: rule_based
  fallback: sima
  min_confidence: 0.8
  slm_model: LFM2.5-1.2B-Instruct-Autoround-a16w4

audio:
  chunk_ms: 100
  device: default

vad:
  backend: energy
  energy_threshold: 350.0
  padding_ms: 200
  trailing_silence_ms: 400
  max_segment_ms: 8000

asr:
  backend: sima
  model: whisper-small-a16w8
  language: auto
  no_speech_prob_threshold: 0.6
  avg_logprob_threshold: -1.0
```

### Mock ASR config for development without the real board

```bash
python3 -m app --input file --audio samples/move_to_kitchen.wav --config configs/with_mock_asr.yaml
```

## Wake word not detected? ("James" boosting and debugging)

The wake word must be the first word(s) of the transcript. If the ASR mishears "James" (e.g. as
"jams", "aims", "James'"), the pipeline silently ignores the utterance -- by design, this is
treated as a routine "no wake word" outcome, not an error.

### 1) See what the ASR actually heard

Run with `--debug-level 3` and look for the `[ASR]`/`[COMMAND]` lines:

```bash
python3 -m app --input microphone --device hw:0,0 --debug-level 3
```

```text
[ASR] "jams move to the kitchen"
[KEYWORD] corrected 'jams' -> 'James' (similarity 0.89)
[COMMAND] supported
```

If you only see `[COMMAND] ignored (wake word not detected)` with no `[ASR]` line above it
showing the mis-transcription, first confirm the mic itself is capturing correctly (see "Quick
device test" below) and that VAD is actually closing an utterance (`vad.energy_threshold` too
high will drop quiet speech entirely, producing no transcript at all).

### 2) Fuzzy keyword boosting

`configs/default.yaml` enables fuzzy wake-word correction by default: a mis-transcribed leading
word close enough to the configured `wakeword.phrase` (edit-distance similarity, default
threshold `0.6`) is rewritten to the canonical wake word before wake-word matching runs. Tune it
per-config:

```yaml
wakeword:
  phrase: James
  fuzzy_enabled: true   # false requires an exact "James" match only
  fuzzy_threshold: 0.6  # lower = more permissive, higher = stricter
  aliases:               # known, consistent mis-transcriptions -- always corrected
    - jams
    - aims
```

Lowering `fuzzy_threshold` (e.g. to `0.5`) accepts looser matches but risks false positives on
unrelated leading words; raising it (e.g. to `0.8`) requires a closer match. `aliases` are matched
exactly (case-insensitive) regardless of the threshold, so add any mis-hearing you see repeatedly
in the logs.

A leading greeting ("Hey James", "OK James", "Hi James") is also recognized automatically -- the
greeting itself is matched exactly (`wakeword.greetings`, default `[hey, ok, okay, hi]`), never
fuzzily, and is never rewritten by the biaser; only the word(s) after it are candidates for
correction. A trailing comma/colon right after the wake word ("James, stop") is tolerated too.

## "James horn on" / "James mute" not recognized

Same root cause as the wake word: `HORN_ON`/`HORN_STOP` are matched against fixed phrases
("horn on", "make some noise", "mute", "horn off"), and an accent/ASR combination can
consistently mis-transcribe them. Debug the same way -- `--debug-level 3` and look at the
`[ASR]`/`[COMMAND]` lines to see exactly what text reached the recognizer.

Unlike the wake word, the default fuzzy tolerance here is intentionally tighter (`0.75`, vs
`0.6` for the wake word): "mute" and "horn on" are short, and a looser ratio starts colliding
with unrelated commands. If you consistently hear "moot" for "mute" (for example), add it as an
exact alias in config -- aliases are not subject to the fuzzy threshold at all:

```yaml
horn:
  on_aliases:
    - corn on
  off_aliases:
    - moot
  fuzzy_threshold: 0.75
```

## Notes

- `--input text` is the easiest no-hardware mode for validation.
- `--input file` is for a pre-recorded WAV file.
- `--input microphone` uses ALSA capture and therefore requires a working audio device and permission to open it.
- The microphone path is selected only when `--input microphone` is passed; the file and live audio code paths are otherwise separate.
