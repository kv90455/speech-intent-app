# Deployment — Running on the Modalix DevKit

This application has no server to start and no port to open. "Deploying" it is: activate one
existing virtual environment, point it at model directories that already exist on the board, and
run one command. There is nothing to install.

## 1. Prerequisites (all already satisfied on this board)

| Requirement | Status on this DevKit |
|---|---|
| `~/pyneat` virtual environment (Python 3.11.2) with `pyneat` 0.4.0 installed | Present |
| `PyYAML`, `numpy` in that same venv | Present |
| `arecord` (ALSA utilities) | Present |
| `simaai-appcomplex.service` (MLA runtime) | Running as a system service |
| Model artifacts under `/media/nvme/llima/models/` | Present (Section 3) |

No `pip install` step exists in this application's setup. Verified by introspecting
`~/pyneat/bin/python`: the venv already contains everything imported anywhere in this app's
design (`pyneat`, `yaml`, `numpy`; everything else used is Python stdlib —
`wave`, `subprocess`, `dataclasses`, `argparse`, `json`, `unittest`, `logging`). This is worth
stating plainly because it is a deliberate design outcome (`docs/design.md` §13), not an
oversight — one fewer moving part than the Studio's multi-venv setup
(`apps/examples/genai/neat-genai-studio/ARCHITECTURE.md` §7).

## 2. Running

```bash
cd speech-intent-app
~/pyneat/bin/python -m app --input microphone
~/pyneat/bin/python -m app --input text
~/pyneat/bin/python -m app --input file --audio samples/move_to_kitchen.wav
```

No flags beyond `--input`/`--audio`/`--config`/`--asr-model`/`--slm-model`
(`docs/design.md` §10) are required for a first run; defaults come from `configs/default.yaml`.
`Ctrl+C` exits cleanly — the `finally:` block releases the `ASRModel`/`GenAIModel` references
(the pattern adapted from the Studio's `server/main.py` teardown, `docs/design.md` §11) and
terminates the `arecord` subprocess if one is running.

## 3. Model directory layout

Models are read from `models_dir` in config (default `/media/nvme/llima/models`). Each model is
a subdirectory matching the shape `inspect_model_directory()` requires
(`docs/design.md` §6.3):

```text
/media/nvme/llima/models/
  whisper-small-a16w8/
    devkit/
      whisper_config.json
    elf_files/
      ...
  LFM2.5-350M-a16w4/
    devkit/
      vlm_config.json
    elf_files/
      ...
```

`platforms/sima/validate.py` checks this shape before construction and raises a clear error
naming the exact missing/duplicate file if it does not match — see
`docs/design.md` §6.3 for the precise rule (`devkit/` and `elf_files/` both required; exactly one
of `whisper_config.json` or `vlm_config.json`, never both, never neither).

Models present on this board today (from `/media/nvme/llima/models/` inspection):

| Model | Kind | Approx. size |
|---|---|---|
| `whisper-small-a16w8` | ASR | 1.1 GB |
| `LFM2.5-350M-a16w4` | SLM (chat) | 805 MB |
| `LFM2.5-1.2B-Instruct-Autoround-a16w4` | SLM (chat) | larger — see below |
| `LFM2.5-1.2B-Thinking-Autoround-a16w4` | SLM (chat, reasoning) | larger — see below |
| `gemma-4-E2B-it-GPTQ-a16w4` | SLM (chat/VLM) | 6.5 GB |

Exact sizes for the two `LFM2.5-1.2B-*` variants were not captured during Phase 1 research and
should be read directly with `du -sh` before relying on them for a memory budget; treat the table
as a starting point, not a final measurement.

## 4. Memory budget and co-residency

Board RAM: 11 GiB total. Default configuration (`whisper-small-a16w8` + `LFM2.5-350M-a16w4`) is
~1.9 GB of model weight for the two resident models — comfortable headroom. Co-residency itself
is not a memory guess; it is confirmed by source inspection that both models share one MLA
connection (`docs/design.md` §6.4). The number to watch, if a larger SLM is selected via
`--slm-model gemma-4-E2B-it-GPTQ-a16w4`, is total resident memory versus the 11 GiB ceiling —
this is a "measure it" item for Phase 6/8 (`docs/design.md` §12), not a documented limit today.

## 5. Startup sequence and what to expect in logs

```text
[CONFIG] loaded configs/default.yaml
[MODEL] ASR: whisper-small-a16w8  loading...
[MODEL] ASR: whisper-small-a16w8  ready (12.4s)
[MODEL] SLM: LFM2.5-350M-a16w4    loading...
[MODEL] SLM: LFM2.5-350M-a16w4    ready (4.1s)
[INPUT] microphone (arecord, 16kHz mono)
[PIPELINE] ready — listening for "James ..."
```

The two `[MODEL] ... ready` lines are the warm-up inference calls described in
`docs/design.md` §6.2 — a load failure is reported here, before any audio is processed, not on
the first real utterance. Exact timings shown above are illustrative; actual load times are a
Phase 6/8 measurement (`docs/design.md` §12), not a documented guarantee.

## 6. Audio capture requirements (`--input microphone`)

- ALSA capture device must exist; on this board, verified as card 0.
- The invoking user must have permission to read the capture device (typically the `audio`
  group, already the case for the default user on this board).
- `MicrophoneAudioSource` invokes `arecord -f S16_LE -r 16000 -c 1` (device from config, default
  the system default) and reads its stdout as a byte stream — no separate daemon, no persistent
  recording file.

`--input file` and `--input text` have no audio-hardware requirements at all and are the
recommended way to validate a fresh checkout or a new model before touching the microphone path.

## 7. No ports, no processes to manage

Unlike the Studio (`ARCHITECTURE.md` §2's four network hops: browser -> Flask :5001 -> model
server HTTP -> MLA), this application opens zero network ports. There is nothing to reach over
`SIMAAI_IP_ADDR`, no `:9997` control API, no `:5000` model-server port, and no reverse proxy.
"Deployment" is running one foreground process on the board itself (or over SSH with a TTY);
there is no separate client machine in this application's design at all.

## 8. Switching models

```bash
~/pyneat/bin/python -m app --asr-model whisper-small-a16w8
~/pyneat/bin/python -m app --slm-model LFM2.5-1.2B-Instruct-Autoround-a16w4
~/pyneat/bin/python -m app --config configs/gemma.yaml
```

Each invocation is a fresh process; there is no in-process model switch (`docs/design.md` §9,
by design — no dynamic catalog in the initial implementation). Comparing two SLMs is: run once
with `--slm-model A --input file --audio samples/regression_set.wav`, inspect the
`JsonlCommandSink` log, repeat with `--slm-model B`, diff the logs.

## 9. Troubleshooting

| Symptom | Likely cause | Where to look |
|---|---|---|
| `ModelDirectoryError: ... missing devkit/whisper_config.json` | Wrong model passed as `--asr-model` (it is a chat model, not ASR) or model directory incomplete | `platforms/sima/validate.py` output names the exact file; cross-check against §3 |
| `ModelDirectoryError: ... both whisper_config.json and vlm_config.json present` | Corrupted/merged model directory | Re-check the specific `devkit/` folder on `/media/nvme/llima/models/` |
| `AudioSourceError: arecord: command not found` | Running outside the board / ALSA not installed | Confirm on-board execution; this app assumes ALSA is present, matching Prerequisites |
| `AudioSourceError: no such device` | Wrong/missing capture device | Check `arecord -l`; configure the device name in config if not default |
| Pipeline logs `[ASR] ignored (no_speech)` for real speech | Mic gain too low / VAD or confidence thresholds too strict | Adjust `vad.*` / ASR confidence thresholds in config; not a code bug |
| `[SLM] error` on every ambiguous phrase | MLA/runtime failure, not a JSON-format issue (those produce `INVALID_INTENT`/`INVALID_PARAMETERS`, not `SLM_ERROR`) | Check board MLA/service health independently of this app; this app does not manage that service (`docs/design.md` §6.5) |
| Everything works with `--input text` but not `--input microphone` | Narrows the problem to the audio path specifically (VAD/ASR/hardware), not intent resolution | Confirms the value of text mode as a diagnostic tool, per `docs/design.md` §5 |

## 10. What this document intentionally does not cover

Board provisioning, flashing, driver installation, and the MLA runtime service's own setup are
out of scope — this application assumes a working Modalix DevKit with a functioning
`simaai-appcomplex.service` and populated model directory, the same baseline the Studio assumes
(`apps/examples/genai/neat-genai-studio/ARCHITECTURE.md`). Nothing here duplicates or contradicts
that document.
