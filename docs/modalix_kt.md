# Speech Intent App — Modalix DevKit setup and knowledge transfer

This guide takes an engineer from a compatible SiMa.ai Modalix DevKit and host
to a running speech-to-command application. It describes the current
`projects/speech-intent-app` checkout, not a separately installed service.
Run the numbered steps in order; the rule-only text test is the fastest first
checkpoint, followed by the real model and microphone tests.

## 1. What runs where

| Environment | Responsibility |
| --- | --- |
| Host computer | Install `sima-cli`, manage the Neat SDK container, network and workspace. |
| Neat SDK container | Shared development workspace and DevKit connection via `dk`; optional model compilation. |
| Modalix DevKit | Run the application, `~/pyneat` Python environment, MLA runtime, model files and microphone capture. |

The foreground Python process reads text, a WAV file, or microphone audio.
Audio passes through voice activity detection (VAD) and Whisper ASR. Text then
passes through wake-word detection, cockpit rules, an optional SLM fallback,
validation, state tracking and JSON output. The app directly uses PyNeat; it
does not require an HTTP model server or expose an application port.

**Safety:** Output and stored statuses are software records, not hardware
feedback or commands to a forklift. They can be stale. The SLM fallback is
experimental. Do not use this app as a safety interlock or directly control
safety-critical functions without independent validation, safeguards and
hardware feedback.

## 2. Prerequisites and version compatibility

Before starting, obtain a powered, network-reachable Modalix DevKit, its IP
address and authorized login, a USB microphone for live audio, and access to
this application's Git repository or an approved source copy. Ensure the board
has sufficient free storage for the models and that the host and board can
reach the required package/model sources. For offline networks, arrange
approved package and model transfer separately.

The host setup guide lists Ubuntu 22.04/24.04, Windows 11 with WSL, or macOS
on Apple Silicon; Git, `curl`, administrator access and Docker or Colima are
needed. Allow approximately 10 GB for the SDK and another 10 GB if installing
the optional Model Compiler, plus model and workspace storage. Consult the
[host requirements](https://developer.sima.ai/software/getting-started/dev-environment/)
for the current details. On Windows run the host commands in WSL, not PowerShell.

On the **DevKit**, check its installed image before selecting the SDK:

```bash
cat /etc/buildinfo
```

The [compatibility reference](https://developer.sima.ai/software/getting-started/compatibility)
lists these combinations; check its current version before installing or upgrading:

| DevKit software | Neat SDK | Neat Library / PyNeat | Model Compiler, if needed |
| --- | --- | --- | --- |
| 2.1.3 | 2.1.3.0 | 0.4.0 | 2.1.3 |
| 2.1.2 | 2.1.2.3 | 0.3.0 | 2.1.2 |

The application backend documents testing against PyNeat 0.4.0; the table
is platform compatibility, not a claim that this application has been tested
on every combination. Prefer a supported 2.1.3 / SDK 2.1.3.0 / PyNeat 0.4.0
stack for this handover, and validate other combinations on the target.
The SDK release channel can advance: `sdk@release-2.1` resolved to 2.1.3.0
in the checked-in compatibility reference, but must not be assumed to remain
pinned. Do not mix it with an incompatible board image; select a compatible
release or follow SiMa's firmware upgrade procedure.

## 3. Install and pair the SDK

On the **host**, install `sima-cli` using the documented installer and then
install the compatible SDK. Review the installer according to your security
policy before executing it:

```bash
curl -fsSL https://artifacts.neat.sima.ai/sima-cli/linux-mac.sh | bash
sima-cli --version
sima-cli neat install sdk@release-2.1
```

Use the last command only after checking that the channel's resolved SDK is
compatible with the board. During setup, pair the DevKit using its IP, choose
the host workspace, create the SDK container on the first install, and accept
the DevKit workspace path or record a custom one. Skip Model Compiler if using
only precompiled models. Respond to credential prompts directly; do not put
passwords or tokens in commands or this document. Setup installs a compatible
Neat Library and PyNeat environment on a paired DevKit.

If pairing was skipped, on the **host** run:

```bash
sima-cli sdk setup --devkit <DEVKIT_IP>
```

Reuse the existing container when prompted. Older releases can require the
[two-step installation](https://developer.sima.ai/software/reference/two-step-sdk-installation/).
If offline installation is required, use the
[offline package procedure](https://developer.sima.ai/software/getting-started/dev-environment/offline-installation/)
for a compatible release; SDK and model packages are separate requirements.

Attach VS Code to the running SDK container with **Dev Containers: Attach to
Running Container**, then open the shared workspace. In the **SDK container**:

```bash
neat
dk status
```

Confirm the SDK and component versions, SSH reachability, sync method and
workspace paths. NFS normally maps the workspace to `/workspace` on the board;
rsync fallback may use `/workspace-rsync` instead. For rsync use `dk sync`
as needed before opening a shell, and use the remote workspace path reported
by `dk status`; do not assume paths are identical. See
[DevKit Sync](https://developer.sima.ai/software/getting-started/dev-environment/devkit-sync/).

## 4. Put the application on the DevKit and check runtime

Place this repository under the configured host workspace. For example, if it
is the `projects/speech-intent-app` folder within the shared workspace and
`dk status` reports rsync, sync it from the **SDK container**:

```bash
dk sync /workspace/projects/speech-intent-app
```

With NFS the shared files are already visible. Open an interactive DevKit shell:

```bash
dk shell
```

In the following **DevKit shell**, replace the path with the actual
remote workspace reported by `dk status` if it differs:

```bash
cd /workspace/projects/speech-intent-app
pwd
~/pyneat/bin/python --version
~/pyneat/bin/python -c 'import pyneat, yaml, numpy; print("Runtime imports OK")'
command -v arecord
systemctl is-active simaai-appcomplex.service
~/pyneat/bin/python -m app --help
```

The application requires Python, PyYAML and NumPy; real ASR/SLM also require
PyNeat, compatible model artifacts and the board's MLA runtime. `arecord` is
needed only for microphone input. The project's previous board had Python
3.11.2 and PyNeat 0.4.0 in `~/pyneat`, with the other Python packages already
installed; do not assume a different board has them. If imports fail, repair
the compatible Neat installation or have an administrator install the missing
dependencies in the intended environment; do not replace the board runtime
with an arbitrary host wheel. Check service failures using the board's normal
administration procedures. `~/pyneat` is on the **DevKit**, not necessarily
the SDK container.

All remaining application commands below run in the **DevKit shell**, from the
application root. Alternatively, copy the checkout to the board using an
approved method and `cd` to that copy. The launcher assumes
`/home/sima/pyneat/bin/activate` by default; set `PYNEAT_ACTIVATE` if your
installation is elsewhere.

## 5. First checkpoint: rule-only text

This test requires PyYAML and NumPy but no PyNeat model, microphone or MLA
inference. Use a separate state file to avoid changing an existing cockpit
record:

```bash
~/pyneat/bin/python -m app --input text --config configs/rule_only.yaml \
  --state-file /tmp/speech-intent-kt-status.json
```

After the `System ready` message, type each line and press Enter:

```text
James front light on
James what is the status
```

Expect JSON with a valid front-light command, followed by a status snapshot
showing the front light `on`. The app creates a session log and prints its
path at startup. Exit with Ctrl+C or EOF. If an old test state exists, the
initial snapshot can differ; choose a fresh state path for an isolated test.
Rule-only disables the SLM, not Whisper: file and microphone input still use
real ASR by default. This checkpoint does **not** validate the accelerator.

## 6. Install the precompiled models

The explicit English default configuration uses the following DevKit-local
model directories:

| Purpose | Directory under `/media/nvme/llima/models` | Used by |
| --- | --- | --- |
| ASR | `whisper-small-a16w8` | File and microphone inputs |
| SLM | `LFM2.5-1.2B-Instruct-Autoround-a16w4` | Default fallback, including text input |

On the **DevKit**, use the installed LLiMa CLI to obtain the exact precompiled
models, if the model service and your permissions allow it:

```bash
command -v llima
llima pull whisper-small-a16w8
llima pull LFM2.5-1.2B-Instruct-Autoround-a16w4
```

The SLM is identified by the project as the precompiled
[SiMa.ai model](https://huggingface.co/simaai/LFM2.5-1.2B-Instruct-Autoround-a16w4).
If a pull is unavailable or access is restricted, obtain the exact compatible
precompiled DevKit artifacts through your approved SiMa.ai channel and place
them under the configured root. Do not substitute a similarly named model or
raw Hugging Face weights without verifying compatibility. Record the model
revision and source. `sima-cli modelzoo` is for non-GenAI artifacts; these
ASR and SLM models use LLiMa's GenAI model workflow.

Check storage and paths on the **DevKit**:

```bash
df -h /media/nvme
du -sh /media/nvme/llima/models/whisper-small-a16w8 \
  /media/nvme/llima/models/LFM2.5-1.2B-Instruct-Autoround-a16w4
ls /media/nvme/llima/models/whisper-small-a16w8/devkit/whisper_config.json
ls /media/nvme/llima/models/whisper-small-a16w8/elf_files
ls /media/nvme/llima/models/LFM2.5-1.2B-Instruct-Autoround-a16w4/devkit/vlm_config.json
ls /media/nvme/llima/models/LFM2.5-1.2B-Instruct-Autoround-a16w4/elf_files
```

The ASR validator requires `devkit/`, `elf_files/`, and a readable JSON
`whisper_config.json`, with no conflicting `vlm_config.json`; PyNeat performs
its own model checks. A text model requires its matching deployed layout and
must accept text. Presence of files alone does not establish runtime or model
compatibility. If using a different root, set `models_dir` in a copied YAML
configuration and keep the model directory names consistent with that config.
Measure available board RAM and both models' actual runtime memory usage;
on-disk size is not a guarantee of co-residency.

**Model Compiler is optional here:** it is needed only to quantize or compile
models yourself, not to run suitable precompiled packages. If required, use
the matching version and architecture from the
[Model Compiler installation guide](https://developer.sima.ai/software/getting-started/dev-environment/install-model-compiler/).
For example, SDK 2.1.3.0 on an x86-64 SDK container uses
`sima-cli neat install model-compiler/amd64@v2.1.3`, followed by
`activate-model-compiler`. Model compilation and Whisper preparation are
separate workflows; do not assume a generic LLM compilation recipe produces a
compatible Whisper package.

## 7. Run with real models

Always pass the intended config explicitly. Without `--config`, the app uses
Python dataclass defaults rather than reading `configs/default.yaml`; for
example, the built-in ASR language defaults to `auto` rather than `en`.

### Text plus SLM

```bash
~/pyneat/bin/python -m app --input text --config configs/default.yaml \
  --state-file /tmp/speech-intent-kt-status.json --debug-level 3
```

Startup loads and warms the SLM, then prints `System ready -- input=text`.
Try `James front light on` and `James what is the status`. These are rule
matches, so they prove SLM startup but **not** fallback inference. To exercise
fallback, try `James it's too dark` and inspect debug output for SLM activity;
the result may be ignored if the model or grounding check rejects it. For a
larger, direct SLM check, run `~/pyneat/bin/python -m scripts.evaluate_slm`;
its exit status is nonzero if evaluation cases fail. It does not test ASR.

### WAV file plus ASR

```bash
~/pyneat/bin/python -m app --input file --audio samples/sample_en.wav \
  --config configs/default.yaml --state-file /tmp/speech-intent-kt-status.json \
  --show-timing --debug-level 3
```

WAV input must be mono, 16 kHz, 16-bit PCM. The app validates it rather than
resampling. Observe the ASR transcript and any emitted JSON; a sample without
an accepted wake-word cockpit command may produce no command, which is not by
itself an ASR failure. For reproducible end-to-end acceptance, use a conforming
recording of `James front light on`, and verify both transcript and status.
`configs/with_mock_asr.yaml` tests plumbing only: its mock returns an empty
transcript and cannot validate Whisper.

### Live microphone

```bash
arecord -l
bash scripts/launch_microphone.sh
```

The launcher activates the board environment, detects the first ALSA capture
device as `plughw:<card>,<device>`, and starts the English configuration with
timing enabled. It defaults to debug level **1**. Say `James front light on`;
check for a valid JSON command and the `front_light` status. Stop with Ctrl+C.
For a specific card/device or more diagnostics, for example:

```bash
MIC_DEVICE=plughw:0,0 DEBUG_LEVEL=3 bash scripts/launch_microphone.sh \
  --state-file /tmp/speech-intent-kt-status.json
```

Use the actual card/device from `arecord -l`; `plughw` permits ALSA format
conversion. Ensure the user can access the capture device and no other process
owns it. For German run `bash scripts/launch_microphone_de.sh` and say, for
example, `Hallo James, Frontlicht an`. It uses `configs/default_de.yaml` and
the same default state and log locations as the English launcher.

## 8. Configuration, logs and operations

* `configs/default.yaml`: English Whisper, cockpit rules, SiMa SLM fallback,
  `James` wake word, and default model root. `configs/default_de.yaml` sets
  German ASR/SLM behavior. See [README](../README.md) for aliases and caveats.
* Set `intent.slm_model`, `asr.model`, `models_dir`, `audio.device` and
  VAD/ASR thresholds in a copied config as appropriate. The CLI provides
  `--asr-model`, but this checkout does **not** provide `--slm-model`; change
  `intent.slm_model` in YAML instead. Changes and alternate model choices must
  be validated. See `python -m app --help` for supported options.
* Session JSONL logs default to the project `logs/` directory; `--log-dir`
  overrides it. Logs can contain transcripts and are retained until removed;
  protect and manage them according to data policy. A log write failure stops
  the app.
* Cockpit state defaults to `$XDG_STATE_HOME/speech-intent-app/cockpit-status.json`,
  or `~/.local/state/speech-intent-app/cockpit-status.json` if unset. Use
  `--state-file` for each forklift and do not share one file between concurrent
  instances. State is not a hardware-confirmed status.
* `--show-timing` reports processing components, not complete speech-to-output
  latency. Benchmark real audio, rejection rates, workload and safety behavior
  on the target. Model load/warm-up may take much longer than warm inference.
* From the application root, `~/pyneat/bin/python -m unittest discover -s tests`
  runs the unit suite; it is not a replacement for the real-device checks above.

## 9. Troubleshooting

| Symptom | Check / action |
| --- | --- |
| SDK install or pairing fails | Check board version, compatibility, connectivity, credentials and firewall; run `dk status` in the SDK. With rsync, check the remote path and sync the project. |
| `No module named yaml`, `numpy` or `pyneat` | Confirm the command is running on the DevKit with `~/pyneat/bin/python`; inspect the compatible runtime and missing dependencies. Rule-only text does not need PyNeat. |
| SLM fails at startup even in text mode | Default fallback is `sima`; check its exact model path, PyNeat and MLA service. Use `configs/rule_only.yaml` only for a rule-only diagnostic. |
| ASR model directory error | Check `models_dir`, `asr.model`, both required directories and the Whisper JSON. Check the file is a valid, complete DevKit model package. |
| `arecord` missing, no device, permission denied or device busy | Check `command -v arecord`, `arecord -l`, user permissions, USB connection and other capture processes. Override with `MIC_DEVICE=plughw:<card>,<device>`. |
| Text works, audio does not | Check audio device and WAV format, then inspect debug level 3 for VAD and ASR transcripts. Check gain and thresholds before changing settings. |
| Transcript appears but no JSON | Check wake word, language, supported cockpit phrases and ASR rejection. An unsupported or ungrounded SLM result can be deliberately ignored. |
| State or log errors | Check the selected file/directory permissions and free space. Invalid state fails explicitly; choose a new state file only if losing the old state is acceptable. |

## 10. Handover acceptance checklist

- [ ] Verify runtime imports, MLA service and the rule-only text checkpoint.
- [ ] Verify default SLM startup and fallback, then real Whisper using a known
      conforming WAV and live microphone, including a recognized cockpit command.
- [ ] Verify log/state locations and access controls; agree on retention and
      independent hardware/safety validation before any operational use.

Further reading: [application README](../README.md),
[component map](component_map.md), [data flow](data_flow.md),
[intent schema](intent_schema.md), and the
[Neat installation guide](https://developer.sima.ai/software/getting-started/dev-environment/install-the-environment/).
The older [deployment notes](deployment.md) describe one previously provisioned
board; where defaults or CLI flags differ, use this guide and the current code.