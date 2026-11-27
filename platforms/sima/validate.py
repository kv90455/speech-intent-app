"""Pre-flight model-directory validation, mirroring ``pyneat``'s own check.

docs/design.md Section 6.3: ``pyneat.ASRModel.__init__`` already calls
``inspect_model_directory()`` (``core/src/genai/GenAIInternal.cpp``) and
raises a ``RuntimeError`` on a bad directory -- that C++ check remains the
authority. This module exists purely to turn that exception into a message
naming the specific missing/duplicate file *before* we even try to construct
the real model, and to fail the same way in tests that can't import
``pyneat`` at all. It deliberately does not import ``pyneat`` and has no
hardware dependency, so it is testable under plain ``python3``.

Rules reproduced from ``inspect_model_directory()``:
  - the directory must exist;
  - it must contain a ``devkit/`` subdirectory;
  - it must contain an ``elf_files/`` subdirectory;
  - it must contain **exactly one** of ``devkit/vlm_config.json`` or
    ``devkit/whisper_config.json`` (both present, or neither, is an error);
  - that config file must parse as JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.errors import ModelDirectoryError

WHISPER_CONFIG_NAME = "whisper_config.json"
VLM_CONFIG_NAME = "vlm_config.json"


def validate_asr_model_dir(model_dir: Path) -> None:
    """Raise :class:`app.errors.ModelDirectoryError` if ``model_dir`` is not
    a usable ASR (Whisper) model directory."""

    model_dir = Path(model_dir)

    if not model_dir.is_dir():
        raise ModelDirectoryError(f"{model_dir}: not a directory (is the model installed?)")

    devkit = model_dir / "devkit"
    elf_files = model_dir / "elf_files"
    if not devkit.is_dir():
        raise ModelDirectoryError(f"{model_dir}: missing devkit/ subdirectory")
    if not elf_files.is_dir():
        raise ModelDirectoryError(f"{model_dir}: missing elf_files/ subdirectory")

    whisper_config = devkit / WHISPER_CONFIG_NAME
    vlm_config = devkit / VLM_CONFIG_NAME
    has_whisper = whisper_config.is_file()
    has_vlm = vlm_config.is_file()

    if has_whisper and has_vlm:
        raise ModelDirectoryError(
            f"{model_dir}: both devkit/{WHISPER_CONFIG_NAME} and devkit/{VLM_CONFIG_NAME} "
            "present -- exactly one is required"
        )
    if not has_whisper and not has_vlm:
        raise ModelDirectoryError(
            f"{model_dir.name}: missing devkit/{WHISPER_CONFIG_NAME} -- is this an ASR model?"
        )
    if has_vlm:
        raise ModelDirectoryError(
            f"{model_dir.name}: found devkit/{VLM_CONFIG_NAME}, expected "
            f"devkit/{WHISPER_CONFIG_NAME} -- this is not an ASR model"
        )

    try:
        json.loads(whisper_config.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelDirectoryError(
            f"{model_dir.name}: devkit/{WHISPER_CONFIG_NAME} could not be read as JSON: {exc}"
        ) from exc
