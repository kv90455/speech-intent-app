"""Configuration loading and model-swappability-by-config (docs/design.md Section 9).

Phase 2 added ``default_language`` and the ``intent`` block (which resolver is
primary, whether a mocked SLM fallback is enabled, and the confidence
threshold between them). Phase 3 adds ``audio``/``vad``/``asr``/``models_dir``
-- everything ``--input file`` needs to build a ``FileAudioSource`` ->
``EnergyVAD`` -> ``ASR`` chain. There is still no ``slm`` model-selection
block: no real SLM backend exists until Phase 8. This module itself never
imports ``pyneat`` -- holding config values, even ones that will eventually
select a ``pyneat``-backed component, has no hardware dependency, so it stays
importable (and Phase 2's structural test keeps passing) under plain
``python3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from app.errors import ConfigError
from app.wakeword.detector import DEFAULT_GREETINGS

#: Supported primary and explicitly selected fallback resolvers.
_VALID_PRIMARY = {"rule_based"}
_VALID_FALLBACK = {None, "mock_slm", "sima"}


@dataclass(frozen=True)
class IntentConfig:
    primary: str = "rule_based"
    fallback: Optional[str] = "sima"
    min_confidence: float = 0.8
    slm_model: str = "LFM2.5-1.2B-Instruct-Autoround-a16w4"
    reset_aliases: tuple = ()

    def __post_init__(self) -> None:
        if self.primary not in _VALID_PRIMARY:
            raise ConfigError(
                f"intent.primary: {self.primary!r} is not supported in Phase 2 "
                f"(valid: {sorted(_VALID_PRIMARY)})"
            )
        if self.fallback not in _VALID_FALLBACK:
            raise ConfigError(
                f"intent.fallback: {self.fallback!r} is not supported "
                f"(valid: {sorted(v for v in _VALID_FALLBACK if v is not None)} or null)"
            )
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ConfigError(f"intent.min_confidence must be within [0.0, 1.0], got {self.min_confidence}")
        if (not isinstance(self.slm_model, str) or not self.slm_model.strip()
            or self.slm_model in {".", ".."} or Path(self.slm_model).name != self.slm_model):
            raise ConfigError("intent.slm_model must be a model directory name")
        if not isinstance(self.reset_aliases, (list, tuple)) or any(
            not isinstance(alias, str) or not alias.strip() or "?" in alias for alias in self.reset_aliases
        ):
            raise ConfigError("intent.reset_aliases must be a list of non-empty, non-question strings")


#: docs/data_flow.md Section 1: default chunk size (100 ms @ 16 kHz mono
#: 16-bit = 3200 bytes).
@dataclass(frozen=True)
class AudioConfig:
    chunk_ms: int = 100
    device: str = "default"

    def __post_init__(self) -> None:
        if self.chunk_ms <= 0:
            raise ConfigError(f"audio.chunk_ms must be positive, got {self.chunk_ms}")
        if not self.device or not str(self.device).strip():
            raise ConfigError("audio.device must be a non-empty ALSA/Pulse device name")


#: docs/data_flow.md Section 2: energy-based VAD parameters. Defaults
#: calibrated against samples/sample_en.wav (see app/vad/energy_vad.py).
_VALID_VAD_BACKEND = {"energy"}


@dataclass(frozen=True)
class VadConfig:
    backend: str = "energy"
    energy_threshold: float = 350.0
    padding_ms: int = 200
    trailing_silence_ms: int = 400
    max_segment_ms: int = 8000

    def __post_init__(self) -> None:
        if self.backend not in _VALID_VAD_BACKEND:
            raise ConfigError(f"vad.backend: {self.backend!r} is not supported (valid: {sorted(_VALID_VAD_BACKEND)})")
        if self.energy_threshold < 0:
            raise ConfigError(f"vad.energy_threshold must be >= 0, got {self.energy_threshold}")
        for name, value in (
            ("padding_ms", self.padding_ms),
            ("trailing_silence_ms", self.trailing_silence_ms),
            ("max_segment_ms", self.max_segment_ms),
        ):
            if value <= 0:
                raise ConfigError(f"vad.{name} must be positive, got {value}")
        if self.max_segment_ms < self.trailing_silence_ms:
            raise ConfigError("vad.max_segment_ms must be >= vad.trailing_silence_ms")


#: ``"sima"`` is the real ``WhisperASR``/``pyneat.ASRModel`` backend
#: (docs/design.md Section 6.6). ``"mock"`` is an explicit, opt-in
#: alternative for development/tests without a board -- never a silent
#: fallback: the backend actually used is always exactly what config says.
_VALID_ASR_BACKEND = {"sima", "mock"}


@dataclass(frozen=True)
class AsrConfig:
    backend: str = "sima"
    model: str = "whisper-small-a16w8"
    language: str = "auto"
    no_speech_prob_threshold: float = 0.6
    avg_logprob_threshold: float = -1.0

    def __post_init__(self) -> None:
        if self.backend not in _VALID_ASR_BACKEND:
            raise ConfigError(f"asr.backend: {self.backend!r} is not supported (valid: {sorted(_VALID_ASR_BACKEND)})")
        if not 0.0 <= self.no_speech_prob_threshold <= 1.0:
            raise ConfigError(
                f"asr.no_speech_prob_threshold must be within [0.0, 1.0], got {self.no_speech_prob_threshold}"
            )


#: docs/data_flow.md Section 4/5: the wake phrase and its ``KeywordBiaser`` tolerance.
#: ``fuzzy_enabled=False`` restores exact-prefix-only matching (``PassthroughKeywordBiaser``).
@dataclass(frozen=True)
class WakewordConfig:
    phrase: str = "James"
    fuzzy_enabled: bool = True
    fuzzy_threshold: float = 0.6
    aliases: tuple = ()
    greetings: tuple = DEFAULT_GREETINGS

    def __post_init__(self) -> None:
        if not self.phrase or not self.phrase.strip():
            raise ConfigError("wakeword.phrase must be a non-empty string")
        if not 0.0 <= self.fuzzy_threshold <= 1.0:
            raise ConfigError(f"wakeword.fuzzy_threshold must be within [0.0, 1.0], got {self.fuzzy_threshold}")


#: docs/data_flow.md / ``app/command/horn.py``: alias/fuzzy tolerance for the HORN_ON/HORN_STOP
#: trigger phrases, so a specific, reproducible accent/ASR mis-transcription (e.g. "moot" for
#: "mute") can be fixed by adding it to config rather than editing code.
@dataclass(frozen=True)
class HornConfig:
    on_aliases: tuple = ()
    off_aliases: tuple = ()
    fuzzy_threshold: float = 0.75

    def __post_init__(self) -> None:
        if not 0.0 <= self.fuzzy_threshold <= 1.0:
            raise ConfigError(f"horn.fuzzy_threshold must be within [0.0, 1.0], got {self.fuzzy_threshold}")


@dataclass(frozen=True)
class Config:
    default_language: str = "en"
    intent: IntentConfig = field(default_factory=IntentConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    wakeword: WakewordConfig = field(default_factory=WakewordConfig)
    horn: HornConfig = field(default_factory=HornConfig)
    #: docs/deployment.md Section 3: where Whisper/SLM model directories live
    #: on this board. Not a "model manager" -- just the one path config value
    #: ``platforms/sima/asr_backend.py`` joins with ``asr.model``.
    models_dir: str = "/media/nvme/llima/models"


def _build_intent_config(raw: Dict[str, Any]) -> IntentConfig:
    known_keys = {"primary", "fallback", "min_confidence", "slm_model", "reset_aliases"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"intent: unknown key(s) {sorted(unknown)}")
    return IntentConfig(
        primary=raw.get("primary", "rule_based"),
        fallback=raw.get("fallback", IntentConfig().fallback),
        min_confidence=float(raw.get("min_confidence", 0.8)),
        slm_model=raw.get("slm_model", "LFM2.5-1.2B-Instruct-Autoround-a16w4"),
        reset_aliases=raw.get("reset_aliases", ()),
    )


def _build_audio_config(raw: Dict[str, Any]) -> AudioConfig:
    known_keys = {"chunk_ms", "device"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"audio: unknown key(s) {sorted(unknown)}")
    defaults = AudioConfig()
    return AudioConfig(chunk_ms=int(raw.get("chunk_ms", defaults.chunk_ms)), device=str(raw.get("device", defaults.device)))


def _build_vad_config(raw: Dict[str, Any]) -> VadConfig:
    known_keys = {"backend", "energy_threshold", "padding_ms", "trailing_silence_ms", "max_segment_ms"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"vad: unknown key(s) {sorted(unknown)}")
    defaults = VadConfig()
    return VadConfig(
        backend=raw.get("backend", defaults.backend),
        energy_threshold=float(raw.get("energy_threshold", defaults.energy_threshold)),
        padding_ms=int(raw.get("padding_ms", defaults.padding_ms)),
        trailing_silence_ms=int(raw.get("trailing_silence_ms", defaults.trailing_silence_ms)),
        max_segment_ms=int(raw.get("max_segment_ms", defaults.max_segment_ms)),
    )


def _build_asr_config(raw: Dict[str, Any]) -> AsrConfig:
    known_keys = {"backend", "model", "language", "no_speech_prob_threshold", "avg_logprob_threshold"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"asr: unknown key(s) {sorted(unknown)}")
    defaults = AsrConfig()
    return AsrConfig(
        backend=raw.get("backend", defaults.backend),
        model=raw.get("model", defaults.model),
        language=raw.get("language", defaults.language),
        no_speech_prob_threshold=float(raw.get("no_speech_prob_threshold", defaults.no_speech_prob_threshold)),
        avg_logprob_threshold=float(raw.get("avg_logprob_threshold", defaults.avg_logprob_threshold)),
    )


def _build_wakeword_config(raw: Dict[str, Any]) -> WakewordConfig:
    known_keys = {"phrase", "fuzzy_enabled", "fuzzy_threshold", "aliases", "greetings"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"wakeword: unknown key(s) {sorted(unknown)}")
    defaults = WakewordConfig()
    return WakewordConfig(
        phrase=raw.get("phrase", defaults.phrase),
        fuzzy_enabled=bool(raw.get("fuzzy_enabled", defaults.fuzzy_enabled)),
        fuzzy_threshold=float(raw.get("fuzzy_threshold", defaults.fuzzy_threshold)),
        aliases=tuple(raw.get("aliases", defaults.aliases)),
        greetings=tuple(raw.get("greetings", defaults.greetings)),
    )


def _build_horn_config(raw: Dict[str, Any]) -> HornConfig:
    known_keys = {"on_aliases", "off_aliases", "fuzzy_threshold"}
    unknown = set(raw.keys()) - known_keys
    if unknown:
        raise ConfigError(f"horn: unknown key(s) {sorted(unknown)}")
    defaults = HornConfig()
    return HornConfig(
        on_aliases=tuple(raw.get("on_aliases", defaults.on_aliases)),
        off_aliases=tuple(raw.get("off_aliases", defaults.off_aliases)),
        fuzzy_threshold=float(raw.get("fuzzy_threshold", defaults.fuzzy_threshold)),
    )


def load_config(path: Optional[Path]) -> Config:
    """Load ``Config`` from a YAML file, or defaults if ``path`` is ``None``."""

    if path is None:
        return Config()

    if not path.exists():
        raise ConfigError(f"config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top-level YAML must be a mapping, got {type(raw).__name__}")

    known_top_level = {"default_language", "intent", "audio", "vad", "asr", "wakeword", "horn", "models_dir"}
    unknown_top_level = set(raw.keys()) - known_top_level
    if unknown_top_level:
        raise ConfigError(
            f"{path}: unknown top-level key(s) {sorted(unknown_top_level)} "
            f"(supported: {sorted(known_top_level)})"
        )

    intent_raw = raw.get("intent", {})
    if not isinstance(intent_raw, dict):
        raise ConfigError(f"{path}: 'intent' must be a mapping, got {type(intent_raw).__name__}")

    audio_raw = raw.get("audio", {})
    if not isinstance(audio_raw, dict):
        raise ConfigError(f"{path}: 'audio' must be a mapping, got {type(audio_raw).__name__}")

    vad_raw = raw.get("vad", {})
    if not isinstance(vad_raw, dict):
        raise ConfigError(f"{path}: 'vad' must be a mapping, got {type(vad_raw).__name__}")

    asr_raw = raw.get("asr", {})
    if not isinstance(asr_raw, dict):
        raise ConfigError(f"{path}: 'asr' must be a mapping, got {type(asr_raw).__name__}")

    wakeword_raw = raw.get("wakeword", {})
    if not isinstance(wakeword_raw, dict):
        raise ConfigError(f"{path}: 'wakeword' must be a mapping, got {type(wakeword_raw).__name__}")

    horn_raw = raw.get("horn", {})
    if not isinstance(horn_raw, dict):
        raise ConfigError(f"{path}: 'horn' must be a mapping, got {type(horn_raw).__name__}")

    return Config(
        default_language=raw.get("default_language", "en"),
        intent=_build_intent_config(intent_raw),
        audio=_build_audio_config(audio_raw),
        vad=_build_vad_config(vad_raw),
        asr=_build_asr_config(asr_raw),
        wakeword=_build_wakeword_config(wakeword_raw),
        horn=_build_horn_config(horn_raw),
        models_dir=raw.get("models_dir", "/media/nvme/llima/models"),
    )
