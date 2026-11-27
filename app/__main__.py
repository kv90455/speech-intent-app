"""Entry point: ``python -m app --input {text,file,microphone} [--config PATH]``.

This is the ``main.py`` referenced throughout docs/ -- named ``__main__.py``
and placed inside the ``app`` package specifically so ``python -m app`` works
(docs/design.md Section 2/10).

Phase 2 implemented ``--input text``. Phase 3 adds ``--input file``, wiring
``FileAudioSource -> EnergyVAD -> ASR -> Transcript``
(``app/input/audio_source.py``) into the same downstream pipeline. ``--input
microphone`` still raises a clear ``NotImplementedError`` (Phase 9;
docs/design.md Section 10 -- the CLI shape does not change later).

No module reachable from ``--input text`` imports ``pyneat`` (docs/design.md
Section 6.6); this file itself does not either -- ``platforms.sima.asr_backend``
(the only place that does) is imported lazily, inside
``build_transcript_source``'s ``"file"`` branch, and only when
``asr.backend`` is actually ``"sima"``. This is not just cosmetic: a
top-level import here would make plain ``python -m app --input text`` fail
under an interpreter with no ``pyneat`` installed, even though text mode
never touches ASR at all.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from app.asr.base import ASR
from app.audio.file_source import FileAudioSource
from app.audio.microphone_source import MicrophoneAudioSource
from app.command.extractor import JsonCommandExtractor
from app.command.recognizer import RuleBasedCommandRecognizer
from app.config import Config, load_config
from app.errors import ASRError, CockpitStorageError, ConfigError, OutputError, PipelineError
from app.input.audio_source import AudioTranscriptSource
from app.input.base import TranscriptSource
from app.input.text_source import TextTranscriptSource
from app.intent.base import IntentResolver
from app.intent.cockpit_slm import CockpitRuleResolver, CockpitSLMResolver
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.intent.slm import SLMIntentResolver
from app.keywords.biaser import FuzzyWakeWordBiaser, KeywordBiaser, PassthroughKeywordBiaser
from app.logging_setup import StageLogger, configure_logging
from app.output.console_sink import ConsoleCommandSink
from app.output.session_log import SessionLog
from app.pipeline.cockpit_state import CockpitState, default_state_path
from app.pipeline.pipeline import SpeechCommandPipeline
from app.slm.mock import MockSLMBackend
from app.vad.energy_vad import EnergyVAD
from app.wakeword.detector import TranscriptWakeWordDetector

_log = StageLogger("MAIN")


def build_intent_resolver(config: Config) -> IntentResolver:
    """Model swappability through configuration (docs/design.md Section 9).

    Constructs exactly the resolver chain named in config. Rule-only mode
    never loads a model; SiMa fallback warms the deployed SLM at startup.
    """

    primary = RuleBasedIntentResolver(
        horn_on_aliases=config.horn.on_aliases,
        horn_off_aliases=config.horn.off_aliases,
        horn_fuzzy_threshold=config.horn.fuzzy_threshold,
        reset_aliases=config.intent.reset_aliases,
    )
    if config.intent.fallback is None:
        return primary
    if config.intent.fallback == "mock_slm":
        secondary = SLMIntentResolver(MockSLMBackend())
        return FallbackIntentResolver(primary, secondary, config.intent.min_confidence)
    if config.intent.fallback == "sima":
        try:
            from platforms.sima.slm_backend import NeatSLMBackend
        except ImportError as exc:
            raise ConfigError(f"intent.fallback=sima requires the pyneat package: {exc}") from exc
        language = config.asr.language if config.asr.language != "auto" else config.default_language
        if language not in {"en", "de"}:
            raise ConfigError("SLM fallback supports configured language en or de")
        backend = NeatSLMBackend(Path(config.models_dir) / config.intent.slm_model)
        secondary = CockpitSLMResolver(backend, language)
        _log.info("warming up the SLM...")
        secondary.resolve("warm up")
        return FallbackIntentResolver(CockpitRuleResolver(primary), secondary,
                                      config.intent.min_confidence)
    raise ConfigError(f"unsupported intent.fallback: {config.intent.fallback!r}")  # pragma: no cover


def build_keyword_biaser(config: Config) -> KeywordBiaser:
    """Corrects a near-miss wake word before ``TranscriptWakeWordDetector`` runs
    (docs/data_flow.md Section 4) -- disabled via ``wakeword.fuzzy_enabled: false``.
    """

    if not config.wakeword.fuzzy_enabled:
        return PassthroughKeywordBiaser()
    return FuzzyWakeWordBiaser(
        wake_word=config.wakeword.phrase,
        aliases=config.wakeword.aliases,
        similarity_threshold=config.wakeword.fuzzy_threshold,
        greetings=config.wakeword.greetings,
    )


def build_pipeline(
    config: Config, show_timing: bool = False, state_file: Optional[Path] = None,
    session_log: Optional[SessionLog] = None,
) -> SpeechCommandPipeline:
    resolver = build_intent_resolver(config)
    if isinstance(resolver, RuleBasedIntentResolver):
        resolver = CockpitRuleResolver(resolver)
    return SpeechCommandPipeline(
        command_recognizer=RuleBasedCommandRecognizer(
            horn_on_aliases=config.horn.on_aliases,
            horn_off_aliases=config.horn.off_aliases,
            horn_fuzzy_threshold=config.horn.fuzzy_threshold,
            reset_aliases=config.intent.reset_aliases,
        ),
        intent_resolver=resolver,
        extractor=JsonCommandExtractor(),
        sink=ConsoleCommandSink(session_log=session_log),
        wake_word_detector=TranscriptWakeWordDetector(
            wake_word=config.wakeword.phrase, greetings=config.wakeword.greetings
        ),
        keyword_biaser=build_keyword_biaser(config),
        show_timing=show_timing,
        cockpit_state=CockpitState(state_file if state_file is not None else default_state_path()),
        cockpit_only=True,
        resolve_unrecognized=config.intent.fallback is not None,
        session_log=session_log,
    )


def build_asr_backend(config: Config, model_override: Optional[str] = None) -> ASR:
    """Model swappability through configuration (docs/design.md Section 9).

    ``asr.backend: sima`` (the default) is the real ``WhisperASR``; ``mock``
    is an explicit, opt-in alternative for development without a board --
    chosen by config, never a silent fallback from a failed real backend
    (Phase 3 constraint).
    """

    model_name = model_override or config.asr.model
    if config.asr.backend == "sima":
        # Imported here, not at module top-level -- see the module
        # docstring. This is the only lazy import in this file, and it is
        # lazy specifically to keep --input text pyneat-free.
        try:
            from platforms.sima.asr_backend import WhisperASR
        except ImportError as exc:
            raise ASRError(
                "asr.backend=sima requires the 'pyneat' package, which is not importable "
                f"in this interpreter ({exc}). Use ~/pyneat/bin/python, or set "
                "asr.backend: mock in config for development without a board."
            ) from exc

        model_dir = Path(config.models_dir) / model_name
        backend = WhisperASR(
            model_dir=model_dir,
            language=config.asr.language,
            no_speech_prob_threshold=config.asr.no_speech_prob_threshold,
            avg_logprob_threshold=config.asr.avg_logprob_threshold,
        )
        backend.warm_up()
        return backend
    if config.asr.backend == "mock":
        from app.asr.mock import MockASR

        _log.info('asr.backend=mock -- no pyneat, no model directory, no MLA')
        return MockASR()
    raise ConfigError(f"unsupported asr.backend: {config.asr.backend!r}")  # pragma: no cover


def build_transcript_source(
    input_mode: str, config: Config, args: argparse.Namespace
) -> TranscriptSource:
    if input_mode == "text":
        return TextTranscriptSource(default_language=config.default_language)
    if input_mode == "file":
        if args.audio is None:
            raise ConfigError("--input file requires --audio PATH")
        audio_source = FileAudioSource(args.audio, chunk_ms=config.audio.chunk_ms)
        # Fail fast: a missing file or format mismatch (app/audio/format.py)
        # is a startup error, not something to discover mid-run. Cheaper
        # than the ASR backend below, so checked first.
        audio_source.start()
        vad = EnergyVAD(
            chunk_ms=config.audio.chunk_ms,
            energy_threshold=config.vad.energy_threshold,
            padding_ms=config.vad.padding_ms,
            trailing_silence_ms=config.vad.trailing_silence_ms,
            max_segment_ms=config.vad.max_segment_ms,
        )
        asr = build_asr_backend(config, model_override=args.asr_model)
        return AudioTranscriptSource(
            audio_source=audio_source, vad=vad, asr=asr, started=True,
            show_timing=getattr(args, "show_timing", False),
        )
    if input_mode == "microphone":
        device = args.device or config.audio.device or "default"
        audio_source = MicrophoneAudioSource(device=device, chunk_ms=config.audio.chunk_ms)
        audio_source.start()
        vad = EnergyVAD(
            chunk_ms=config.audio.chunk_ms,
            energy_threshold=config.vad.energy_threshold,
            padding_ms=config.vad.padding_ms,
            trailing_silence_ms=config.vad.trailing_silence_ms,
            max_segment_ms=config.vad.max_segment_ms,
        )
        asr = build_asr_backend(config, model_override=args.asr_model)
        return AudioTranscriptSource(
            audio_source=audio_source, vad=vad, asr=asr, started=True,
            show_timing=getattr(args, "show_timing", False),
        )
    raise AssertionError(f"unreachable: unknown --input {input_mode!r}")  # argparse restricts choices


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app")
    parser.add_argument(
        "--input",
        choices=["text", "file", "microphone"],
        default="text",
        help="Transcript source. 'text' and 'file' are implemented; 'microphone' is Phase 9.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Pre-conformed 16 kHz/mono/16-bit WAV file path (--input file only).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="ALSA/Pulse capture device for --input microphone, for example 'default' or 'hw:0,0'.",
    )
    parser.add_argument(
        "--debug-level",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="Log verbosity: 1=high-confidence results only, 2=high-confidence + unsupported, 3=all current logs.",
    )
    parser.add_argument(
        "--show-timing",
        action="store_true",
        help="Print VAD, transcription, and command parsing times in milliseconds.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to a config.yaml.")
    parser.add_argument("--log-dir", type=Path, default=None,
                        help="Directory for per-launch JSONL logs (default: project logs directory).")
    parser.add_argument(
        "--state-file", type=Path, default=None,
        help="Cockpit status file (default: $XDG_STATE_HOME/speech-intent-app/cockpit-status.json).",
    )
    parser.add_argument(
        "--asr-model",
        type=str,
        default=None,
        help="Override asr.model from config (a subdirectory name under models_dir).",
    )
    args = parser.parse_args(argv)
    if args.audio is not None and args.input != "file":
        parser.error("--audio is only valid with --input file")
    if args.device is not None and args.input != "microphone":
        parser.error("--device is only valid with --input microphone")
    if args.input == "file" and args.audio is None:
        parser.error("--input file requires --audio PATH")
    return args


def run(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(debug_level=args.debug_level)
    try:
        session_log = SessionLog(args.log_dir)
    except OutputError as exc:
        _log.error(str(exc))
        return 1
    print(f"[LOG] Session log: {session_log.path}", file=sys.stderr)
    try:
        session_log.record("launch", {"input": args.input, "debug_level": args.debug_level})
        return _run(args, session_log)
    except OutputError as exc:
        _log.error(str(exc))
        return 1
    finally:
        session_log.close()


def _run(args: argparse.Namespace, session_log: SessionLog) -> int:

    try:
        config = load_config(args.config)
        pipeline = build_pipeline(config, show_timing=args.show_timing, state_file=args.state_file,
                                  session_log=session_log)
        source = build_transcript_source(args.input, config, args)
    except (ConfigError, NotImplementedError, PipelineError) as exc:
        _log.error(str(exc))
        return 1

    print(f"[MAIN] System ready -- input={args.input}", file=sys.stderr, flush=True)
    try:
        while True:
            try:
                transcript = source.read()
            except PipelineError as exc:
                # A single bad segment (e.g. one ASR failure) does not end
                # the run -- the underlying AudioSource/VAD state is
                # unaffected mid-stream, so the next read() picks up where
                # this one left off.
                _log.error(str(exc))
                continue
            if transcript is None:
                break
            try:
                pipeline.handle(transcript)
            except CockpitStorageError as exc:
                _log.error(str(exc))
                return 1
            except OutputError:
                raise
            except PipelineError as exc:
                _log.error(str(exc))
    except KeyboardInterrupt:
        _log.info("interrupted")
    return 0


if __name__ == "__main__":
    sys.exit(run())
