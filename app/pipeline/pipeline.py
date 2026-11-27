"""``SpeechCommandPipeline``: the one function every ``Transcript`` runs through.

docs/design.md Section 5: this loop is input-agnostic -- identical whether
the ``Transcript`` came from typed text (Phase 2) or, in later phases, from
Whisper. Phase 2's chain is intentionally shorter than the full design
because ``KeywordBiaser``/``WakeWordDetector`` are Phase 7 scope:

    Transcript -> CommandRecognizer -> IntentResolver -> CommandExtractor -> CommandSink

``CommandRecognizer`` is a fast, cheap pre-filter: text that does not look
command-shaped at all (docs/data_flow.md Section 6, e.g. "what's the
weather") is rejected *before* ``IntentResolver`` is ever called, so no SLM
inference is spent on it. Text that passes ``CommandRecognizer`` but still
cannot be resolved to a specific intent (e.g. "turn on" with no device named)
reaches ``IntentResolver``, which reports ``UNKNOWN`` itself -- see
docs/intent_schema.md Section 3's note distinguishing these two paths.
"""

from __future__ import annotations

import json
from dataclasses import replace
from time import perf_counter_ns
from typing import Optional

from app.command.extractor import CommandExtractor
from app.command.recognizer import CommandRecognizer
from app.intent.base import IntentResolver
from app.intent.cockpit_slm import is_cockpit_command
from app.keywords.biaser import KeywordBiaser, PassthroughKeywordBiaser
from app.logging_setup import StageLogger
from app.output.base import CommandSink
from app.pipeline.cockpit_state import CockpitState
from app.types import StructuredCommand, Transcript
from app.wakeword.detector import TranscriptWakeWordDetector, WakeWordDetector

_log_command = StageLogger("COMMAND")
_log_intent = StageLogger("INTENT")


class SpeechCommandPipeline:
    def __init__(
        self,
        command_recognizer: CommandRecognizer,
        intent_resolver: IntentResolver,
        extractor: CommandExtractor,
        sink: CommandSink,
        wake_word_detector: Optional[WakeWordDetector] = None,
        keyword_biaser: Optional[KeywordBiaser] = None,
        show_timing: bool = False,
        cockpit_state: Optional[CockpitState] = None,
        cockpit_only: bool = False,
        resolve_unrecognized: bool = False,
        session_log=None,
    ) -> None:
        self._command_recognizer = command_recognizer
        self._intent_resolver = intent_resolver
        self._extractor = extractor
        self._sink = sink
        self._wake_word_detector = wake_word_detector or TranscriptWakeWordDetector()
        self._keyword_biaser = keyword_biaser or PassthroughKeywordBiaser()
        self._show_timing = show_timing
        self._cockpit_state = cockpit_state if cockpit_state is not None else CockpitState()
        self._cockpit_only = cockpit_only
        self._resolve_unrecognized = resolve_unrecognized
        self._session_log = session_log

    def cockpit_statuses(self) -> dict:
        """Return a copy of the current cockpit status record."""
        return self._cockpit_state.snapshot()

    def handle(self, transcript: Transcript) -> Optional[StructuredCommand]:
        """Run one ``Transcript`` through the full chain.

        Returns the published ``StructuredCommand``, or ``None`` if the
        transcript was ignored or did not look like a supported command (the
        routine ``NO_SPEECH``/``UNSUPPORTED_COMMAND`` outcomes from
        docs/data_flow.md's error taxonomy -- neither is an exception).
        """

        if transcript.ignored:
            _log_command.info(f"ignored ({transcript.ignored_reason})", level=3)
            return None

        original_transcript = transcript
        start_ns = perf_counter_ns() if self._show_timing else None
        transcript = self._keyword_biaser.bias(transcript)
        wake_result = self._wake_word_detector.detect(transcript)
        if not wake_result.woken:
            _log_command.info("ignored (wake word not detected)", level=2)
            return None

        command_text = wake_result.command_text
        if not command_text:
            return None
        if not self._resolve_unrecognized and not self._command_recognizer.recognize(command_text):
            _log_command.info(f"unsupported (no recognized command verb): {command_text!r}", level=2)
            return None

        _log_command.info("supported", level=2)
        _log_intent.info("resolving...", level=3)
        intent_result = self._intent_resolver.resolve(command_text)
        command = self._extractor.extract(intent_result)
        if self._cockpit_only and (not command.valid or not is_cockpit_command(command.intent, command.parameters)):
            if command.slm_time_ms is not None:
                reason = ("slm_error" if intent_result.source == "slm_error" else
                          "invalid_output" if not command.valid else "unsupported_command")
                ignored = {
                    "transcription": original_transcript.text,
                    "command_text": command_text,
                    "reason": reason,
                    "slm_time_ms": round(command.slm_time_ms, 3),
                }
                if intent_result.slm_output is not None:
                    ignored["slm_output"] = intent_result.slm_output
                if intent_result.slm_rejection_reason is not None:
                    ignored["slm_rejection_reason"] = intent_result.slm_rejection_reason
                if self._session_log is not None:
                    self._session_log.record("ignored_slm", ignored)
                _log_intent.info(f"ignored SLM request: {json.dumps(ignored, ensure_ascii=False)}", level=1)
                _log_intent.info(f"SLM time: {command.slm_time_ms:.3f} ms (command ignored)", level=1)
            _log_command.info("ignored (not a supported cockpit command)", level=2)
            return None
        command = self._cockpit_state.apply(command)
        if start_ns is not None:
            elapsed_ms = (perf_counter_ns() - start_ns) / 1_000_000
            command = replace(
                command,
                parsing_time_ms=elapsed_ms,
                vad_processing_ms=original_transcript.vad_processing_ms,
                transcription_time_ms=original_transcript.transcription_time_ms,
                transcription=original_transcript.text if original_transcript.source == "asr" else None,
            )
        self._sink.publish(command)
        return command
