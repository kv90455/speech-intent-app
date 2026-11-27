"""Data structures shared by every pipeline stage.

Every stage in the pipeline takes one of these dataclasses and produces another
(or a plain value). See docs/data_flow.md for the full transition-by-transition
walk-through and docs/intent_schema.md for the JSON contract that
``StructuredCommand`` must satisfy.

All dataclasses here are frozen: a stage that wants to change a value returns a
*new* instance rather than mutating its input in place (docs/data_flow.md
Section 4 calls this out explicitly for ``KeywordBiaser``, but the rule applies
uniformly). This module has no dependency on anything else in the application
and no dependency on ``pyneat``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class AudioChunk:
    """A short slice of raw PCM audio read from an ``AudioSource``.

    Not used until Phase 3+ (mock/file/microphone audio sources); defined here
    now because it is part of the same family of pipeline data types.
    """

    pcm: bytes
    sample_rate: int
    channels: int
    timestamp: float


@dataclass(frozen=True)
class SpeechSegment:
    """One complete utterance's worth of PCM audio, closed by a VAD.

    Not used until Phase 5 (VoiceActivityDetector); defined here for the same
    reason as ``AudioChunk``.
    """

    pcm: bytes
    sample_rate: int
    channels: int
    start_ts: float
    end_ts: float


@dataclass(frozen=True)
class Transcript:
    """Text produced by any ``TranscriptSource``, regardless of origin.

    ``source`` is ``"text"`` for ``TextTranscriptSource`` and ``"asr"`` for
    ``AudioTranscriptSource`` (Phase 3+). It exists only for logging/evaluation;
    no pipeline component branches on it (docs/design.md Section 5).

    ``no_speech_prob``/``avg_logprob`` are ``None`` for text input (there is no
    ASR confidence signal to report) and populated for ASR-derived transcripts
    once Phase 6 adds the real backend.
    """

    text: str
    language: str
    source: str
    no_speech_prob: Optional[float] = None
    avg_logprob: Optional[float] = None
    duration_s: float = 0.0
    ignored: bool = False
    ignored_reason: Optional[str] = None
    vad_processing_ms: Optional[float] = None
    transcription_time_ms: Optional[float] = None


@dataclass(frozen=True)
class WakeResult:
    """Output of a ``WakeWordDetector``. Not used until Phase 7."""

    woken: bool
    command_text: str


@dataclass(frozen=True)
class IntentResult:
    """Best-effort output of an ``IntentResolver``.

    This is *not* a validation boundary (docs/data_flow.md Section 7): an
    ``IntentResolver`` is allowed to be wrong, which is exactly what
    ``confidence`` admits. ``raw_output`` is the resolver's unprocessed
    candidate (for ``RuleBasedIntentResolver``, the JSON string it would itself
    emit; for an SLM-backed resolver, the model's raw text byte-for-byte) and is
    what ``CommandExtractor`` actually validates — ``intent``/``parameters`` on
    this object are the resolver's own best guess, used only to decide whether a
    fallback should trigger.
    """

    intent: str
    parameters: dict = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "unknown"
    raw_output: Optional[str] = None
    slm_time_ms: Optional[float] = None
    slm_output: Optional[str] = None
    slm_rejection_reason: Optional[str] = None


@dataclass(frozen=True)
class StructuredCommand:
    """Final, schema-validated output of ``CommandExtractor``.

    This is the only type a ``CommandSink`` ever receives. ``source``/
    ``confidence`` are carried over unchanged from the ``IntentResult`` that
    produced this object; ``CommandExtractor`` validates shape only, it does not
    re-derive or second-guess them (docs/data_flow.md Section 8).

    See docs/intent_schema.md Section 2.0.1 for the two distinct origins of
    ``intent="UNKNOWN"`` and how ``valid``/``error`` (not ``parameters``) is the
    correct way to tell them apart.
    """

    intent: str
    parameters: dict = field(default_factory=dict)
    valid: bool = True
    error: Optional[str] = None
    source: str = "unknown"
    confidence: float = 0.0
    parsing_time_ms: Optional[float] = None
    vad_processing_ms: Optional[float] = None
    transcription_time_ms: Optional[float] = None
    transcription: Optional[str] = None
    statuses: Optional[dict] = None
    slm_time_ms: Optional[float] = None
