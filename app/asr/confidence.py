"""Confidence gating shared by every real ``ASR`` backend.

docs/data_flow.md Section 3, "Possible errors": "A transcript whose
no_speech_prob/avg_logprob fail the configured thresholds (defaults borrowed
from the Studio's asr_metadata.py: no_speech_prob > 0.6, avg_logprob <= -1.0)
is tagged" -- as ``Transcript(ignored=True, ignored_reason=...)``, not raised
as an error; ``SpeechCommandPipeline.handle`` already treats
``transcript.ignored`` as a routine, silent skip (docs/data_flow.md's error
taxonomy: NO_SPEECH/low-confidence are outcomes, not failures).

Pure function, no ``pyneat`` dependency, so it is testable (and used by
``MockASR`` too, for consistency) without a board.
"""

from __future__ import annotations

from typing import Optional

DEFAULT_NO_SPEECH_PROB_THRESHOLD = 0.6
DEFAULT_AVG_LOGPROB_THRESHOLD = -1.0


def classify_confidence(
    no_speech_prob: Optional[float],
    avg_logprob: Optional[float],
    no_speech_prob_threshold: float = DEFAULT_NO_SPEECH_PROB_THRESHOLD,
    avg_logprob_threshold: float = DEFAULT_AVG_LOGPROB_THRESHOLD,
) -> Optional[str]:
    """Return ``"no_speech"``, ``"low_confidence"``, or ``None`` (confident).

    ``no_speech_prob`` is checked first since it is the more specific signal
    (the model itself deciding there was no speech at all) --
    ``avg_logprob`` is only consulted when Whisper still emitted *some* text.
    """

    if no_speech_prob is not None and no_speech_prob > no_speech_prob_threshold:
        return "no_speech"
    if avg_logprob is not None and avg_logprob <= avg_logprob_threshold:
        return "low_confidence"
    return None
