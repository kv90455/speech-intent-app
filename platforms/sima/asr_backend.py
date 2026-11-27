"""``WhisperASR``: the real ASR backend, using the verified ``pyneat`` 0.4.0 API.

docs/design.md Section 6.6/13: the only file in this application allowed to
``import pyneat`` for the audio path. Verified against the installed
``pyneat`` 0.4.0 package on this board (``~/pyneat``), not assumed:

    pyneat.ASRModel(model_dir: str | PathLike) -> ASRModel
        .model_id() -> str
        .accepts_audio() -> bool
        .run(request: GenerationRequest) -> GenerationResult

    pyneat.GenerationRequest()
        .audio: Tensor                    (float32 mono PCM with AudioSpec)
        .language: str                      (default "auto")
        .asr_task: pyneat.ASRTask           (default ASRTask.Transcribe)

    pyneat.GenerationResult
        .text -> str
        .language -> str
        .no_speech_prob -> float | None
        .avg_logprob -> float | None
        .metrics -> GenerationMetrics (time_to_first_token_s, tokens_per_second,
                                        generated_tokens)

``pyneat.ASRTask.Translate`` exists but is not used -- this application only
transcribes (docs' Phase 3 scope explicitly excludes translation).

Input segments are signed 16-bit mono PCM converted to float32 in [-1, 1).
Construction only validates the model directory shape (Section 6.3) and does
not touch the MLA; the MLA connects on the first ``run()`` call
(``ensure_llima_runtime_connected()``, guarded by ``std::call_once`` --
Section 6.2). ``warm_up()`` makes that first call explicit and deliberate
rather than letting it happen silently on the first real utterance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pyneat

from app.asr.base import ASR
from app.asr.confidence import (
    DEFAULT_AVG_LOGPROB_THRESHOLD,
    DEFAULT_NO_SPEECH_PROB_THRESHOLD,
    classify_confidence,
)
from app.errors import ASRError
from app.logging_setup import StageLogger, suppress_native_stdout
from app.types import SpeechSegment, Transcript
from platforms.sima.validate import validate_asr_model_dir

_log = StageLogger("ASR")

# A short silent clip used only for the warm-up call (Section 6.2) -- long
# enough to be a well-formed utterance, short enough not to matter.
_WARM_UP_DURATION_S = 0.5
_WARM_UP_SAMPLE_RATE = 16000


class WhisperASR(ASR):
    def __init__(
        self,
        model_dir: Path,
        language: str = "auto",
        no_speech_prob_threshold: float = DEFAULT_NO_SPEECH_PROB_THRESHOLD,
        avg_logprob_threshold: float = DEFAULT_AVG_LOGPROB_THRESHOLD,
    ) -> None:
        self._model_dir = Path(model_dir)
        validate_asr_model_dir(self._model_dir)

        _log.info(f'loading "{self._model_dir.name}"...')
        try:
            self._model = pyneat.ASRModel(str(self._model_dir))
        except Exception as exc:  # pyneat raises plain RuntimeError
            raise ASRError(f"failed to construct ASRModel from {self._model_dir}: {exc}") from exc

        self._language = language
        self._no_speech_prob_threshold = no_speech_prob_threshold
        self._avg_logprob_threshold = avg_logprob_threshold
        _log.info(f'loaded "{self._model.model_id()}" (construction only -- MLA not yet touched)')

    def warm_up(self) -> None:
        """One throwaway inference so the MLA connection (Section 6.2) and
        first-run costs happen at startup, not on the first real utterance."""

        _log.info("warming up (first inference connects the MLA runtime)...")
        n_samples = int(_WARM_UP_SAMPLE_RATE * _WARM_UP_DURATION_S)
        silence = SpeechSegment(
            pcm=b"\x00\x00" * n_samples,
            sample_rate=_WARM_UP_SAMPLE_RATE,
            channels=1,
            start_ts=0.0,
            end_ts=_WARM_UP_DURATION_S,
        )
        self.transcribe(silence)
        _log.info("ready")

    def transcribe(self, segment: SpeechSegment) -> Transcript:
        try:
            if segment.sample_rate != 16000 or segment.channels != 1 or len(segment.pcm) % 2:
                raise ValueError("expected 16 kHz, mono, 16-bit PCM audio")
            samples = np.frombuffer(segment.pcm, dtype="<i2").astype(np.float32)
            samples *= 1.0 / 32768.0
            audio = pyneat.Tensor.from_numpy(samples, copy=True, memory=pyneat.TensorMemory.CPU)
            spec = pyneat.AudioSpec()
            spec.sample_rate = segment.sample_rate
            spec.channels = segment.channels
            spec.interleaved = True
            audio.semantic.audio = spec
            request = pyneat.GenerationRequest()
            request.audio = audio
            request.language = self._language
            request.asr_task = pyneat.ASRTask.Transcribe
            # pyneat can write native metrics directly to stdout.
            with suppress_native_stdout(min_level=3):
                result = self._model.run(request)
        except Exception as exc:
            duration_s = segment.end_ts - segment.start_ts
            raise ASRError(f"ASR inference failed on a {duration_s:.2f}s segment: {exc}") from exc

        ignored_reason = classify_confidence(
            result.no_speech_prob,
            result.avg_logprob,
            self._no_speech_prob_threshold,
            self._avg_logprob_threshold,
        )
        transcript = Transcript(
            text=result.text,
            language=result.language or self._language,
            source="asr",
            no_speech_prob=result.no_speech_prob,
            avg_logprob=result.avg_logprob,
            duration_s=segment.end_ts - segment.start_ts,
            ignored=ignored_reason is not None,
            ignored_reason=ignored_reason,
        )
        _log_transcript(transcript)
        return transcript


def _log_transcript(transcript: Transcript) -> None:
    if transcript.ignored:
        _log.info(f"ignored ({transcript.ignored_reason}): {transcript.text!r}")
    else:
        _log.info(f'"{transcript.text}"')
