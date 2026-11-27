"""Direct Neat GenAI backend for a deployed SiMa text model."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pyneat

from app.errors import SLMError
from app.logging_setup import StageLogger, suppress_native_stdout
from app.slm.base import SLMBackend

_log = StageLogger("SLM")


class NeatSLMBackend(SLMBackend):
    def __init__(self, model_dir: Path) -> None:
        if not model_dir.is_dir():
            raise SLMError(f"SLM model directory does not exist: {model_dir}")
        try:
            self._model = pyneat.GenAIModel(str(model_dir))
            if not self._model.accepts_text():
                raise SLMError(f"SLM model does not accept text: {model_dir}")
        except SLMError:
            raise
        except Exception as exc:
            raise SLMError(f"failed to load SLM from {model_dir}: {exc}") from exc

    def generate(self, prompt: str, system_prompt: str = "", max_new_tokens: int = 4) -> str:
        request = pyneat.GenerationRequest()
        request.prompt = prompt
        request.system_prompt = system_prompt
        request.max_new_tokens = max_new_tokens
        start = perf_counter()
        try:
            with suppress_native_stdout(min_level=3):
                result = self._model.run(request)
        except Exception as exc:
            raise SLMError(f"SLM inference failed: {exc}") from exc
        elapsed_ms = (perf_counter() - start) * 1000
        _log.info(f"inference took {elapsed_ms:.1f} ms", level=2)
        if elapsed_ms > 150:
            _log.warning(f"SLM inference exceeded 150 ms ({elapsed_ms:.1f} ms)")
        return result.text