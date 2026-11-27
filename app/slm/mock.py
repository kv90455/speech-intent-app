"""``MockSLMBackend``: proves the SLM seam without any model or MLA.

Used by ``SLMIntentResolver``/``FallbackIntentResolver`` tests (and by
``configs/with_mock_slm_fallback.yaml`` for a manual demo) to exercise the
fallback path end to end. No real SLM, no ``pyneat`` import, no network call.
The real backend (``platforms/sima/slm_backend.py``) is Phase 8 scope.
"""

from __future__ import annotations

import json
from typing import Callable, List, Optional, Tuple

from app.errors import SLMError
from app.slm.base import SLMBackend


class MockSLMBackend(SLMBackend):
    """A stand-in ``SLMBackend`` with three configurable behaviors.

    - ``responses``: a fixed queue of raw strings returned in order, one per
      call (useful for scripting a specific sequence in a test).
    - ``response_fn``: a callable ``prompt -> str``, for tests that want the
      "model output" to depend on the input.
    - ``fail``: if ``True``, every call raises :class:`app.errors.SLMError`
      instead of returning -- for testing how a caller handles a hardware/
      runtime failure without needing real hardware to fail.

    Every call is recorded in ``self.calls`` (as ``(prompt, system_prompt,
    max_new_tokens)`` tuples) so tests can assert on what was actually sent,
    e.g. that ``enable_thinking``-equivalent settings or the constrained
    intent prompt were passed through correctly by the caller.
    """

    def __init__(
        self,
        responses: Optional[List[str]] = None,
        response_fn: Optional[Callable[[str], str]] = None,
        fail: bool = False,
    ) -> None:
        self._responses = list(responses) if responses is not None else None
        self._response_fn = response_fn
        self._fail = fail
        self.calls: List[Tuple[str, str, int]] = []

    def generate(self, prompt: str, system_prompt: str = "", max_new_tokens: int = 96) -> str:
        self.calls.append((prompt, system_prompt, max_new_tokens))

        if self._fail:
            raise SLMError("MockSLMBackend configured to fail")

        if self._response_fn is not None:
            return self._response_fn(prompt)

        if self._responses:
            return self._responses.pop(0)

        return json.dumps(
            {"intent": "UNKNOWN", "parameters": {"reason": "mock backend has no configured response"}}
        )
