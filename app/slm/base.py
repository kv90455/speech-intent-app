"""``SLMBackend``: the interface an intent-resolving SLM call must satisfy.

Phase 2 provides only :class:`app.slm.mock.MockSLMBackend`. The real
implementation (``platforms/sima/slm_backend.py``, calling
``pyneat.GenAIModel``) lands in Phase 8 (docs/design.md Section 3.1) and is
not part of this phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class SLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "", max_new_tokens: int = 96) -> str:
        ...
