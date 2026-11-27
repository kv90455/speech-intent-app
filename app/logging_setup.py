"""Tagged, per-stage logging.

Every pipeline stage logs through a ``StageLogger`` so the process log matches
the format documented in docs/data_flow.md, "Logging at every transition":

    [COMMAND] supported
    [INTENT] resolving (rule)...
    [INTENT] low confidence (0.3) -- falling back to SLM

This is deliberately not a generic logging framework: it is one small class
that prefixes a fixed tag onto every message, on top of the stdlib ``logging``
module (no new dependency).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys

_DEBUG_LEVEL = 3


def configure_logging(level: int = logging.INFO, debug_level: int = 3) -> None:
    """Configure the root logger once, at process startup.

    Idempotent-ish: calling this more than once just resets the handler list,
    which is harmless for a single-process CLI application and convenient for
    tests that call it repeatedly with different levels.
    """
    global _DEBUG_LEVEL
    _DEBUG_LEVEL = debug_level

    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)
    root.setLevel(level)


def get_debug_level() -> int:
    return _DEBUG_LEVEL


@contextlib.contextmanager
def suppress_native_stdout(min_level: int = 3):
    """Silence process-wide stdout (fd 1) for the duration of the ``with`` block,
    unless ``get_debug_level() >= min_level``.

    ``pyneat`` writes its own per-call metrics (token counts, TTFT, TPS) straight
    to the process' stdout file descriptor -- not through Python's ``logging`` or
    even ``sys.stdout`` -- so ``StageLogger``'s level gating cannot suppress it.
    Wrap a ``pyneat`` ``.run()`` call in this to keep that output out of
    ``--debug-level 1``/``2`` while still showing it at ``3``.
    """

    if get_debug_level() >= min_level:
        yield
        return

    sys.stdout.flush()
    stdout_fd = sys.stdout.fileno()
    saved_fd = os.dup(stdout_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stdout_fd)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, stdout_fd)
        os.close(devnull_fd)
        os.close(saved_fd)


class StageLogger:
    """Logs messages prefixed with ``[TAG]``, matching docs/data_flow.md.

    Example::

        log = StageLogger("COMMAND")
        log.info("supported")   # emits: [COMMAND] supported
    """

    def __init__(self, tag: str) -> None:
        self._tag = tag.upper()
        self._logger = logging.getLogger(f"app.{tag.lower()}")

    def info(self, message: str, level: int = 3) -> None:
        if get_debug_level() < level:
            return
        self._logger.info("[%s] %s", self._tag, message)

    def warning(self, message: str, level: int = 2) -> None:
        if get_debug_level() < level:
            return
        self._logger.warning("[%s] %s", self._tag, message)

    def error(self, message: str, level: int = 1) -> None:
        if get_debug_level() < level:
            return
        self._logger.error("[%s] %s", self._tag, message)
