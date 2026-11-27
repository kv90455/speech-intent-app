"""Exception hierarchy for the pipeline.

See docs/data_flow.md, "Error / outcome taxonomy": some outcomes are routine
(no speech, no wake word, unsupported command) and are represented as plain
returned values, never exceptions. The exceptions below are reserved for
actual failures — a resource that could not be reached, a file that could not
be read, a config that does not parse — matching the taxonomy's ASR_ERROR,
SLM_ERROR, and OUTPUT_ERROR rows, plus the setup-time errors from
docs/deployment.md and docs/design.md Section 6.3.

``CommandExtractor`` never raises (docs/data_flow.md Section 8) — an
invalid/unparseable model or resolver output becomes a
``StructuredCommand(valid=False, error=...)``, not an exception. None of the
classes below are used for that outcome.
"""

from __future__ import annotations


class PipelineError(Exception):
    """Base class for every exception raised by this application."""


class ConfigError(PipelineError):
    """``config.yaml``/CLI configuration is missing, malformed, or invalid."""


class ModelDirectoryError(PipelineError):
    """A configured model directory does not have the expected shape.

    Raised by ``platforms/sima/validate.py`` in later phases
    (docs/design.md Section 6.3); not exercised in Phase 2, which has no real
    model directories to validate.
    """


class AudioSourceError(PipelineError):
    """An ``AudioSource`` could not read audio (missing device, missing file).

    Not exercised in Phase 2 — no ``AudioSource`` implementation exists yet.
    """


class AudioFormatError(PipelineError):
    """Audio input does not match the format this application requires.

    Not exercised in Phase 2.
    """


class ASRError(PipelineError):
    """An ``ASR`` implementation failed to transcribe a segment.

    Not exercised in Phase 2 — no ``ASR`` implementation exists yet.
    """


class SLMError(PipelineError):
    """An ``SLMBackend`` failed to generate a response.

    Exercised in Phase 2 only via ``MockSLMBackend`` failure-injection in
    tests; no real SLM backend exists yet.
    """


class OutputError(PipelineError):
    """A ``CommandSink`` failed to publish a ``StructuredCommand``."""


class CockpitStorageError(PipelineError):
    """The saved cockpit state could not be read, validated, or written."""
