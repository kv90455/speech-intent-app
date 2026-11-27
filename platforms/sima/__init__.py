"""SiMa/``pyneat``-specific implementations, isolated behind this boundary.

docs/design.md Section 6.6, Section 13: this is the *only* place in the
application allowed to ``import pyneat``. ``app/`` must remain importable
(and, for the text-input path, fully runnable) without ``pyneat`` installed --
enforced by ``tests/test_no_pyneat_import.py``.
"""
