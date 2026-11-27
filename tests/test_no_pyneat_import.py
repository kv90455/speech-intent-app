"""Structural guard for docs/design.md Section 6.6 / Section 7.

Nothing under app/ may import pyneat -- that is exclusively
platforms/sima/'s job (which does not exist yet in Phase 2). This is checked
by source inspection rather than by trying to import pyneat and asserting
failure, so the test is meaningful even in an environment where pyneat
happens to be installed (as it is on this board).
"""

import re
import unittest
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent.parent / "app"
_IMPORT_RE = re.compile(r"^\s*(import\s+pyneat\b|from\s+pyneat\b)", re.MULTILINE)


class NoPyneatImportTest(unittest.TestCase):
    def test_no_module_under_app_imports_pyneat(self):
        offending = []
        for path in _APP_DIR.rglob("*.py"):
            text = path.read_text()
            if _IMPORT_RE.search(text):
                offending.append(str(path))
        self.assertEqual(offending, [], f"pyneat imported from: {offending}")


if __name__ == "__main__":
    unittest.main()
