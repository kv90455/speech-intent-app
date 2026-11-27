import unittest

from app.types import IntentResult
from scripts.evaluate_slm import CASES, evaluate


class EvaluationTest(unittest.TestCase):
    def test_evaluation_checks_labels_devices_and_direction(self):
        class Resolver:
            def __init__(self):
                self.calls = []

            def resolve(self, text):
                self.calls.append(text)
                return IntentResult(intent="UNKNOWN", slm_output="unknown",
                                    slm_rejection_reason="unknown_or_invalid_label")

        resolvers = {"en": Resolver(), "de": Resolver()}
        rows = evaluate(resolvers)
        self.assertEqual(len(rows), len(CASES))
        for case, row in zip(CASES, rows):
            self.assertEqual(row["passed"], case[2] == "UNKNOWN")
            self.assertEqual(row["slm_output"], "unknown")
            self.assertGreaterEqual(row["elapsed_ms"], 0)
        self.assertEqual(sum(len(resolver.calls) for resolver in resolvers.values()), len(CASES))


if __name__ == "__main__":
    unittest.main()