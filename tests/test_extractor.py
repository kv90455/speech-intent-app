import json
import unittest

from app.command.extractor import JsonCommandExtractor
from app.types import IntentResult


class JsonCommandExtractorTest(unittest.TestCase):
    def setUp(self):
        self.extractor = JsonCommandExtractor()

    def test_valid_result_carries_source_and_confidence(self):
        raw = json.dumps({"intent": "MOVE", "parameters": {"location": "kitchen"}})
        intent_result = IntentResult(
            intent="MOVE", parameters={"location": "kitchen"}, confidence=0.95, source="rule", raw_output=raw
        )
        command = self.extractor.extract(intent_result)
        self.assertTrue(command.valid)
        self.assertIsNone(command.error)
        self.assertEqual(command.intent, "MOVE")
        self.assertEqual(command.parameters, {"location": "kitchen"})
        self.assertEqual(command.source, "rule")
        self.assertEqual(command.confidence, 0.95)

    def test_semantic_unknown_is_valid(self):
        """A resolver correctly saying 'I don't know' is valid=True (docs/intent_schema.md 2.0.1)."""

        raw = json.dumps({"intent": "UNKNOWN", "parameters": {"reason": "not a supported command"}})
        intent_result = IntentResult(intent="UNKNOWN", parameters={}, confidence=0.0, source="rule", raw_output=raw)
        command = self.extractor.extract(intent_result)
        self.assertTrue(command.valid)
        self.assertIsNone(command.error)
        self.assertEqual(command.intent, "UNKNOWN")
        self.assertEqual(command.parameters, {"reason": "not a supported command"})

    def test_validation_failure_unknown_has_error_and_empty_parameters(self):
        """Malformed raw_output degrades to UNKNOWN, valid=False, with a diagnostic error."""

        intent_result = IntentResult(
            intent="MOVE",  # resolver *claimed* MOVE; extractor must not trust that blindly
            parameters={"location": "kitchen"},
            confidence=0.9,
            source="slm",
            raw_output="not valid json at all",
        )
        command = self.extractor.extract(intent_result)
        self.assertFalse(command.valid)
        self.assertEqual(command.intent, "UNKNOWN")
        self.assertEqual(command.parameters, {})
        self.assertIsNotNone(command.error)
        self.assertTrue(command.error.startswith("not_json:"))
        # source/confidence are still carried over even on failure.
        self.assertEqual(command.source, "slm")
        self.assertEqual(command.confidence, 0.9)

    def test_never_raises_on_none_raw_output(self):
        intent_result = IntentResult(intent="UNKNOWN", confidence=0.0, source="slm_error", raw_output=None)
        command = self.extractor.extract(intent_result)
        self.assertFalse(command.valid)
        self.assertEqual(command.intent, "UNKNOWN")
        self.assertIn("empty_output", command.error)

    def test_rule_based_style_output_is_still_validated_not_skipped(self):
        """Rule-based raw_output goes through the same code path (docs/data_flow.md 8)."""

        raw = json.dumps({"intent": "TURN_ON", "parameters": {"device": "light", "extra": "junk"}})
        intent_result = IntentResult(intent="TURN_ON", parameters={"device": "light"}, confidence=0.95, source="rule", raw_output=raw)
        command = self.extractor.extract(intent_result)
        self.assertTrue(command.valid)
        self.assertNotIn("extra", command.parameters)


if __name__ == "__main__":
    unittest.main()
