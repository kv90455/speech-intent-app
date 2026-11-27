import unittest

from app.types import IntentResult, StructuredCommand, Transcript, WakeResult


class TypesTest(unittest.TestCase):
    def test_transcript_defaults(self):
        t = Transcript(text="hello", language="en", source="text")
        self.assertIsNone(t.no_speech_prob)
        self.assertIsNone(t.avg_logprob)
        self.assertEqual(t.duration_s, 0.0)
        self.assertFalse(t.ignored)
        self.assertIsNone(t.ignored_reason)

    def test_transcript_is_frozen(self):
        t = Transcript(text="hello", language="en", source="text")
        with self.assertRaises(Exception):
            t.text = "changed"  # type: ignore[misc]

    def test_intent_result_defaults(self):
        result = IntentResult(intent="UNKNOWN")
        self.assertEqual(result.parameters, {})
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.source, "unknown")
        self.assertIsNone(result.raw_output)

    def test_structured_command_defaults(self):
        command = StructuredCommand(intent="MOVE", parameters={"location": "kitchen"})
        self.assertTrue(command.valid)
        self.assertIsNone(command.error)

    def test_wake_result(self):
        wake = WakeResult(woken=True, command_text="move to the kitchen")
        self.assertTrue(wake.woken)
        self.assertEqual(wake.command_text, "move to the kitchen")


if __name__ == "__main__":
    unittest.main()
