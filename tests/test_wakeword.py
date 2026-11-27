import unittest

from app.types import Transcript
from app.wakeword.detector import TranscriptWakeWordDetector


class TranscriptWakeWordDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = TranscriptWakeWordDetector()
        self.transcript = lambda text: Transcript(text=text, language="en", source="text")

    def test_requires_james_at_the_start(self):
        result = self.detector.detect(self.transcript("move to the kitchen"))

        self.assertFalse(result.woken)
        self.assertEqual(result.command_text, "")

    def test_removes_case_insensitive_wake_word_from_command(self):
        result = self.detector.detect(self.transcript("  JAMES   move to the kitchen  "))

        self.assertTrue(result.woken)
        self.assertEqual(result.command_text, "move to the kitchen")

    def test_does_not_match_james_inside_another_word(self):
        result = self.detector.detect(self.transcript("jameson move to the kitchen"))

        self.assertFalse(result.woken)

    def test_greeting_prefix_is_tolerated(self):
        result = self.detector.detect(self.transcript("Hey James, move to the kitchen"))

        self.assertTrue(result.woken)
        self.assertEqual(result.command_text, "move to the kitchen")

    def test_ok_greeting_with_colon(self):
        result = self.detector.detect(self.transcript("OK James: mute"))

        self.assertTrue(result.woken)
        self.assertEqual(result.command_text, "mute")

    def test_trailing_comma_without_greeting_is_tolerated(self):
        result = self.detector.detect(self.transcript("James, stop"))

        self.assertTrue(result.woken)
        self.assertEqual(result.command_text, "stop")

    def test_unrecognized_greeting_word_is_not_tolerated(self):
        result = self.detector.detect(self.transcript("yo james move to the kitchen"))

        self.assertFalse(result.woken)

    def test_greetings_can_be_disabled(self):
        detector = TranscriptWakeWordDetector(greetings=())

        result = detector.detect(self.transcript("Hey James, move to the kitchen"))

        self.assertFalse(result.woken)


if __name__ == "__main__":
    unittest.main()