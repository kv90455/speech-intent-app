import unittest

from app.keywords.biaser import FuzzyWakeWordBiaser, PassthroughKeywordBiaser
from app.types import Transcript


class PassthroughKeywordBiaserTest(unittest.TestCase):
    def test_returns_input_unchanged(self):
        biaser = PassthroughKeywordBiaser()
        transcript = Transcript(text="chains move to the kitchen", language="en", source="text")

        result = biaser.bias(transcript)

        self.assertIs(result, transcript)


class FuzzyWakeWordBiaserTest(unittest.TestCase):
    def setUp(self):
        self.biaser = FuzzyWakeWordBiaser(wake_word="james")
        self.transcript = lambda text: Transcript(text=text, language="en", source="asr")

    def test_corrects_a_near_miss_leading_word(self):
        result = self.biaser.bias(self.transcript("jams move to the kitchen"))

        self.assertEqual(result.text, "james move to the kitchen")

    def test_leaves_an_exact_match_unchanged(self):
        transcript = self.transcript("James move to the kitchen")

        result = self.biaser.bias(transcript)

        self.assertIs(result, transcript)

    def test_does_not_correct_unrelated_text(self):
        transcript = self.transcript("move to the kitchen")

        result = self.biaser.bias(transcript)

        self.assertIs(result, transcript)

    def test_configured_alias_is_always_corrected(self):
        biaser = FuzzyWakeWordBiaser(wake_word="james", aliases=["jarvis"])

        result = biaser.bias(self.transcript("jarvis move to the kitchen"))

        self.assertEqual(result.text, "james move to the kitchen")

    def test_empty_transcript_is_unchanged(self):
        transcript = self.transcript("   ")

        result = self.biaser.bias(transcript)

        self.assertIs(result, transcript)

    def test_does_not_correct_a_distinct_longer_word(self):
        # "jameson" starts with "james" but is a different, complete word -- not a typo.
        transcript = self.transcript("jameson move to the kitchen")

        result = self.biaser.bias(transcript)

        self.assertIs(result, transcript)

    def test_greeting_prefix_is_preserved_not_consumed(self):
        result = self.biaser.bias(self.transcript("hey jams move to the kitchen"))

        self.assertEqual(result.text, "hey james move to the kitchen")

    def test_greeting_prefix_with_exact_wake_word_is_unchanged(self):
        transcript = self.transcript("hey james move to the kitchen")

        result = self.biaser.bias(transcript)

        self.assertIs(result, transcript)

    def test_reported_greeting_variant_is_preserved(self):
        transcript = self.transcript("Heay James, it's too dark")
        result = self.biaser.bias(transcript)
        from app.wakeword.detector import TranscriptWakeWordDetector
        self.assertEqual(TranscriptWakeWordDetector().detect(result).command_text, "it's too dark")

    def test_alias_after_greeting_is_corrected(self):
        biaser = FuzzyWakeWordBiaser(wake_word="james", aliases=["jarvis"])

        result = biaser.bias(self.transcript("hey jarvis move to the kitchen"))

        self.assertEqual(result.text, "hey james move to the kitchen")


if __name__ == "__main__":
    unittest.main()
