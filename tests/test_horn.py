import unittest

from app.command.horn import match_horn_intent


class MatchHornIntentTest(unittest.TestCase):
    def test_exact_phrases(self):
        self.assertEqual(match_horn_intent("horn on"), "HORN_ON")
        self.assertEqual(match_horn_intent("make some noise"), "HORN_ON")
        self.assertEqual(match_horn_intent("make noise"), "HORN_ON")
        self.assertEqual(match_horn_intent("mute"), "HORN_STOP")
        self.assertEqual(match_horn_intent("horn off"), "HORN_STOP")
        self.assertEqual(match_horn_intent("horn stop"), "HORN_STOP")

    def test_case_insensitive(self):
        self.assertEqual(match_horn_intent("HORN ON"), "HORN_ON")
        self.assertEqual(match_horn_intent("Mute"), "HORN_STOP")

    def test_fuzzy_near_miss_horn_on(self):
        self.assertEqual(match_horn_intent("horn own"), "HORN_ON")
        self.assertEqual(match_horn_intent("horny on"), "HORN_ON")

    def test_unrelated_text_is_none(self):
        self.assertIsNone(match_horn_intent("what's the weather like"))
        self.assertIsNone(match_horn_intent("move to the kitchen"))

    def test_bare_turn_on_is_not_a_horn_collision(self):
        # "turn on" is textually close to "horn on" but must never be reinterpreted --
        # it belongs to TURN_ON's own (deviceless -> UNKNOWN) handling.
        self.assertIsNone(match_horn_intent("turn on"))

    def test_short_word_mishearing_not_caught_by_default_fuzzy_threshold(self):
        # "mute" is too short for a safe fuzzy margin -- this is why aliases exist.
        self.assertIsNone(match_horn_intent("moot"))

    def test_configured_alias_is_always_matched(self):
        self.assertEqual(match_horn_intent("moot", off_aliases=["moot"]), "HORN_STOP")
        self.assertEqual(match_horn_intent("corn on", on_aliases=["corn on"]), "HORN_ON")

    def test_alias_matching_is_case_insensitive(self):
        self.assertEqual(match_horn_intent("MOOT", off_aliases=["moot"]), "HORN_STOP")

    def test_empty_text_is_none(self):
        self.assertIsNone(match_horn_intent("   "))


if __name__ == "__main__":
    unittest.main()
