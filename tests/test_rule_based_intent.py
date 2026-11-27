"""Comprehensive demonstration: all eight intents, plus invalid/unknown cases.

Each success case is checked two ways: (1) the ``IntentResolver``'s own
``IntentResult`` fields, and (2) that ``raw_output`` round-trips cleanly
through the real ``JsonCommandExtractor`` to a ``valid=True``
``StructuredCommand`` -- proving the rule-based resolver's output always
actually satisfies the schema it claims to (docs/intent_schema.md Section 6).
"""

import unittest

from app.command.extractor import JsonCommandExtractor
from app.intent.rule_based import RuleBasedIntentResolver


class RuleBasedIntentResolverTest(unittest.TestCase):
    def setUp(self):
        self.resolver = RuleBasedIntentResolver()
        self.extractor = JsonCommandExtractor()

    def _resolve_and_extract(self, text):
        intent_result = self.resolver.resolve(text)
        command = self.extractor.extract(intent_result)
        return intent_result, command

    # ---- MOVE ------------------------------------------------------------

    def test_move_to_the_kitchen(self):
        intent_result, command = self._resolve_and_extract("move to the kitchen")
        self.assertEqual(intent_result.intent, "MOVE")
        self.assertEqual(intent_result.parameters, {"location": "kitchen"})
        self.assertEqual(intent_result.source, "rule")
        self.assertGreaterEqual(intent_result.confidence, 0.8)
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "MOVE")
        self.assertEqual(command.parameters, {"location": "kitchen"})

    def test_move_multi_word_location(self):
        _, command = self._resolve_and_extract("go to the living room")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "MOVE")
        self.assertEqual(command.parameters, {"location": "living_room"})

    # ---- STOP --------------------------------------------------------------

    def test_bare_stop(self):
        _, command = self._resolve_and_extract("stop")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "STOP")
        self.assertEqual(command.parameters, {})

    def test_halt_synonym(self):
        _, command = self._resolve_and_extract("halt")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "STOP")

    def test_stop_with_target(self):
        _, command = self._resolve_and_extract("stop moving")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "STOP")
        self.assertEqual(command.parameters, {"target": "moving"})

    # ---- TURN_ON -----------------------------------------------------------

    def test_turn_on_device_with_location(self):
        _, command = self._resolve_and_extract("turn on the living room light")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "TURN_ON")
        self.assertEqual(command.parameters, {"device": "light", "location": "living_room"})

    def test_turn_on_device_only(self):
        _, command = self._resolve_and_extract("switch on the fan")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "TURN_ON")
        self.assertEqual(command.parameters, {"device": "fan"})

    def test_turn_on_with_explicit_in_location(self):
        _, command = self._resolve_and_extract("turn on the light in the kitchen")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "TURN_ON")
        self.assertEqual(command.parameters, {"device": "light", "location": "kitchen"})

    # ---- TURN_OFF ----------------------------------------------------------

    def test_turn_off_device_only(self):
        _, command = self._resolve_and_extract("turn off the fan")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "TURN_OFF")
        self.assertEqual(command.parameters, {"device": "fan"})

    def test_turn_off_with_location(self):
        _, command = self._resolve_and_extract("turn off the light in the kitchen")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "TURN_OFF")
        self.assertEqual(command.parameters, {"device": "light", "location": "kitchen"})

    # ---- SET_VALUE -----------------------------------------------------------

    def test_set_value_percent(self):
        _, command = self._resolve_and_extract("set the living room light to 50 percent")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "SET_VALUE")
        self.assertEqual(
            command.parameters, {"device": "light", "location": "living_room", "value": 50, "unit": "percent"}
        )

    def test_set_value_bare_string(self):
        _, command = self._resolve_and_extract("set the fan to on")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "SET_VALUE")
        self.assertEqual(command.parameters, {"device": "fan", "value": "on"})

    def test_set_value_plain_number(self):
        _, command = self._resolve_and_extract("set the thermostat to 3")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "SET_VALUE")
        self.assertEqual(command.parameters, {"device": "thermostat", "value": 3})

    # ---- HORN_ON / HORN_STOP ------------------------------------------------

    def test_horn_on(self):
        _, command = self._resolve_and_extract("horn on")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "HORN_ON")
        self.assertEqual(command.parameters, {"device": "speaker"})

    def test_make_some_noise_is_horn_on(self):
        _, command = self._resolve_and_extract("make some noise")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "HORN_ON")

    def test_mute_is_horn_stop(self):
        _, command = self._resolve_and_extract("mute")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "HORN_STOP")
        self.assertEqual(command.parameters, {"device": "speaker"})

    def test_horn_off_is_horn_stop(self):
        _, command = self._resolve_and_extract("horn off")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "HORN_STOP")

    # ---- UNKNOWN / invalid ---------------------------------------------------

    def test_unrelated_chatter_is_unknown_with_zero_confidence(self):
        intent_result, command = self._resolve_and_extract("what's the weather like")
        self.assertEqual(intent_result.intent, "UNKNOWN")
        self.assertEqual(intent_result.confidence, 0.0)
        self.assertTrue(command.valid)  # semantic UNKNOWN is still schema-valid
        self.assertEqual(command.intent, "UNKNOWN")
        self.assertEqual(command.parameters, {"reason": "not a supported command"})

    def test_command_shaped_but_unresolvable_is_unknown(self):
        """'turn on' alone has a command verb but no device -- still UNKNOWN."""

        intent_result, command = self._resolve_and_extract("turn on")
        self.assertEqual(intent_result.intent, "UNKNOWN")
        self.assertEqual(intent_result.confidence, 0.0)
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "UNKNOWN")

    def test_empty_text_is_unknown(self):
        intent_result, command = self._resolve_and_extract("")
        self.assertEqual(intent_result.intent, "UNKNOWN")
        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "UNKNOWN")

    def test_set_without_to_is_unknown(self):
        intent_result, command = self._resolve_and_extract("set")
        self.assertEqual(intent_result.intent, "UNKNOWN")
        self.assertTrue(command.valid)

    def test_low_confidence_is_exactly_zero_for_unknown(self):
        """Confidence 0.0 on UNKNOWN is what triggers FallbackIntentResolver's threshold."""

        intent_result = self.resolver.resolve("play some music")
        self.assertEqual(intent_result.confidence, 0.0)

    def test_all_eight_intents_reachable(self):
        phrases = {
            "MOVE": "move to the kitchen",
            "STOP": "stop",
            "TURN_ON": "turn on the light",
            "TURN_OFF": "turn off the light",
            "SET_VALUE": "set the fan to 3",
            "HORN_ON": "horn on",
            "HORN_STOP": "mute",
            "UNKNOWN": "sing me a song",
        }
        for expected_intent, text in phrases.items():
            with self.subTest(text=text):
                _, command = self._resolve_and_extract(text)
                self.assertEqual(command.intent, expected_intent)
                self.assertTrue(command.valid)


if __name__ == "__main__":
    unittest.main()
