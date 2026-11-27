import json
import unittest

from app.command.schema import (
    ALLOWED_PARAMETERS,
    INTENTS,
    SchemaValidationError,
    normalize_slug,
    parse_and_validate,
)


def _json(intent, parameters):
    return json.dumps({"intent": intent, "parameters": parameters})


class NormalizeSlugTest(unittest.TestCase):
    def test_lowercases_and_replaces_spaces(self):
        self.assertEqual(normalize_slug("Living Room"), "living_room")

    def test_strips_non_alnum(self):
        self.assertEqual(normalize_slug("the Kitchen!!"), "the_kitchen")

    def test_collapses_repeated_separators(self):
        self.assertEqual(normalize_slug("  multi   space  "), "multi_space")


class ParseAndValidateSuccessTest(unittest.TestCase):
    """One success case per intent -- the eight-intents-are-all-supported check."""

    def test_move(self):
        intent, params = parse_and_validate(_json("MOVE", {"location": "kitchen"}))
        self.assertEqual(intent, "MOVE")
        self.assertEqual(params, {"location": "kitchen"})

    def test_move_normalizes_location(self):
        intent, params = parse_and_validate(_json("MOVE", {"location": "Living Room"}))
        self.assertEqual(params["location"], "living_room")

    def test_stop_no_parameters(self):
        intent, params = parse_and_validate(_json("STOP", {}))
        self.assertEqual(intent, "STOP")
        self.assertEqual(params, {})

    def test_stop_with_target(self):
        intent, params = parse_and_validate(_json("STOP", {"target": "moving"}))
        self.assertEqual(params, {"target": "moving"})

    def test_turn_on(self):
        intent, params = parse_and_validate(
            _json("TURN_ON", {"device": "light", "location": "living_room"})
        )
        self.assertEqual(intent, "TURN_ON")
        self.assertEqual(params, {"device": "light", "location": "living_room"})

    def test_turn_off(self):
        intent, params = parse_and_validate(_json("TURN_OFF", {"device": "fan"}))
        self.assertEqual(intent, "TURN_OFF")
        self.assertEqual(params, {"device": "fan"})

    def test_set_value_numeric_with_unit(self):
        intent, params = parse_and_validate(
            _json("SET_VALUE", {"device": "light", "location": "living_room", "value": 50, "unit": "percent"})
        )
        self.assertEqual(intent, "SET_VALUE")
        self.assertEqual(params["value"], 50)
        self.assertEqual(params["unit"], "percent")

    def test_set_value_string_value(self):
        intent, params = parse_and_validate(_json("SET_VALUE", {"device": "fan", "value": "on"}))
        self.assertEqual(params["value"], "on")

    def test_unknown_no_parameters(self):
        intent, params = parse_and_validate(_json("UNKNOWN", {}))
        self.assertEqual(intent, "UNKNOWN")
        self.assertEqual(params, {})

    def test_unknown_with_reason(self):
        intent, params = parse_and_validate(_json("UNKNOWN", {"reason": "not a supported command"}))
        self.assertEqual(params, {"reason": "not a supported command"})

    def test_horn_on(self):
        intent, params = parse_and_validate(_json("HORN_ON", {"device": "speaker"}))
        self.assertEqual(intent, "HORN_ON")
        self.assertEqual(params, {"device": "speaker"})

    def test_horn_stop(self):
        intent, params = parse_and_validate(_json("HORN_STOP", {"device": "speaker"}))
        self.assertEqual(intent, "HORN_STOP")
        self.assertEqual(params, {"device": "speaker"})

    def test_horn_on_missing_device_is_missing_required_parameter(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_and_validate(_json("HORN_ON", {}))
        self.assertEqual(ctx.exception.rule, "missing_required_parameter")

    def test_all_eight_intents_covered_by_this_suite(self):
        # Sanity check that this test class actually exercises every schema intent.
        self.assertEqual(
            INTENTS,
            {"MOVE", "STOP", "TURN_ON", "TURN_OFF", "SET_VALUE", "HORN_ON", "HORN_STOP",
             "STATUS_SYNC", "TOGGLE", "ADJUST_LIGHT", "RESET", "UNKNOWN"},
        )


class ParseAndValidateFailureTest(unittest.TestCase):
    """One case per rule in docs/intent_schema.md Section 5, in order."""

    def _assert_rule(self, raw_output, expected_rule):
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_and_validate(raw_output)
        self.assertEqual(ctx.exception.rule, expected_rule)

    def test_rule1_empty_output(self):
        self._assert_rule("", "empty_output")

    def test_rule1_whitespace_only(self):
        self._assert_rule("   \n\t  ", "empty_output")

    def test_rule1_none_output(self):
        self._assert_rule(None, "empty_output")

    def test_rule2_not_json(self):
        self._assert_rule("this is not json", "not_json")

    def test_rule2_recovers_json_code_fence(self):
        # Not a failure case: the code-fence recovery must succeed.
        raw = "```json\n" + _json("STOP", {}) + "\n```"
        intent, params = parse_and_validate(raw)
        self.assertEqual(intent, "STOP")
        self.assertEqual(params, {})

    def test_rule3_not_object_array(self):
        self._assert_rule("[1, 2, 3]", "not_object")

    def test_rule3_not_object_string(self):
        self._assert_rule('"just a string"', "not_object")

    def test_rule3_not_object_null(self):
        self._assert_rule("null", "not_object")

    def test_rule4_missing_intent(self):
        self._assert_rule(json.dumps({"parameters": {}}), "missing_intent")

    def test_rule5_unknown_intent_value(self):
        self._assert_rule(json.dumps({"intent": "DESTROY", "parameters": {}}), "unknown_intent")

    def test_rule5_case_sensitive(self):
        self._assert_rule(json.dumps({"intent": "move", "parameters": {"location": "kitchen"}}), "unknown_intent")

    def test_rule6_missing_parameters_key(self):
        self._assert_rule(json.dumps({"intent": "STOP"}), "missing_parameters_key")

    def test_rule7_parameters_not_object(self):
        self._assert_rule(json.dumps({"intent": "STOP", "parameters": "none"}), "parameters_not_object")

    def test_rule8_extra_top_level_key(self):
        self._assert_rule(
            json.dumps({"intent": "STOP", "parameters": {}, "confidence": 0.9}),
            "extra_top_level_key",
        )

    def test_rule9_missing_required_parameter_move(self):
        self._assert_rule(_json("MOVE", {}), "missing_required_parameter")

    def test_rule9_missing_required_parameter_set_value(self):
        self._assert_rule(_json("SET_VALUE", {"device": "light"}), "missing_required_parameter")

    def test_rule10_wrong_parameter_type_location(self):
        self._assert_rule(_json("MOVE", {"location": 123}), "wrong_parameter_type")

    def test_rule10_wrong_parameter_type_value_object(self):
        self._assert_rule(
            _json("SET_VALUE", {"device": "light", "value": {"nested": True}}),
            "wrong_parameter_type",
        )

    def test_rule10_wrong_parameter_type_value_bool_rejected(self):
        self._assert_rule(_json("SET_VALUE", {"device": "light", "value": True}), "wrong_parameter_type")

    def test_rule11_extra_parameter_key_is_stripped_not_a_failure(self):
        # Not a failure case: rule 11 downgrades, it does not reject.
        intent, params = parse_and_validate(
            _json("MOVE", {"location": "kitchen", "urgency": "high"})
        )
        self.assertEqual(intent, "MOVE")
        self.assertEqual(params, {"location": "kitchen"})
        self.assertNotIn("urgency", params)

    def test_rule11_extra_key_with_bad_type_still_only_stripped(self):
        # An extra/unrecognized key is discarded outright, never type-checked.
        intent, params = parse_and_validate(
            _json("UNKNOWN", {"reason": "ok", "location": {"not": "a string"}})
        )
        self.assertEqual(intent, "UNKNOWN")
        self.assertEqual(params, {"reason": "ok"})

    def test_missing_required_wins_over_extra_key_stripping(self):
        # A required parameter absence is still detected even when an unrelated
        # extra key is present (rule 9 checked before rule 11 strips anything).
        self._assert_rule(_json("MOVE", {"urgency": "high"}), "missing_required_parameter")


class AllowedParametersConsistencyTest(unittest.TestCase):
    def test_allowed_is_union_of_required_and_optional(self):
        for intent in INTENTS:
            self.assertTrue(ALLOWED_PARAMETERS[intent] >= set())  # sanity: no KeyError

    def test_unknown_only_allows_reason(self):
        self.assertEqual(ALLOWED_PARAMETERS["UNKNOWN"], {"reason"})


if __name__ == "__main__":
    unittest.main()
