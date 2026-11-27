"""Tests for the SLM seam: MockSLMBackend, SLMIntentResolver, FallbackIntentResolver.

No real SLM, no pyneat import anywhere in this file or the modules it
exercises (docs/design.md Section 6.6 applies to the whole SLM path, not just
ASR: nothing here touches the MLA).
"""

import json
import unittest

from app.command.extractor import JsonCommandExtractor
from app.errors import SLMError
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.intent.slm import INTENT_SYSTEM_PROMPT, SLMIntentResolver
from app.slm.mock import MockSLMBackend
from app.types import IntentResult


class MockSLMBackendTest(unittest.TestCase):
    def test_default_response_is_unknown_json(self):
        backend = MockSLMBackend()
        raw = backend.generate("Command: whatever")
        parsed = json.loads(raw)
        self.assertEqual(parsed["intent"], "UNKNOWN")

    def test_responses_queue_returned_in_order(self):
        backend = MockSLMBackend(responses=["first", "second"])
        self.assertEqual(backend.generate("a"), "first")
        self.assertEqual(backend.generate("b"), "second")

    def test_response_fn_receives_prompt(self):
        backend = MockSLMBackend(response_fn=lambda prompt: f"echo:{prompt}")
        self.assertEqual(backend.generate("hello"), "echo:hello")

    def test_fail_mode_raises_slm_error(self):
        backend = MockSLMBackend(fail=True)
        with self.assertRaises(SLMError):
            backend.generate("anything")

    def test_calls_are_recorded(self):
        backend = MockSLMBackend()
        backend.generate("Command: stop", system_prompt="SYS", max_new_tokens=64)
        self.assertEqual(backend.calls, [("Command: stop", "SYS", 64)])


class SLMIntentResolverTest(unittest.TestCase):
    def test_uses_intent_system_prompt(self):
        backend = MockSLMBackend(responses=[json.dumps({"intent": "STOP", "parameters": {}})])
        resolver = SLMIntentResolver(backend)
        resolver.resolve("stop please")
        self.assertEqual(backend.calls[0][1], INTENT_SYSTEM_PROMPT)

    def test_prompt_includes_command_text(self):
        backend = MockSLMBackend(responses=[json.dumps({"intent": "STOP", "parameters": {}})])
        resolver = SLMIntentResolver(backend)
        resolver.resolve("stop please")
        self.assertIn("stop please", backend.calls[0][0])

    def test_valid_json_gives_high_confidence(self):
        raw = json.dumps({"intent": "MOVE", "parameters": {"location": "kitchen"}})
        backend = MockSLMBackend(responses=[raw])
        resolver = SLMIntentResolver(backend)
        result = resolver.resolve("go to the kitchen please")
        self.assertEqual(result.intent, "MOVE")
        self.assertEqual(result.source, "slm")
        self.assertGreaterEqual(result.confidence, 0.8)
        self.assertEqual(result.raw_output, raw)

    def test_garbage_output_gives_zero_confidence_not_a_crash(self):
        backend = MockSLMBackend(responses=["not json at all"])
        resolver = SLMIntentResolver(backend)
        result = resolver.resolve("anything")
        self.assertEqual(result.intent, "UNKNOWN")
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.source, "slm")
        self.assertEqual(result.raw_output, "not json at all")

    def test_unrecognized_intent_value_gives_zero_confidence(self):
        raw = json.dumps({"intent": "DESTROY", "parameters": {}})
        backend = MockSLMBackend(responses=[raw])
        resolver = SLMIntentResolver(backend)
        result = resolver.resolve("anything")
        self.assertEqual(result.confidence, 0.0)

    def test_does_not_run_full_schema_validation_itself(self):
        """An extra top-level key would fail CommandExtractor but is not this
        resolver's concern -- it only checks 'intent' is recognized JSON."""

        raw = json.dumps({"intent": "MOVE", "parameters": {"location": "kitchen"}, "confidence": 0.9})
        backend = MockSLMBackend(responses=[raw])
        resolver = SLMIntentResolver(backend)
        result = resolver.resolve("move to the kitchen")
        # Lightweight parse still reports high confidence...
        self.assertGreaterEqual(result.confidence, 0.8)
        # ...but CommandExtractor is the one that actually rejects the extra key.
        command = JsonCommandExtractor().extract(result)
        self.assertFalse(command.valid)
        self.assertIn("extra_top_level_key", command.error)

    def test_backend_error_propagates_uncaught(self):
        """SLMIntentResolver does not catch SLMError -- FallbackIntentResolver does."""

        backend = MockSLMBackend(fail=True)
        resolver = SLMIntentResolver(backend)
        with self.assertRaises(SLMError):
            resolver.resolve("anything")


class FallbackIntentResolverTest(unittest.TestCase):
    def test_confident_primary_short_circuits_secondary(self):
        primary = RuleBasedIntentResolver()
        secondary_backend = MockSLMBackend()
        secondary = SLMIntentResolver(secondary_backend)
        fallback = FallbackIntentResolver(primary, secondary, min_confidence=0.8)

        result = fallback.resolve("move to the kitchen")

        self.assertEqual(result.source, "rule")
        self.assertEqual(secondary_backend.calls, [])  # never invoked

    def test_low_confidence_primary_triggers_secondary(self):
        primary = RuleBasedIntentResolver()
        raw = json.dumps({"intent": "MOVE", "parameters": {"location": "porch"}})
        secondary_backend = MockSLMBackend(responses=[raw])
        secondary = SLMIntentResolver(secondary_backend)
        fallback = FallbackIntentResolver(primary, secondary, min_confidence=0.8)

        result = fallback.resolve("could you please head on over to the porch")

        self.assertEqual(result.source, "slm")
        self.assertEqual(len(secondary_backend.calls), 1)
        self.assertEqual(result.intent, "MOVE")
        self.assertEqual(result.parameters, {"location": "porch"})

    def test_secondary_failure_degrades_to_unknown_not_a_crash(self):
        primary = RuleBasedIntentResolver()
        secondary_backend = MockSLMBackend(fail=True)
        secondary = SLMIntentResolver(secondary_backend)
        fallback = FallbackIntentResolver(primary, secondary, min_confidence=0.8)

        result = fallback.resolve("some ambiguous phrase")

        self.assertEqual(result.intent, "UNKNOWN")
        self.assertEqual(result.source, "slm_error")
        self.assertEqual(result.confidence, 0.0)
        self.assertIsNone(result.raw_output)

    def test_end_to_end_fallback_through_extractor(self):
        primary = RuleBasedIntentResolver()
        raw = json.dumps({"intent": "SET_VALUE", "parameters": {"device": "thermostat", "value": 21}})
        secondary = SLMIntentResolver(MockSLMBackend(responses=[raw]))
        fallback = FallbackIntentResolver(primary, secondary, min_confidence=0.8)
        extractor = JsonCommandExtractor()

        intent_result = fallback.resolve("could you please make it warmer, around 21")
        command = extractor.extract(intent_result)

        self.assertTrue(command.valid)
        self.assertEqual(command.intent, "SET_VALUE")
        self.assertEqual(command.source, "slm")

    def test_secondary_failure_is_still_schema_valid_unknown_via_extractor(self):
        primary = RuleBasedIntentResolver()
        secondary = SLMIntentResolver(MockSLMBackend(fail=True))
        fallback = FallbackIntentResolver(primary, secondary, min_confidence=0.8)
        extractor = JsonCommandExtractor()

        intent_result = fallback.resolve("some ambiguous phrase")
        command = extractor.extract(intent_result)

        self.assertFalse(command.valid)  # raw_output is None -> empty_output rule fires
        self.assertEqual(command.intent, "UNKNOWN")
        self.assertEqual(command.source, "slm_error")


if __name__ == "__main__":
    unittest.main()
