import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.command.extractor import JsonCommandExtractor
from app.command.recognizer import RuleBasedCommandRecognizer
from app.intent.cockpit_slm import CockpitRuleResolver, CockpitSLMResolver
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.output.console_sink import ConsoleCommandSink
from app.pipeline.cockpit_state import CockpitState
from app.pipeline.pipeline import SpeechCommandPipeline
from app.slm.mock import MockSLMBackend
from app.types import Transcript


def pipeline(backend, language="en", state_file=None):
    primary = CockpitRuleResolver(RuleBasedIntentResolver())
    return SpeechCommandPipeline(
        RuleBasedCommandRecognizer(),
        FallbackIntentResolver(primary, CockpitSLMResolver(backend, language)),
        JsonCommandExtractor(), ConsoleCommandSink(io.StringIO()),
        cockpit_only=True, resolve_unrecognized=True, cockpit_state=CockpitState(state_file),
    )


def say(pipe, text):
    return pipe.handle(Transcript(text="Hey James, " + text, language="en", source="asr"))


class CockpitFallbackTest(unittest.TestCase):
    def test_joined_english_words_are_resolved_without_slm(self):
        backend = MockSLMBackend()
        pipe = pipeline(backend)
        for text in ("front light on", "frontlight on", "turn on the frontlight"):
            with self.subTest(text=text):
                result = say(pipe, text)
                self.assertEqual(result.intent, "TURN_ON")
                self.assertEqual(result.statuses["front_light"], "on")
        self.assertEqual(backend.calls, [])

    def test_headlight_turn_on_variants_use_rules_and_save_front_status(self):
        for phrase in ("turn on the headlight", "turn on the head light", "TURN ON THE HEADLIGHT!"):
            with self.subTest(phrase=phrase), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "state.json"
                backend = MockSLMBackend()
                pipe = pipeline(backend, state_file=path)
                say(pipe, "interior light on")
                say(pipe, "horn")
                result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "TURN_ON")
                self.assertEqual(result.parameters, {"device": "front_light"})
                self.assertEqual(result.statuses, {"front_light": "on", "interior_light": "on", "horn": "on"})
                self.assertEqual(result.source, "rule")
                self.assertEqual(json.loads(path.read_text()), result.statuses)
                self.assertEqual(backend.calls, [])

    def test_headlight_rule_does_not_match_negated_or_compound_requests(self):
        from app.command.forklift import match_forklift_command
        for phrase in ("do not turn on the headlight", "turn on the headlight and horn",
                       "turn off the headlight", "is the headlight on"):
            with self.subTest(phrase=phrase):
                self.assertIsNone(match_forklift_command(phrase))

    def test_german_reference_commands_resolve_deterministically(self):
        backend = MockSLMBackend()
        pipe = pipeline(backend, "de")
        for text, intent, device, state in (
            ("Frontlicht an", "TURN_ON", "front_light", "on"),
            ("Fernlicht", "SET_VALUE", "front_light", "full"),
            ("Innenlicht an", "TURN_ON", "interior_light", "on"),
            ("Hupe", "HORN_ON", "horn", "on"),
            ("Frontlicht abgleichen, aus", "STATUS_SYNC", "front_light", "off"),
            ("Innenbeleuchtung synchronisieren, an", "STATUS_SYNC", "interior_light", "on"),
        ):
            with self.subTest(text=text):
                result = say(pipe, text)
                self.assertEqual(result.intent, intent)
                self.assertEqual(result.statuses[device], state)
        self.assertEqual(backend.calls, [])

    def test_unrecognized_shape_reaches_slm_and_publishes_grounded_result(self):
        backend = MockSLMBackend(responses=["front_on"])
        pipe = pipeline(backend)
        result = say(pipe, "please turn the frontlight on")
        self.assertEqual(result.intent, "TURN_ON")
        self.assertEqual(result.source, "slm")
        self.assertEqual(result.statuses["front_light"], "on")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("please turn the frontlight on", backend.calls[0][0])

    def test_english_status_queries_return_snapshot_without_slm(self):
        backend = MockSLMBackend()
        pipe = pipeline(backend)
        say(pipe, "high beam")
        say(pipe, "interior light on")
        say(pipe, "horn")
        expected = pipe.cockpit_statuses()
        for phrase in ("What is the Status?", "Report me the Status?"):
            with self.subTest(phrase=phrase):
                result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "STATUS_SYNC")
                self.assertEqual(result.parameters, {})
                self.assertEqual(result.statuses, expected)
                self.assertEqual(result.source, "rule")
                self.assertEqual(pipe.cockpit_statuses(), expected)
        self.assertEqual(backend.calls, [])

    def test_recent_status_requests_use_slm_and_do_not_change_state(self):
        for phrase in ("was ist das Status?", "give me the status.", "update me the status."):
            with self.subTest(phrase=phrase):
                backend = MockSLMBackend(responses=["STATUS"])
                pipe = pipeline(backend)
                say(pipe, "high beam")
                say(pipe, "interior light on")
                say(pipe, "horn")
                before = pipe.cockpit_statuses()
                with patch.object(pipe._cockpit_state, "_save") as save:
                    result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "STATUS_SYNC")
                self.assertEqual(result.parameters, {})
                self.assertEqual(result.statuses, before)
                self.assertEqual(result.source, "slm")
                save.assert_not_called()
                self.assertEqual(len(backend.calls), 1)

    def test_recent_global_resets_use_slm_and_persist_off_state(self):
        for phrase in ("reset all the functions.", "reset everything."):
            with self.subTest(phrase=phrase), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "state.json"
                pipe = pipeline(MockSLMBackend(responses=["RESET"]), state_file=path)
                say(pipe, "high beam")
                say(pipe, "interior light on")
                say(pipe, "horn")
                result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "RESET")
                self.assertEqual(result.source, "slm")
                expected = {"front_light": "off", "interior_light": "off", "horn": "off"}
                self.assertEqual(result.statuses, expected)
                self.assertEqual(json.loads(path.read_text()), expected)

    def test_status_reset_grounding_rejects_misclassification_and_ambiguous_text(self):
        cases = (("do not reset everything", "RESET"), ("reset the horn only", "RESET"),
                 ("reset everything?", "RESET"), ("reset all functions except horn", "RESET"),
                 ("update the status to on", "STATUS"), ("what is the weather", "STATUS"),
                 ("don't give me the status", "STATUS"), ("give me the status and reset", "STATUS"),
                 ("es ist zu breit, outside.", "front_off"), ("Hörn auf!", "horn_off"),
                 ("hunk hunk!", "horn_on"))
        for phrase, response in cases:
            with self.subTest(phrase=phrase, response=response):
                self.assertEqual(CockpitSLMResolver(MockSLMBackend(responses=[response])).resolve(phrase).intent,
                                 "UNKNOWN")

    def test_recent_ignored_interior_and_cabin_light_transcripts(self):
        backend = MockSLMBackend(responses=["interior_off", "interior_off"])
        pipe = pipeline(backend)
        for phrase in ("turn off the interior lights.", "turn off the cabin lights."):
            with self.subTest(phrase=phrase):
                say(pipe, "high beam")
                say(pipe, "interior light on")
                result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "TURN_OFF")
                self.assertEqual(result.parameters, {"device": "interior_light"})
                self.assertEqual(result.statuses["interior_light"], "off")
                self.assertEqual(result.statuses["front_light"], "full")
                self.assertEqual(result.source, "slm")
        self.assertEqual(len(backend.calls), 2)

    def test_full_beam_asr_transcript_sets_front_light_full(self):
        backend = MockSLMBackend()
        result = say(pipeline(backend), "full beam.")
        self.assertEqual(result.intent, "SET_VALUE")
        self.assertEqual(result.parameters, {"device": "front_light", "value": "full"})
        self.assertEqual(result.statuses["front_light"], "full")
        self.assertEqual(result.source, "rule")
        self.assertEqual(backend.calls, [])

    def test_new_light_aliases_do_not_match_extra_or_negated_requests(self):
        from app.command.forklift import match_forklift_command
        for phrase in ("do not turn off the cabin lights", "turn off the cabin lights and horn",
                       "the cabin lights are bright", "full beam lights off"):
            with self.subTest(phrase=phrase):
                self.assertIsNone(match_forklift_command(phrase))

    def test_german_language_is_passed_to_slm(self):
        backend = MockSLMBackend(responses=["front_on"])
        result = say(pipeline(backend, "de"), "schalte bitte das Frontlicht an")
        self.assertEqual(result.intent, "TURN_ON")
        self.assertIn("schalte bitte das Frontlicht an", backend.calls[0][0])

    def test_dynamic_light_paraphrases_and_grounded_safety_checks(self):
        cases = (
            ("please switch off the overhead lights in the cab", "interior_off", "TURN_OFF", "interior_light"),
            ("please deactivate the cabin lamps", "interior_off", "TURN_OFF", "interior_light"),
            ("mach das licht in der kabine aus", "interior_off", "TURN_OFF", "interior_light"),
            ("please enable the headlights", "front_on", "TURN_ON", "front_light"),
        )
        for text, response, intent, device in cases:
            with self.subTest(text=text):
                backend = MockSLMBackend(responses=[response])
                pipe = pipeline(backend)
                result = say(pipe, text)
                self.assertIsNotNone(result)
                self.assertEqual((result.intent, result.parameters["device"], result.source), (intent, device, "slm"))
                self.assertEqual(len(backend.calls), 1)

        for text, response in (
            ("do not turn off the cabin lights", "interior_off"),
            ("don't turn off the cabin lights", "interior_off"),
            ("don’t turn off the cabin lights", "interior_off"),
            ("please switch off the cabin lights", "interior_on"),
            ("turn off the cabin lights and honk", "interior_off"),
            ("turn off the lights", "interior_off"),
            ("turn off the headlights", "interior_off"),
            ("if it is dark turn on the cabin light", "interior_on"),
            ("synchronize the cabin lights, off", "interior_off"),
            ("turn off the cabin lights", "interior_off and horn_on"),
        ):
            with self.subTest(text=text, response=response):
                result = CockpitSLMResolver(MockSLMBackend(responses=[response])).resolve(text)
                self.assertEqual(result.intent, "UNKNOWN")
                self.assertEqual(result.slm_output, response)
                self.assertIn(result.slm_rejection_reason, {"unknown_or_invalid_label", "ungrounded_or_ambiguous"})

    def test_dynamic_horn_commands_use_slm_and_update_status(self):
        cases = (("could you sound the horn", "HORN_ON", "HORN_ON", "on"),
                 ("please stop the horn", "HORN_OFF", "HORN_STOP", "off"),
                 ("bitte die Hupe einschalten", "HORN_ON", "HORN_ON", "on"),
                 ("bitte die Hupe stoppen", "HORN_OFF", "HORN_STOP", "off"))
        for text, response, intent, state in cases:
            with self.subTest(text=text):
                backend = MockSLMBackend(responses=[response])
                pipe = pipeline(backend)
                result = say(pipe, text)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, intent)
                self.assertEqual(result.parameters, {"device": "speaker"})
                self.assertEqual(result.statuses["horn"], state)
                self.assertEqual(result.source, "slm")
                self.assertIn("Classify the horn command", backend.calls[0][0])

    def test_dynamic_horn_rejects_negated_conflicting_or_unrelated(self):
        for text, response in (("do not honk the horn", "HORN_ON"),
                               ("do not honk the horn", "HORN_OFF"),
                               ("please stop the horn", "HORN_ON"),
                               ("please sound the horn", "HORN_OFF"),
                               ("honk the horn and switch the lights off", "HORN_ON"),
                               ("tell me a joke", "HORN_ON")):
            with self.subTest(text=text, response=response):
                result = CockpitSLMResolver(MockSLMBackend(responses=[response])).resolve(text)
                self.assertEqual(result.intent, "UNKNOWN")

    def test_darkness_request_uses_slm_and_turns_on_front_light(self):
        for language, text in (("en", "it's too dark"), ("en", "it is too dark"),
                               ("de", "es ist zu dunkel")):
            with self.subTest(text=text):
                backend = MockSLMBackend(responses=["TOO_DARK"])
                pipe = pipeline(backend, language)
                with patch("app.intent.fallback.perf_counter_ns", side_effect=[1000000, 3500000]):
                    result = say(pipe, text)
                self.assertEqual(result.intent, "TURN_ON")
                self.assertEqual(result.parameters, {"device": "front_light"})
                self.assertEqual(result.statuses["front_light"], "on")
                self.assertEqual(result.source, "slm")
                self.assertEqual(result.slm_time_ms, 2.5)
                payload = json.loads(pipe._sink._stream.getvalue().removeprefix("\033[2J\033[H"))
                self.assertEqual(payload["slm_time_ms"], 2.5)
                self.assertEqual(len(backend.calls), 1)

    def test_front_complaints_step_through_all_levels(self):
        dark_phrases = ("it is too dark", "it is too dark outside", "visibility is low", "I cannot see anything")
        bright_phrases = ("lights are blinding me",)
        for phrase in dark_phrases:
            for start, expected in (("off", "on"), ("on", "full"), ("full", "full")):
                with self.subTest(phrase=phrase, start=start):
                    backend = MockSLMBackend(responses=["TOO_DARK"])
                    pipe = pipeline(backend)
                    say(pipe, "synchronize front light, " + start)
                    result = say(pipe, phrase)
                    self.assertIsNotNone(result)
                    self.assertEqual(result.statuses["front_light"], expected)
                    self.assertEqual(result.intent, "TURN_ON" if expected == "on" else "SET_VALUE")
                    self.assertEqual(result.source, "slm")
                    self.assertIsNotNone(result.slm_time_ms)
        for phrase in bright_phrases:
            for start, expected in (("off", "off"), ("on", "off"), ("full", "on")):
                with self.subTest(phrase=phrase, start=start):
                    backend = MockSLMBackend(responses=["TOO_BRIGHT"])
                    pipe = pipeline(backend)
                    say(pipe, "synchronize front light, " + start)
                    result = say(pipe, phrase)
                    self.assertIsNotNone(result)
                    self.assertEqual(result.statuses["front_light"], expected)
                    self.assertEqual(result.intent, "TURN_ON" if expected == "on" else "TURN_OFF")

    def test_cabin_complaints_do_not_change_front_light(self):
        cases = (
            ("it is too dark in the cabin", "TOO_DARK", "on"),
            ("cabin is too dark", "TOO_DARK", "on"),
            ("cannot see anything in cabin", "TOO_DARK", "on"),
            ("I cannot see anything in cabin", "TOO_DARK", "on"),
            ("it is too bright in the cabin", "TOO_BRIGHT", "off"),
            ("cabin is too bright", "TOO_BRIGHT", "off"),
            ("cabin lights are blinding me", "TOO_BRIGHT", "off"),
        )
        for phrase, label, expected in cases:
            with self.subTest(phrase=phrase):
                pipe = pipeline(MockSLMBackend(responses=[label]))
                say(pipe, "high beam")
                result = say(pipe, phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.parameters, {"device": "interior_light"})
                self.assertEqual(result.statuses["interior_light"], expected)
                self.assertEqual(result.statuses["front_light"], "full")

    def test_rhetorical_brightness_question_uses_current_front_light_state(self):
        for start, expected, intent in (("on", "off", "TURN_OFF"),
                                        ("full", "on", "TURN_ON"),
                                        ("off", "off", "TURN_OFF")):
            with self.subTest(start=start):
                backend = MockSLMBackend(responses=["TOO_BRIGHT"])
                pipe = pipeline(backend)
                say(pipe, "synchronize front light, " + start)
                result = say(pipe, "isn't it too bright in here?")
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, intent)
                self.assertEqual(result.parameters, {"device": "front_light"})
                self.assertEqual(result.statuses["front_light"], expected)
                self.assertEqual(result.source, "slm")
                self.assertIsNotNone(result.slm_time_ms)
                self.assertIn("isn't it too bright in here?", backend.calls[0][0])

    def test_explicit_too_bright_turns_front_light_off_from_any_level(self):
        for phrase in ("it's too bright.", "it is too bright", "IT’S TOO BRIGHT!",
                   "it's bright outside", "it's too bright outside.", "it is too bright outside"):
            for start in ("off", "on", "full"):
                with self.subTest(phrase=phrase, start=start):
                    pipe = pipeline(MockSLMBackend(responses=["TOO_BRIGHT"]))
                    say(pipe, "synchronize front light, " + start)
                    result = say(pipe, phrase)
                    self.assertIsNotNone(result)
                    self.assertEqual(result.intent, "TURN_OFF")
                    self.assertEqual(result.parameters, {"device": "front_light"})
                    self.assertEqual(result.statuses["front_light"], "off")
                    self.assertEqual(result.source, "slm")

    def test_rhetorical_darkness_question_turns_on_or_increases_front_light(self):
        for phrase in ("isn't it too dark here?", "isn’t it too dark in here?"):
            for start, expected in (("off", "on"), ("on", "full"), ("full", "full")):
                with self.subTest(phrase=phrase, start=start):
                    pipe = pipeline(MockSLMBackend(responses=["TOO_DARK"]))
                    say(pipe, "synchronize front light, " + start)
                    result = say(pipe, phrase)
                    self.assertIsNotNone(result)
                    self.assertEqual(result.statuses["front_light"], expected)
                    self.assertEqual(result.intent, "TURN_ON" if expected == "on" else "SET_VALUE")
                    self.assertEqual(result.source, "slm")

    def test_lighting_classifier_rejects_mismatch_and_uncertainty(self):
        for text, response in (("it is too bright", "TOO_DARK"),
                               ("it is too dark", "unknown"),
                               ("it is too dark in the cabin", "front_dark"),
                               ("it is not too dark", "TOO_DARK"),
                               ("it is not bright outside", "TOO_BRIGHT"),
                               ("it is too bright outside and dark in the cabin", "TOO_BRIGHT"),
                               ("if it is too dark", "TOO_DARK"),
                               ("is it too bright?", "TOO_BRIGHT"),
                               ("isn't it too bright in here or in the cabin?", "TOO_BRIGHT"),
                               ("isn't it not too bright in here?", "TOO_BRIGHT"),
                               ("what if it isn't too bright in here?", "TOO_BRIGHT"),
                               ("isn't it not too dark here?", "TOO_DARK"),
                               ("isn't it too dark here or in the cabin?", "TOO_DARK"),
                               ("it is too dark outside and too bright in the cabin", "TOO_DARK")):
            with self.subTest(text=text, response=response):
                self.assertEqual(CockpitSLMResolver(MockSLMBackend(responses=[response])).resolve(text).intent,
                                 "UNKNOWN")

    def test_adjustment_uses_and_persists_restored_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            first = pipeline(MockSLMBackend(), state_file=path)
            say(first, "front light on")
            second = pipeline(MockSLMBackend(responses=["TOO_DARK"]), state_file=path)
            result = say(second, "it is too dark")
            self.assertEqual(result.statuses["front_light"], "full")
            restored = pipeline(MockSLMBackend(), state_file=path)
            self.assertEqual(restored.cockpit_statuses()["front_light"], "full")

    def test_rule_only_output_has_na_slm_time(self):
        pipe = pipeline(MockSLMBackend())
        result = say(pipe, "front light on")
        self.assertIsNone(result.slm_time_ms)
        payload = json.loads(pipe._sink._stream.getvalue().removeprefix("\033[2J\033[H"))
        self.assertEqual(payload["slm_time_ms"], "NA")

    def test_unknown_invalid_and_ungrounded_responses_are_ignored(self):
        for text, response in (
            ("what is the weather", "front_on"),
            ("don't turn frontlight on", "front_on"),
            ("it is not too dark", "front_on"),
            ("the dark movie is good", "front_on"),
            ("it is too dark to turn the light off", "front_on"),
            ("please turn frontlight off", "front_on"),
            ("turn on the frontlight and interior light", "garbage"),
            ("tell me a joke", "unknown"),
            ("frontlight on", json.dumps({"intent": "RESET"})),
            ("synchronize front light off", "front_off"),
        ):
            with self.subTest(text=text, response=response):
                backend = MockSLMBackend(responses=[response])
                # Call the classifier directly so recognized rules cannot bypass this check.
                self.assertEqual(CockpitSLMResolver(backend).resolve(text).intent, "UNKNOWN")

    def test_slm_unknown_and_failure_are_ignored_without_publishing(self):
        for backend in (MockSLMBackend(responses=["unknown"]), MockSLMBackend(fail=True)):
            pipe = pipeline(backend)
            with self.assertLogs("app.intent", level="INFO") as logs:
                self.assertIsNone(say(pipe, "please do something"))
            self.assertTrue(any("SLM time:" in message for message in logs.output))
            self.assertEqual(pipe.cockpit_statuses()["front_light"], "off")

    def test_negated_rule_like_command_is_not_published(self):
        backend = MockSLMBackend(responses=["horn_on"])
        pipe = pipeline(backend)
        self.assertIsNone(say(pipe, "horn not"))
        self.assertEqual(pipe.cockpit_statuses()["horn"], "off")


if __name__ == "__main__":
    unittest.main()