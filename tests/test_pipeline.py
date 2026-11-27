import json
import unittest
from unittest.mock import patch

from app.command.extractor import JsonCommandExtractor
from app.command.recognizer import RuleBasedCommandRecognizer
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.intent.slm import SLMIntentResolver
from app.output.base import CommandSink
from app.pipeline.pipeline import SpeechCommandPipeline
from app.slm.mock import MockSLMBackend
from app.types import StructuredCommand, Transcript


class RecordingSink(CommandSink):
    def __init__(self):
        self.published = []

    def publish(self, command: StructuredCommand) -> None:
        self.published.append(command)


def _pipeline(sink=None, fallback=False, show_timing=False):
    sink = sink if sink is not None else RecordingSink()
    primary = RuleBasedIntentResolver()
    if fallback:
        secondary_backend = MockSLMBackend(
            responses=[json.dumps({"intent": "MOVE", "parameters": {"location": "porch"}})]
        )
        resolver = FallbackIntentResolver(primary, SLMIntentResolver(secondary_backend), min_confidence=0.8)
    else:
        resolver = primary
    pipeline = SpeechCommandPipeline(
        command_recognizer=RuleBasedCommandRecognizer(),
        intent_resolver=resolver,
        extractor=JsonCommandExtractor(),
        sink=sink,
        show_timing=show_timing,
    )
    return pipeline, sink


def _transcript(text, source="text"):
    return Transcript(text=text, language="en", source=source)


class SpeechCommandPipelineTest(unittest.TestCase):
    def test_recognized_command_publishes_structured_command(self):
        pipeline, sink = _pipeline()
        result = pipeline.handle(_transcript("james move to the kitchen"))

        self.assertEqual(len(sink.published), 1)
        self.assertIs(sink.published[0], result)
        self.assertTrue(result.valid)
        self.assertEqual(result.intent, "MOVE")
        self.assertEqual(result.parameters, {"location": "kitchen"})
        self.assertIsNone(result.parsing_time_ms)

    def test_timing_measures_keyword_through_extraction_in_milliseconds(self):
        pipeline, sink = _pipeline(show_timing=True)
        with patch("app.pipeline.pipeline.perf_counter_ns", side_effect=[1_000_000, 3_500_000]) as clock:
            result = pipeline.handle(_transcript("james move to the kitchen"))

        self.assertEqual(clock.call_count, 2)
        self.assertEqual(result.parsing_time_ms, 2.5)
        self.assertIs(sink.published[0], result)

    def test_timing_does_not_publish_unsupported_command(self):
        pipeline, sink = _pipeline(show_timing=True)
        self.assertIsNone(pipeline.handle(_transcript("james what's the weather like")))
        self.assertEqual(sink.published, [])

    def test_audio_timing_and_transcription_are_carried_to_command(self):
        pipeline, sink = _pipeline(show_timing=True)
        transcript = Transcript(
            text="james stop", language="en", source="asr",
            vad_processing_ms=1.25, transcription_time_ms=12.5,
        )
        result = pipeline.handle(transcript)
        self.assertEqual(result.vad_processing_ms, 1.25)
        self.assertEqual(result.transcription_time_ms, 12.5)
        self.assertEqual(result.transcription, "james stop")
        self.assertIs(sink.published[0], result)

    def test_unsupported_text_publishes_nothing(self):
        pipeline, sink = _pipeline()
        result = pipeline.handle(_transcript("james what's the weather like"))

        self.assertEqual(sink.published, [])
        self.assertIsNone(result)

    def test_prefilter_is_skipped_when_unrecognized_commands_are_resolved(self):
        pipeline, sink = _pipeline()
        pipeline._resolve_unrecognized = True
        with patch.object(pipeline._command_recognizer, "recognize", side_effect=AssertionError("unused prefilter")):
            result = pipeline.handle(_transcript("james move to the kitchen"))
        self.assertEqual(result.intent, "MOVE")
        self.assertIs(sink.published[0], result)

    def test_command_shaped_but_unresolvable_still_publishes_unknown(self):
        pipeline, sink = _pipeline()
        result = pipeline.handle(_transcript("james turn on"))

        self.assertEqual(len(sink.published), 1)
        self.assertTrue(result.valid)
        self.assertEqual(result.intent, "UNKNOWN")

    def test_ignored_transcript_publishes_nothing(self):
        pipeline, sink = _pipeline()
        ignored = Transcript(
            text="static noise", language="en", source="asr", ignored=True, ignored_reason="low_confidence"
        )
        result = pipeline.handle(ignored)

        self.assertEqual(sink.published, [])
        self.assertIsNone(result)

    def test_fallback_wired_end_to_end(self):
        pipeline, sink = _pipeline(fallback=True)
        # Command-shaped (contains "head", so CommandRecognizer passes it through)
        # but RuleBasedIntentResolver's MOVE pattern requires the phrase to
        # *start* with the verb, so this falls through to the mock SLM.
        result = pipeline.handle(_transcript("james could you please head over to the porch"))

        self.assertEqual(len(sink.published), 1)
        self.assertTrue(result.valid)
        self.assertEqual(result.intent, "MOVE")
        self.assertEqual(result.source, "slm")

    def test_all_eight_intents_through_the_full_pipeline(self):
        cases = {
            "james move to the kitchen": "MOVE",
            "james stop": "STOP",
            "james turn on the light": "TURN_ON",
            "james turn off the light": "TURN_OFF",
            "james set the fan to 3": "SET_VALUE",
            "james horn on": "HORN_ON",
            "james mute": "HORN_STOP",
            "james turn on": "UNKNOWN",  # command-shaped, unresolvable
        }
        for text, expected_intent in cases.items():
            with self.subTest(text=text):
                pipeline, sink = _pipeline()
                result = pipeline.handle(_transcript(text))
                self.assertIsNotNone(result)
                self.assertTrue(result.valid)
                self.assertEqual(result.intent, expected_intent)


if __name__ == "__main__":
    unittest.main()
