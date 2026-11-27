import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MOCK_SLM_CONFIG = str(_REPO_ROOT / "configs" / "with_mock_slm_fallback.yaml")
_RULE_ONLY_CONFIG = str(_REPO_ROOT / "configs" / "rule_only.yaml")

from app.__main__ import (
    build_intent_resolver,
    build_pipeline,
    build_transcript_source,
    parse_args,
    run,
)
from app.config import Config, ConfigError, IntentConfig, load_config
from app.input.audio_source import AudioTranscriptSource
from app.input.text_source import TextTranscriptSource
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.output.console_sink import ConsoleCommandSink
from app.slm.mock import MockSLMBackend
from app.types import StructuredCommand, Transcript


class ParseArgsTest(unittest.TestCase):
    def test_defaults_to_text_input(self):
        args = parse_args([])
        self.assertEqual(args.input, "text")
        self.assertIsNone(args.audio)
        self.assertIsNone(args.config)
        self.assertFalse(args.show_timing)

    def test_show_timing_flag(self):
        self.assertTrue(parse_args(["--show-timing"]).show_timing)

    def test_audio_without_input_file_is_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["--input", "text", "--audio", "samples/test.wav"])

    def test_audio_with_input_file_is_accepted(self):
        args = parse_args(["--input", "file", "--audio", "samples/test.wav"])
        self.assertEqual(str(args.audio), "samples/test.wav")

    def test_unknown_input_choice_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["--input", "bluetooth"])


class BuildTranscriptSourceTest(unittest.TestCase):
    def test_text_mode_builds_text_transcript_source(self):
        source = build_transcript_source("text", Config(), SimpleNamespace())
        self.assertIsInstance(source, TextTranscriptSource)

    def test_file_mode_builds_audio_transcript_source(self):
        audio_source = Mock()
        args = SimpleNamespace(audio=Path("samples/test.wav"), asr_model=None)

        with (
            patch("app.__main__.FileAudioSource", return_value=audio_source),
            patch("app.__main__.EnergyVAD"),
            patch("app.__main__.build_asr_backend"),
        ):
            source = build_transcript_source("file", Config(), args)

        self.assertIsInstance(source, AudioTranscriptSource)
        audio_source.start.assert_called_once_with()

    def test_microphone_mode_builds_audio_transcript_source(self):
        audio_source = Mock()
        args = SimpleNamespace(device="plughw:0,0", asr_model=None)

        with (
            patch("app.__main__.MicrophoneAudioSource", return_value=audio_source),
            patch("app.__main__.EnergyVAD"),
            patch("app.__main__.build_asr_backend"),
        ):
            source = build_transcript_source("microphone", Config(), args)

        self.assertIsInstance(source, AudioTranscriptSource)
        audio_source.start.assert_called_once_with()


class BuildIntentResolverTest(unittest.TestCase):
    def test_rule_only_config_builds_bare_rule_resolver(self):
        config = Config(intent=IntentConfig(primary="rule_based", fallback=None))
        resolver = build_intent_resolver(config)
        self.assertIsInstance(resolver, RuleBasedIntentResolver)

    def test_mock_slm_fallback_config_builds_fallback_resolver(self):
        config = Config(intent=IntentConfig(primary="rule_based", fallback="mock_slm"))
        resolver = build_intent_resolver(config)
        self.assertIsInstance(resolver, FallbackIntentResolver)

    def test_default_reports_missing_sima_runtime(self):
        with patch.dict(sys.modules, {"platforms.sima.slm_backend": None}):
            with self.assertRaisesRegex(ConfigError, "intent.fallback=sima requires"):
                build_intent_resolver(Config())

    def test_default_pipeline_uses_rules_then_sima_fallback(self):
        backend = MockSLMBackend(responses=["unknown", "TOO_DARK", "unknown"])
        module = types.ModuleType("platforms.sima.slm_backend")
        module.NeatSLMBackend = Mock(return_value=backend)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {module.__name__: module}):
            config = load_config(_REPO_ROOT / "configs" / "default.yaml")
            with redirect_stdout(io.StringIO()):
                pipeline = build_pipeline(config, state_file=Path(tmp) / "status.json")
                rule = pipeline.handle(Transcript(text="hey james, turn on the front light",
                                                  language="en", source="asr"))
                self.assertEqual(len(backend.calls), 1)  # SLM warm-up only
                self.assertEqual(rule.source, "rule")
                self.assertEqual(rule.statuses["front_light"], "on")
                contextual = pipeline.handle(Transcript(text="Heay James, it's too dark",
                                                        language="en", source="asr"))
                self.assertIsNotNone(contextual)
                self.assertEqual(contextual.source, "slm")
                self.assertEqual(contextual.statuses["front_light"], "full")
                self.assertIsNotNone(contextual.slm_time_ms)
                self.assertIsNone(pipeline.handle(Transcript(text="Hey James, what is the weather",
                                                            language="en", source="asr")))
            self.assertEqual(len(backend.calls), 3)
            module.NeatSLMBackend.assert_called_once_with(Path(config.models_dir) / config.intent.slm_model)


class ConsoleSinkOutputTest(unittest.TestCase):
    def test_publish_includes_audio_timing_and_transcription(self):
        stdout = io.StringIO()
        sink = ConsoleCommandSink(stream=stdout)
        sink.publish(StructuredCommand(
            intent="STOP", valid=True, confidence=0.95,
            parsing_time_ms=0.12345, vad_processing_ms=1.23456,
            transcription_time_ms=23.45678, transcription="James stop",
        ))
        payload = json.loads(stdout.getvalue().removeprefix("\033[2J\033[H"))
        self.assertEqual(payload["parsing_time_ms"], 0.123)
        self.assertEqual(payload["vad_processing_ms"], 1.235)
        self.assertEqual(payload["transcription_time_ms"], 23.457)
        self.assertEqual(payload["transcription"], "James stop")
        self.assertEqual(payload["total_time_ms"], 24.815)

    def test_publish_prints_only_intent_parameters_source_and_valid_fields(self):
        stdout = io.StringIO()
        sink = ConsoleCommandSink(stream=stdout)
        sink.publish(
            StructuredCommand(
                intent="MOVE",
                parameters={"location": "kitchen"},
                source="rule",
                valid=True,
                confidence=0.95,
                error=None,
            )
        )

        payload = json.loads(stdout.getvalue().removeprefix("\033[2J\033[H"))
        self.assertEqual(
            payload,
            {
                "intent": "MOVE",
                "parameters": {"location": "kitchen"},
                "action": "move",
                "source": "rule",
                "valid": True,
                "slm_time_ms": "NA",
                "total_time_ms": "NA",
            },
        )

    def test_command_output_order_and_action(self):
        stdout = io.StringIO()
        sink = ConsoleCommandSink(stream=stdout)
        sink.publish(StructuredCommand(
            intent="HORN_ON", parameters={"device": "speaker"}, confidence=0.95,
            statuses={"horn": "on"}, transcription="Hey James, make some noise.",
            vad_processing_ms=6.886, transcription_time_ms=250.791,
            parsing_time_ms=10.763, source="rule",
        ))
        payload = json.loads(stdout.getvalue().removeprefix("\033[2J\033[H"))
        self.assertEqual(list(payload), ["intent", "parameters", "action", "statuses",
                                        "transcription", "valid", "source", "vad_processing_ms",
                                        "transcription_time_ms", "parsing_time_ms", "slm_time_ms", "total_time_ms"])
        self.assertEqual(payload["parameters"]["device"], "speaker")
        self.assertNotIn("device", {key: value for key, value in payload.items() if key != "parameters"})
        self.assertEqual(payload["action"], "on")
        self.assertEqual(payload["slm_time_ms"], "NA")
        self.assertEqual(payload["total_time_ms"], 268.44)

    def test_total_includes_slm_only_once_and_missing_timing_is_na(self):
        from app.output.console_sink import command_payload
        command = StructuredCommand(intent="TURN_ON", parameters={"device": "front_light"},
                                    vad_processing_ms=4.388, transcription_time_ms=257.912,
                                    parsing_time_ms=110.033, slm_time_ms=98.556)
        self.assertEqual(command_payload(command)["total_time_ms"], 372.333)
        self.assertEqual(command_payload(StructuredCommand(intent="STOP", parsing_time_ms=5))["total_time_ms"], "NA")
        self.assertEqual(command_payload(StructuredCommand(intent="STOP", vad_processing_ms=0,
                                                          transcription_time_ms=0, parsing_time_ms=0))["total_time_ms"], 0)


class RunEndToEndTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict("os.environ", {"XDG_STATE_HOME": temp.name})
        env.start()
        self.addCleanup(env.stop)
        log_dir = patch("app.output.session_log.default_log_directory", return_value=Path(temp.name) / "logs")
        log_dir.start()
        self.addCleanup(log_dir.stop)

    def test_text_mode_prints_timing_with_command_when_enabled(self):
        stdin = io.StringIO("james front light on\n")
        stdout = io.StringIO()
        with patch("sys.stdin", stdin), redirect_stdout(stdout):
            exit_code = run(["--input", "text", "--show-timing", "--config", _RULE_ONLY_CONFIG])

        self.assertEqual(exit_code, 0)
        commands = _extract_json_objects(stdout.getvalue())
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]["intent"], "TURN_ON")
        self.assertIsInstance(commands[0]["parsing_time_ms"], (int, float))
        self.assertGreaterEqual(commands[0]["parsing_time_ms"], 0)

    def test_microphone_ready_at_level_one_after_both_models_warm_up(self):
        backend = MockSLMBackend(responses=["unknown"])
        slm_module = types.ModuleType("platforms.sima.slm_backend")
        slm_module.NeatSLMBackend = Mock(return_value=backend)
        asr_module = types.ModuleType("platforms.sima.asr_backend")
        asr_module.WhisperASR = Mock()
        mic = Mock()
        stdout = io.StringIO()
        stderr = io.StringIO()

        def finish_after_ready(_source):
            mic.start.assert_called_once()
            asr_module.WhisperASR.return_value.warm_up.assert_called_once()
            self.assertEqual(len(backend.calls), 1)
            self.assertIn("[MAIN] System ready -- input=microphone", stderr.getvalue())
            return None

        with (patch.dict(sys.modules, {slm_module.__name__: slm_module, asr_module.__name__: asr_module}),
              patch("app.__main__.MicrophoneAudioSource", return_value=mic),
              patch.object(AudioTranscriptSource, "read", autospec=True, side_effect=finish_after_ready),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            exit_code = run(["--input", "microphone", "--debug-level", "1"])
        self.assertEqual(exit_code, 0)

    def test_no_ready_message_if_asr_warmup_fails(self):
        from app.errors import ASRError
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (patch("app.__main__.MicrophoneAudioSource"),
              patch("app.__main__.build_asr_backend", side_effect=ASRError("warm-up failed")),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            exit_code = run(["--input", "microphone", "--debug-level", "1", "--config", _RULE_ONLY_CONFIG])
        self.assertEqual(exit_code, 1)
        self.assertNotIn("System ready", stderr.getvalue())
        self.assertIn("warm-up failed", stdout.getvalue())

    def test_text_mode_processes_multiple_lines_and_exits_cleanly(self):
        stdin = io.StringIO("james front light on\nhello there\njames interior light off\n")
        stdout = io.StringIO()
        with patch("sys.stdin", stdin), redirect_stdout(stdout):
            exit_code = run(["--input", "text", "--config", _RULE_ONLY_CONFIG])

        self.assertEqual(exit_code, 0)
        output = stdout.getvalue()
        # "hello there" is not command-shaped, so it produces no JSON block at all.
        # The other two lines each publish exactly one StructuredCommand.
        commands = _extract_json_objects(output)
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0]["intent"], "TURN_ON")
        self.assertNotIn("parsing_time_ms", commands[0])
        self.assertEqual(commands[0]["parameters"], {"device": "front_light"})
        self.assertEqual(commands[1]["intent"], "TURN_OFF")
        self.assertEqual(commands[1]["parameters"], {"device": "interior_light"})

    def test_text_mode_with_mock_slm_fallback_config(self):
        stdin = io.StringIO("james could you please head over to the porch\n")
        stdout = io.StringIO()
        with patch("sys.stdin", stdin), redirect_stdout(stdout):
            exit_code = run(["--input", "text", "--config", _MOCK_SLM_CONFIG])

        self.assertEqual(exit_code, 0)
        commands = _extract_json_objects(stdout.getvalue())
        self.assertEqual(commands, [])

    def test_input_file_returns_error_exit_code_not_a_crash(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = run(["--input", "file", "--audio", "samples/test.wav", "--config", _RULE_ONLY_CONFIG])
        self.assertEqual(exit_code, 1)

    def test_microphone_startup_error_returns_error_exit_code(self):
        stdout = io.StringIO()
        with (
            patch("app.__main__.build_transcript_source", side_effect=ConfigError("no mic")),
            redirect_stdout(stdout),
        ):
            exit_code = run(["--input", "microphone", "--config", _RULE_ONLY_CONFIG])
        self.assertEqual(exit_code, 1)


def _extract_json_objects(text: str):
    """The console sink pretty-prints one JSON object per publish call,
    interleaved with plain [TAG] log lines. Pull out just the JSON blocks."""

    text = text.replace("\033[2J\033[H", "")
    objects = []
    depth = 0
    current = []
    for line in text.splitlines():
        stripped = line.strip()
        if depth == 0 and stripped == "{":
            depth = 1
            current = [line]
            continue
        if depth > 0:
            current.append(line)
            depth += stripped.count("{") - stripped.count("}")
            if depth == 0:
                objects.append(json.loads("\n".join(current)))
    return objects


if __name__ == "__main__":
    unittest.main()
