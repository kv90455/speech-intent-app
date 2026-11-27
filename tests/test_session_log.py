import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from app.__main__ import run
from app.command.extractor import JsonCommandExtractor
from app.command.recognizer import RuleBasedCommandRecognizer
from app.errors import OutputError
from app.intent.cockpit_slm import CockpitRuleResolver, CockpitSLMResolver
from app.intent.fallback import FallbackIntentResolver
from app.intent.rule_based import RuleBasedIntentResolver
from app.output.console_sink import ConsoleCommandSink
from app.output.session_log import SessionLog, default_log_directory
from app.pipeline.pipeline import SpeechCommandPipeline
from app.slm.mock import MockSLMBackend
from app.types import Transcript


class SessionLogTest(unittest.TestCase):
    def test_default_log_directory_is_project_relative_not_cwd_or_xdg(self):
        project = Path(__file__).resolve().parent.parent
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                with patch.dict(os.environ, {"XDG_STATE_HOME": tmp}):
                    self.assertEqual(default_log_directory(), project / "logs")
            finally:
                os.chdir(old_cwd)

    def test_commands_and_ignored_slm_transcript_are_logged_at_debug_level_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog(Path(tmp))
            self.addCleanup(log.close)
            stream = io.StringIO()
            backend = MockSLMBackend(responses=["unknown"])
            pipe = SpeechCommandPipeline(
                RuleBasedCommandRecognizer(),
                FallbackIntentResolver(CockpitRuleResolver(RuleBasedIntentResolver()), CockpitSLMResolver(backend)),
                JsonCommandExtractor(), ConsoleCommandSink(stream, session_log=log),
                cockpit_only=True, resolve_unrecognized=True, session_log=log,
            )
            with patch("app.logging_setup._DEBUG_LEVEL", 1), self.assertLogs("app.intent", level="INFO") as captured:
                pipe.handle(Transcript(text="Hey James horn", language="en", source="asr"))
                result = pipe.handle(Transcript(text="Hey James what is the weather?", language="en", source="asr"))
            self.assertIsNone(result)
            self.assertTrue(any("what is the weather" in item for item in captured.output))
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], ["command", "ignored_slm"])
            self.assertEqual(rows[0]["intent"], "HORN_ON")
            self.assertEqual(rows[0]["parameters"]["device"], "speaker")
            self.assertNotIn("device", rows[0])
            self.assertEqual(rows[1]["transcription"], "Hey James what is the weather?")
            self.assertEqual(rows[1]["command_text"], "what is the weather?")
            self.assertEqual(rows[1]["reason"], "unsupported_command")
            self.assertEqual(rows[1]["slm_output"], "unknown")
            self.assertEqual(rows[1]["slm_rejection_reason"], "unknown_or_invalid_label")
            self.assertIsInstance(rows[1]["slm_time_ms"], float)

    def test_each_launch_creates_separate_log_and_records_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(__file__).resolve().parent.parent / "configs" / "rule_only.yaml"
            args = ["--input", "text", "--config", str(config), "--log-dir", tmp,
                    "--state-file", str(Path(tmp) / "state.json"), "--debug-level", "1"]
            for _ in range(2):
                with patch("sys.stdin", io.StringIO("James front light on\n")), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(run(args), 0)
            logs = list(Path(tmp).glob("*.jsonl"))
            self.assertEqual(len(logs), 2)
            for path in logs:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual([row["event"] for row in rows], ["launch", "command"])
                self.assertEqual(rows[1]["action"], "on")
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_invalid_log_directory_fails_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "not-a-directory"
            blocked.write_text("x")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(run(["--log-dir", str(blocked / "logs")]), 1)

    def test_log_write_error_prevents_console_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog(Path(tmp))
            self.addCleanup(log.close)
            stream = io.StringIO()
            sink = ConsoleCommandSink(stream, session_log=log)
            from app.types import StructuredCommand
            with patch.object(log._file, "write", side_effect=OSError("disk full")):
                with self.assertRaises(OutputError):
                    sink.publish(StructuredCommand(intent="HORN_ON", parameters={"device": "speaker"}))
            self.assertEqual(stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()