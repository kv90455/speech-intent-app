import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.command.extractor import JsonCommandExtractor
from app.command.recognizer import RuleBasedCommandRecognizer
from app.command.schema import SchemaValidationError, parse_and_validate
from app.errors import CockpitStorageError
from app.intent.rule_based import RuleBasedIntentResolver
from app.keywords.biaser import FuzzyWakeWordBiaser
from app.output.console_sink import ConsoleCommandSink
from app.pipeline.cockpit_state import CockpitState, default_state_path
from app.pipeline.pipeline import SpeechCommandPipeline
from app.types import Transcript


def make_pipeline(state_file=None):
    stream = io.StringIO()
    return SpeechCommandPipeline(
        RuleBasedCommandRecognizer(), RuleBasedIntentResolver(), JsonCommandExtractor(),
        ConsoleCommandSink(stream), cockpit_state=CockpitState(state_file),
    ), stream


def say(pipeline, text):
    return pipeline.handle(Transcript(text="James " + text, language="en", source="text"))


class CockpitTest(unittest.TestCase):
    def setUp(self):
        self.pipeline, self.stream = make_pipeline()
        self.off = {"front_light": "off", "interior_light": "off", "horn": "off"}

    def test_initial_status_and_published_output(self):
        command = say(self.pipeline, "status synchronization")
        self.assertEqual(command.intent, "STATUS_SYNC")
        self.assertEqual(command.statuses, self.off)
        output = self.stream.getvalue().removeprefix("\033[2J\033[H")
        self.assertEqual(json.loads(output)["statuses"], self.off)

    def test_documented_commands_update_and_retrieve_status(self):
        examples = [
            ("front light on", "front_light", "on"),
            ("high beam", "front_light", "full"),
            ("front light full level", "front_light", "full"),
            ("change front light", "front_light", "off"),
            ("both", "front_light", "full"),
            ("front light off", "front_light", "off"),
            ("interior lighting on", "interior_light", "on"),
            ("change interior light", "interior_light", "off"),
            ("interior light off", "interior_light", "off"),
            ("horn", "horn", "on"),
            ("horn off", "horn", "off"),
            ("honk", "horn", "on"),
            ("horn off", "horn", "off"),
            ("beep", "horn", "on"),
        ]
        for phrase, device, status in examples:
            with self.subTest(phrase=phrase):
                result = say(self.pipeline, phrase)
                self.assertTrue(result.valid)
                self.assertEqual(result.statuses[device], status)
                query = say(self.pipeline, "synchronize " + device.replace("_", " "))
                self.assertEqual(query.intent, "STATUS_SYNC")
                self.assertEqual(query.statuses[device], status)

    def test_sync_reports_state_without_switching_and_supports_full(self):
        say(self.pipeline, "front light on")
        result = say(self.pipeline, "synchronize front light, off")
        self.assertEqual(result.intent, "STATUS_SYNC")
        self.assertEqual(result.parameters, {"device": "front_light", "status": "off"})
        self.assertEqual(result.statuses, self.off)
        result = say(self.pipeline, "synchronize interior lighting, on")
        self.assertEqual(result.statuses["interior_light"], "on")
        result = say(self.pipeline, "synchronize front light, full level")
        self.assertEqual(result.statuses["front_light"], "full")
        result = say(self.pipeline, "synchronize horn, on")
        self.assertEqual(result.statuses["horn"], "on")
        self.assertEqual(say(self.pipeline, "synchronize front light").statuses, result.statuses)

    def test_high_beam_asr_variants_with_greeting(self):
        stream = io.StringIO()
        pipeline = SpeechCommandPipeline(
            RuleBasedCommandRecognizer(), RuleBasedIntentResolver(), JsonCommandExtractor(),
            ConsoleCommandSink(stream), keyword_biaser=FuzzyWakeWordBiaser(),
        )
        for phrase in ("high beam", "hi beam", "hai beam"):
            with self.subTest(phrase=phrase):
                result = pipeline.handle(Transcript(
                    text=f"Hey james, {phrase}", language="en", source="asr",
                ))
                self.assertIsNotNone(result)
                self.assertTrue(result.valid)
                self.assertEqual(result.intent, "SET_VALUE")
                self.assertEqual(result.parameters, {"device": "front_light", "value": "full"})
                self.assertEqual(result.statuses["front_light"], "full")
                self.assertEqual(say(pipeline, f"synchronize front light, {phrase}").intent, "STATUS_SYNC")
                self.assertEqual(say(pipeline, f"front light {phrase}").statuses["front_light"], "full")

        self.assertIsNone(pipeline.handle(Transcript(
            text="Hey james, hi there", language="en", source="asr",
        )))

    def test_reset_synonyms_reset_all_three(self):
        for phrase in ("reset", "restart", "reboot"):
            with self.subTest(phrase=phrase):
                say(self.pipeline, "both")
                say(self.pipeline, "interior light on")
                say(self.pipeline, "beep")
                result = say(self.pipeline, phrase)
                self.assertEqual(result.intent, "RESET")
                self.assertEqual(result.statuses, self.off)
                self.assertEqual(say(self.pipeline, "status synchronization").statuses, self.off)

    def test_snapshots_are_copies_and_instances_are_independent(self):
        result = say(self.pipeline, "front light on")
        result.statuses["front_light"] = "off"
        snapshot = self.pipeline.cockpit_statuses()
        self.assertEqual(snapshot["front_light"], "on")
        snapshot["front_light"] = "off"
        self.assertEqual(self.pipeline.cockpit_statuses()["front_light"], "on")
        self.assertEqual(make_pipeline()[0].cockpit_statuses(), self.off)

    def test_ignored_and_unrelated_commands_do_not_change_status(self):
        say(self.pipeline, "horn")
        before = self.pipeline.cockpit_statuses()
        self.pipeline.handle(Transcript(text="reset", language="en", source="text"))
        say(self.pipeline, "turn on the fan")
        say(self.pipeline, "synchronize interior lighting, full")
        self.assertEqual(self.pipeline.cockpit_statuses(), before)

    def test_invalid_sync_and_toggle_are_rejected(self):
        for intent, params in [
            ("STATUS_SYNC", {"status": "on"}),
            ("STATUS_SYNC", {"device": "horn", "status": "full"}),
            ("STATUS_SYNC", {"device": "front_light", "status": "maybe"}),
            ("STATUS_SYNC", {"device": "fan", "status": "on"}),
            ("TOGGLE", {"device": "horn"}),
        ]:
            with self.subTest(intent=intent, params=params):
                with self.assertRaises(SchemaValidationError):
                    parse_and_validate(json.dumps({"intent": intent, "parameters": params}))


class PersistentCockpitTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "state" / "cockpit.json"
        self.off = {"front_light": "off", "interior_light": "off", "horn": "off"}

    def test_restore_sync_toggle_and_reset_across_instances(self):
        first, _ = make_pipeline(self.path)
        say(first, "both")
        say(first, "synchronize interior lighting, on")
        say(first, "horn")
        expected = {"front_light": "full", "interior_light": "on", "horn": "on"}
        self.assertEqual(json.loads(self.path.read_text()), expected)
        second, _ = make_pipeline(self.path)
        self.assertEqual(say(second, "status synchronization").statuses, expected)
        self.assertEqual(say(second, "change front light").statuses["front_light"], "off")
        say(second, "reboot")
        self.assertEqual(make_pipeline(self.path)[0].cockpit_statuses(), self.off)

    def test_synchronization_query_does_not_create_file(self):
        pipeline, _ = make_pipeline(self.path)
        self.assertEqual(say(pipeline, "status synchronization").statuses, self.off)
        self.assertFalse(self.path.exists())

    def test_unchanged_status_skips_repeat_write_but_first_and_changes_persist(self):
        pipeline, _ = make_pipeline(self.path)
        with patch.object(pipeline._cockpit_state, "_save", wraps=pipeline._cockpit_state._save) as save:
            say(pipeline, "front light off")
            self.assertEqual(save.call_count, 1)
            self.assertTrue(self.path.exists())
            say(pipeline, "front light off")
            self.assertEqual(save.call_count, 1)
            say(pipeline, "front light on")
            self.assertEqual(save.call_count, 2)
            self.assertEqual(json.loads(self.path.read_text())["front_light"], "on")
            say(pipeline, "front light on")
            self.assertEqual(save.call_count, 2)
        restored, _ = make_pipeline(self.path)
        with patch.object(restored._cockpit_state, "_save", wraps=restored._cockpit_state._save) as save:
            say(restored, "front light on")
            save.assert_not_called()

    def test_invalid_saved_state_fails_without_overwriting(self):
        self.path.parent.mkdir(parents=True)
        for data in ('{bad json', '{}', '{"front_light": "on", "interior_light": "full", "horn": "off"}'):
            with self.subTest(data=data):
                self.path.write_text(data)
                with self.assertRaises(CockpitStorageError):
                    make_pipeline(self.path)
                self.assertEqual(self.path.read_text(), data)

    def test_write_failure_does_not_change_memory_or_publish(self):
        pipeline, stream = make_pipeline(self.path)
        with patch("app.pipeline.cockpit_state.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(CockpitStorageError):
                say(pipeline, "front light on")
        self.assertEqual(pipeline.cockpit_statuses(), self.off)
        self.assertFalse(self.path.exists())
        self.assertEqual(stream.getvalue(), "")
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_default_path_uses_xdg_state_home(self):
        with patch.dict(os.environ, {"XDG_STATE_HOME": self.temp.name}):
            self.assertEqual(default_state_path(), Path(self.temp.name) / "speech-intent-app" / "cockpit-status.json")

    def test_cli_restores_across_separate_processes(self):
        def launch(text):
            return subprocess.run(
                [sys.executable, "-m", "app", "--input", "text", "--debug-level", "1", "--log-dir", self.temp.name,
                 "--config", "configs/rule_only.yaml",
                 "--state-file", str(self.path)],
                input=text, capture_output=True, text=True, check=True,
            )

        launch("James both\nJames interior light on\nJames horn\n")
        restored = launch("James status synchronization\n")
        payload = json.loads(restored.stdout.replace("\033[2J\033[H", ""))
        self.assertEqual(payload["statuses"], {"front_light": "full", "interior_light": "on", "horn": "on"})
        launch("James reset\n")
        restored = launch("James status synchronization\n")
        self.assertEqual(json.loads(restored.stdout.replace("\033[2J\033[H", ""))["statuses"], self.off)

    def test_cli_default_path_restores_and_reports_storage_errors(self):
        env = dict(os.environ, XDG_STATE_HOME=self.temp.name)
        command = [sys.executable, "-m", "app", "--input", "text", "--debug-level", "1", "--log-dir", self.temp.name,
               "--config", "configs/rule_only.yaml"]
        first = subprocess.run(command, input="James horn\n", capture_output=True, text=True, env=env)
        self.assertEqual(first.returncode, 0, first.stderr)
        second = subprocess.run(command, input="James status synchronization\n", capture_output=True, text=True, env=env)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(json.loads(second.stdout.replace("\033[2J\033[H", ""))["statuses"]["horn"], "on")
        saved = Path(self.temp.name) / "speech-intent-app" / "cockpit-status.json"
        saved.write_text("invalid")
        failure = subprocess.run(command, input="", capture_output=True, text=True, env=env)
        self.assertEqual(failure.returncode, 1)
        self.assertEqual(saved.read_text(), "invalid")

        blocked_parent = Path(self.temp.name) / "not-a-directory"
        blocked_parent.write_text("blocked")
        failure = subprocess.run(command + ["--state-file", str(blocked_parent / "state.json")],
                                 input="James horn\n", capture_output=True, text=True, env=env)
        self.assertEqual(failure.returncode, 1)


if __name__ == "__main__":
    unittest.main()