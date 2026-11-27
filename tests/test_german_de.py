import io
import os
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from app.__main__ import build_asr_backend, build_pipeline
from app.config import load_config
from app.slm.mock import MockSLMBackend
from app.types import Transcript

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "default_de.yaml"


class GermanModeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = load_config(CONFIG)
        self.backend = MockSLMBackend(responses=["unknown", "front_on", "unknown"])
        module = types.ModuleType("platforms.sima.slm_backend")
        module.NeatSLMBackend = Mock(return_value=self.backend)
        with patch.dict("sys.modules", {module.__name__: module}), redirect_stdout(io.StringIO()):
            self.pipe = build_pipeline(self.config, state_file=Path(self.tmp.name) / "state.json")

    def say(self, command):
        with redirect_stdout(io.StringIO()):
            return self.pipe.handle(Transcript(text="Hallo James, " + command, language="de", source="asr"))

    def test_config_uses_german_asr_and_slm(self):
        self.assertEqual(self.config.default_language, "de")
        self.assertEqual(self.config.asr.language, "de")
        self.assertEqual(self.config.intent.fallback, "sima")
        module = types.ModuleType("platforms.sima.asr_backend")
        module.WhisperASR = Mock()
        with patch.dict("sys.modules", {module.__name__: module}):
            build_asr_backend(self.config)
        self.assertEqual(module.WhisperASR.call_args.kwargs["language"], "de")
        module.WhisperASR.return_value.warm_up.assert_called_once()

    def test_documented_german_commands_and_synchronization(self):
        cases = [
            ("Frontlicht an", "TURN_ON", "front_light", "on"),
            ("Fernlicht", "SET_VALUE", "front_light", "full"),
            ("beide", "SET_VALUE", "front_light", "full"),
            ("Frontlicht aus", "TURN_OFF", "front_light", "off"),
            ("Frontlicht wechseln", "TOGGLE", "front_light", "on"),
            ("Innenbeleuchtung an", "TURN_ON", "interior_light", "on"),
            ("Innenlicht aus", "TURN_OFF", "interior_light", "off"),
            ("Innenlicht wechseln", "TOGGLE", "interior_light", "on"),
            ("Hupe", "HORN_ON", "horn", "on"),
            ("Hupe aus", "HORN_STOP", "horn", "off"),
            ("hupen", "HORN_ON", "horn", "on"),
            ("beep", "HORN_ON", "horn", "on"),
            ("Frontlicht abgleichen, aus", "STATUS_SYNC", "front_light", "off"),
            ("Innenbeleuchtung synchronisieren, an", "STATUS_SYNC", "interior_light", "on"),
            ("Frontlicht synchronisieren, Fernlicht", "STATUS_SYNC", "front_light", "full"),
        ]
        for phrase, intent, device, status in cases:
            with self.subTest(phrase=phrase):
                result = self.say(phrase + ".")
                self.assertIsNotNone(result)
                self.assertTrue(result.valid)
                self.assertEqual(result.source, "rule")
                self.assertEqual(result.intent, intent)
                self.assertEqual(result.statuses[device], status)
        self.assertEqual(len(self.backend.calls), 1)  # Only the startup warm-up.

    def test_reset_synonyms_and_status_query(self):
        for phrase in ("Reset", "Neustart", "Reboot"):
            with self.subTest(phrase=phrase):
                self.say("Fernlicht")
                self.say("Innenbeleuchtung an")
                self.say("Hupe")
                result = self.say(phrase)
                self.assertEqual(result.intent, "RESET")
                self.assertEqual(result.statuses, {"front_light": "off", "interior_light": "off", "horn": "off"})
        self.assertEqual(self.say("Statusabgleich").intent, "STATUS_SYNC")

    def test_neustadt_transcription_resets_persisted_status(self):
        self.say("Fernlicht")
        self.say("Innenbeleuchtung an")
        self.say("Hupe")
        with redirect_stdout(io.StringIO()):
            result = self.pipe.handle(Transcript(text="Hey, James, Neustadt.", language="de", source="asr"))
        self.assertIsNotNone(result)
        self.assertEqual(result.intent, "RESET")
        self.assertEqual(result.source, "rule")
        self.assertEqual(result.parameters, {})
        expected = {"front_light": "off", "interior_light": "off", "horn": "off"}
        self.assertEqual(result.statuses, expected)
        import json
        self.assertEqual(json.loads((Path(self.tmp.name) / "state.json").read_text()), expected)
        self.assertEqual(len(self.backend.calls), 1)

    def test_neustadt_alias_does_not_match_questions_or_longer_phrases(self):
        from app.command.forklift import match_reset_alias
        aliases = self.config.intent.reset_aliases
        for text in ("Neustadt?", "nicht Neustadt", "Neustadt an der Weinstraße", "Neustadt und Hupe"):
            with self.subTest(text=text):
                self.assertFalse(match_reset_alias(text, aliases))

    def test_bilingual_status_questions_retrieve_without_switching_or_writing(self):
        self.say("Fernlicht")
        self.say("Innenbeleuchtung an")
        self.say("Hupe")
        expected = {"front_light": "full", "interior_light": "on", "horn": "on"}
        path = Path(self.tmp.name) / "state.json"
        stored = path.read_bytes()
        for phrase in ("wie ist der Status?", "wie sieht’s aus?", "wie sieht's aus?",
                       "wie sieht es aus?", "What is the Status?", "What's the status?",
                       "Report me the Status?"):
            with self.subTest(phrase=phrase):
                with patch.object(self.pipe._cockpit_state, "_save") as save:
                    result = self.say(phrase)
                self.assertIsNotNone(result)
                self.assertEqual(result.intent, "STATUS_SYNC")
                self.assertEqual(result.parameters, {})
                self.assertEqual(result.source, "rule")
                self.assertEqual(result.statuses, expected)
                self.assertIsNone(result.slm_time_ms)
                save.assert_not_called()
                self.assertEqual(path.read_bytes(), stored)
        self.assertEqual(len(self.backend.calls), 1)

    def test_status_question_with_additional_switching_words_does_not_match_query(self):
        from app.command.forklift import match_forklift_command
        for phrase in ("wie ist der Status und Hupe an", "report me the status and reset",
                       "wie sieht's aus, Frontlicht an"):
            with self.subTest(phrase=phrase):
                self.assertIsNone(match_forklift_command(phrase))

    def test_german_unmatched_phrase_reaches_slm_and_unrelated_is_ignored(self):
        result = self.say("schalte bitte das Frontlicht an")
        self.assertEqual(result.intent, "TURN_ON")
        self.assertEqual(result.source, "slm")
        self.assertEqual(result.statuses["front_light"], "on")
        self.assertIn("schalte bitte das Frontlicht an", self.backend.calls[1][0])
        self.assertIsNone(self.say("wie ist das Wetter"))

    def test_german_light_synonyms(self):
        for phrase, intent in (("das Frontlicht einschalten", "TURN_ON"),
                               ("Innenbeleuchtung ausschalten", "TURN_OFF"),
                               ("Innenlicht umschalten", "TOGGLE")):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.say(phrase).intent, intent)

    def test_observed_asr_transcripts_follow_german_rules(self):
        cases = (
            (" Hey James, innen Licht wechseln.", "TOGGLE", "interior_light", "on"),
            (" Hey James, Innenlicht wechseln.", "TOGGLE", "interior_light", "off"),
            (" Hey James, Hupe.", "HORN_ON", "horn", "on"),
            (" Hey James, hupen.", "HORN_ON", "horn", "on"),
            (" Hey, James Hooper.", "HORN_ON", "horn", "on"),
            (" Hey James, hooper aus!", "HORN_STOP", "horn", "off"),
            (" Hey James, Hupe.", "HORN_ON", "horn", "on"),
            (" Hey James, Hupe aus.", "HORN_STOP", "horn", "off"),
            (" Hey, James. Hupen aus.", "HORN_STOP", "horn", "off"),
        )
        for text, intent, device, status in cases:
            with self.subTest(text=text):
                with redirect_stdout(io.StringIO()):
                    result = self.pipe.handle(Transcript(text=text, language="de", source="asr"))
                self.assertIsNotNone(result)
                self.assertTrue(result.valid)
                self.assertEqual(result.intent, intent)
                self.assertEqual(result.statuses[device], status)
                self.assertEqual(result.source, "rule")
        self.assertEqual(len(self.backend.calls), 1)

    def test_split_german_compounds_work_for_synchronization_without_switching(self):
        result = self.say("Innen Beleuchtung synchronisieren, an.")
        self.assertEqual(result.intent, "STATUS_SYNC")
        self.assertEqual(result.parameters, {"device": "interior_light", "status": "on"})
        self.assertEqual(result.statuses["interior_light"], "on")
        result = self.say("Innen Licht wechseln.")
        self.assertEqual(result.intent, "TOGGLE")
        self.assertEqual(result.statuses["interior_light"], "off")

    def test_horn_alias_does_not_match_extra_words(self):
        from app.command.horn import match_horn_intent
        aliases = self.config.horn.on_aliases
        self.assertEqual(match_horn_intent("Hooper.", on_aliases=aliases), "HORN_ON")
        self.assertIsNone(match_horn_intent("Hooper aus", on_aliases=aliases))
        self.assertEqual(match_horn_intent("HOOPER AUS!", on_aliases=aliases,
                           off_aliases=self.config.horn.off_aliases), "HORN_STOP")


class GermanLauncherTest(unittest.TestCase):
    def test_launcher_selects_german_configuration_and_preserves_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            activate = tmp / "activate"
            activate.write_text("")
            for name, script in {
                "arecord": "#!/bin/sh\nexit 0\n",
                "pgrep": "#!/bin/sh\nexit 1\n",
                "python": '#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGUMENT_FILE"\n',
            }.items():
                path = tmp / name
                path.write_text(script)
                path.chmod(0o755)
            args_file = tmp / "args"
            env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}",
                       PYNEAT_ACTIVATE=str(activate), MIC_DEVICE="test-device",
                       DEBUG_LEVEL="2", ARGUMENT_FILE=str(args_file))
            subprocess.run(["bash", str(ROOT / "scripts" / "launch_microphone_de.sh"), "--log-dir", str(tmp)],
                           env=env, check=True, capture_output=True, text=True)
            args = args_file.read_text().splitlines()
            self.assertEqual(args[args.index("--device") + 1], "test-device")
            self.assertEqual(args[args.index("--debug-level") + 1], "2")
            self.assertEqual(args[args.index("--config") + 1], str(ROOT / "configs" / "default.yaml"))
            self.assertEqual(args[args.index("--config", args.index("--config") + 1) + 1], str(CONFIG))
            self.assertEqual(args[args.index("--log-dir") + 1], str(tmp))
            self.assertIn("--show-timing", args)


if __name__ == "__main__":
    unittest.main()