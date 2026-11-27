import tempfile
import unittest
from pathlib import Path

from app.config import load_config
from app.errors import ConfigError


class LoadConfigTest(unittest.TestCase):
    def test_defaults_when_no_path(self):
        config = load_config(None)
        self.assertEqual(config.default_language, "en")
        self.assertEqual(config.intent.primary, "rule_based")
        self.assertEqual(config.intent.fallback, "sima")
        self.assertEqual(config.intent.min_confidence, 0.8)

    def test_missing_file_raises_config_error(self):
        with self.assertRaises(ConfigError):
            load_config(Path("/nonexistent/path/config.yaml"))

    def _write(self, tmp_dir: str, contents: str) -> Path:
        path = Path(tmp_dir) / "config.yaml"
        path.write_text(contents)
        return path

    def test_valid_config_with_mock_slm_fallback(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(
                tmp_dir,
                "default_language: en\n"
                "intent:\n"
                "  primary: rule_based\n"
                "  fallback: mock_slm\n"
                "  min_confidence: 0.7\n",
            )
            config = load_config(path)
            self.assertEqual(config.intent.fallback, "mock_slm")
            self.assertEqual(config.intent.min_confidence, 0.7)

    def test_unsupported_primary_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  primary: neural_magic\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_unsupported_fallback_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  fallback: real_slm\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_out_of_range_confidence_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  min_confidence: 1.5\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_unknown_top_level_key_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "unsupported_section:\n  value: true\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_unknown_intent_key_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  secondary: something\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_non_mapping_yaml_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "- just\n- a\n- list\n")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_shipped_default_yaml_loads(self):
        repo_root = Path(__file__).resolve().parent.parent
        config = load_config(repo_root / "configs" / "default.yaml")
        self.assertEqual(config.intent.primary, "rule_based")
        self.assertEqual(config.intent.fallback, "sima")

    def test_explicit_rule_only_configuration(self):
        repo_root = Path(__file__).resolve().parent.parent
        self.assertIsNone(load_config(repo_root / "configs" / "rule_only.yaml").intent.fallback)

    def test_omitted_fallback_uses_default(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  primary: rule_based\n")
            self.assertEqual(load_config(path).intent.fallback, "sima")

    def test_shipped_mock_slm_fallback_yaml_loads(self):
        repo_root = Path(__file__).resolve().parent.parent
        config = load_config(repo_root / "configs" / "with_mock_slm_fallback.yaml")
        self.assertEqual(config.intent.fallback, "mock_slm")

    def test_sima_slm_config_loads(self):
        repo_root = Path(__file__).resolve().parent.parent
        config = load_config(repo_root / "configs" / "with_sima_slm.yaml")
        self.assertEqual(config.intent.fallback, "sima")
        self.assertEqual(config.intent.slm_model, "LFM2.5-1.2B-Instruct-Autoround-a16w4")

    def test_reset_aliases_reject_invalid_values(self):
        for raw in ("neustadt", None, [""], [42], ["Neustadt?"]):
            with self.subTest(raw=raw):
                from app.config import IntentConfig
                with self.assertRaises(ConfigError):
                    IntentConfig(reset_aliases=raw)

    def test_slm_model_cannot_escape_models_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = self._write(tmp_dir, "intent:\n  slm_model: '..'\n")
            with self.assertRaises(ConfigError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
