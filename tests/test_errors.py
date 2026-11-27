import unittest

from app.errors import (
    ASRError,
    AudioFormatError,
    AudioSourceError,
    ConfigError,
    ModelDirectoryError,
    OutputError,
    PipelineError,
    SLMError,
)


class ErrorsTest(unittest.TestCase):
    def test_all_derive_from_pipeline_error(self):
        for cls in (
            ConfigError,
            ModelDirectoryError,
            AudioSourceError,
            AudioFormatError,
            ASRError,
            SLMError,
            OutputError,
        ):
            self.assertTrue(issubclass(cls, PipelineError), cls)

    def test_raise_and_catch_as_pipeline_error(self):
        with self.assertRaises(PipelineError):
            raise SLMError("boom")


if __name__ == "__main__":
    unittest.main()
