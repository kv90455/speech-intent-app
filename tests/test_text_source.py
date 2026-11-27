import io
import unittest

from app.input.text_source import TextTranscriptSource


class TextTranscriptSourceTest(unittest.TestCase):
    def test_reads_one_transcript_per_line(self):
        stream = io.StringIO("move to the kitchen\nstop\n")
        source = TextTranscriptSource(stream=stream)

        first = source.read()
        second = source.read()
        third = source.read()

        self.assertEqual(first.text, "move to the kitchen")
        self.assertEqual(first.source, "text")
        self.assertIsNone(first.no_speech_prob)
        self.assertIsNone(first.avg_logprob)
        self.assertEqual(second.text, "stop")
        self.assertIsNone(third)  # end of stream

    def test_end_of_stream_returns_none(self):
        stream = io.StringIO("")
        source = TextTranscriptSource(stream=stream)
        self.assertIsNone(source.read())

    def test_blank_lines_are_skipped(self):
        stream = io.StringIO("\n\n  \nmove to the kitchen\n")
        source = TextTranscriptSource(stream=stream)
        transcript = source.read()
        self.assertEqual(transcript.text, "move to the kitchen")

    def test_text_preserved_verbatim_no_normalization(self):
        stream = io.StringIO("MOVE To The KITCHEN\n")
        source = TextTranscriptSource(stream=stream)
        transcript = source.read()
        self.assertEqual(transcript.text, "MOVE To The KITCHEN")

    def test_default_language_configurable(self):
        stream = io.StringIO("stop\n")
        source = TextTranscriptSource(default_language="fr", stream=stream)
        transcript = source.read()
        self.assertEqual(transcript.language, "fr")

    def test_carriage_return_stripped(self):
        stream = io.StringIO("stop\r\n")
        source = TextTranscriptSource(stream=stream)
        transcript = source.read()
        self.assertEqual(transcript.text, "stop")


if __name__ == "__main__":
    unittest.main()
