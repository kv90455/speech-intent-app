import unittest
from unittest.mock import Mock, patch

from app.input.audio_source import AudioTranscriptSource
from app.types import AudioChunk, SpeechSegment, Transcript


class AudioTranscriptTimingTest(unittest.TestCase):
    def setUp(self):
        self.chunk = AudioChunk(pcm=b"\0\0", sample_rate=16000, channels=1, timestamp=0.0)
        self.segment = SpeechSegment(pcm=b"\0\0", sample_rate=16000, channels=1, start_ts=0.0, end_ts=0.1)
        self.transcript = Transcript(text="james stop", language="en", source="asr")
        self.audio = Mock()
        self.vad = Mock()
        self.asr = Mock()
        self.asr.transcribe.return_value = self.transcript

    def test_accumulates_vad_calls_and_times_transcription(self):
        self.audio.read.side_effect = [self.chunk, self.chunk]
        self.vad.process.side_effect = [None, self.segment]
        source = AudioTranscriptSource(self.audio, self.vad, self.asr, show_timing=True)
        with patch("app.input.audio_source.perf_counter_ns", side_effect=[0, 1_000_000, 10_000_000, 12_000_000, 20_000_000, 25_500_000]):
            transcript = source.read()
        self.assertEqual(transcript.vad_processing_ms, 3.0)
        self.assertEqual(transcript.transcription_time_ms, 5.5)
        self.assertEqual(transcript.text, self.transcript.text)
        self.asr.transcribe.assert_called_once_with(self.segment)

    def test_flush_timing_is_included_and_source_stops(self):
        self.audio.read.side_effect = [self.chunk, None]
        self.vad.process.return_value = None
        self.vad.flush.return_value = self.segment
        source = AudioTranscriptSource(self.audio, self.vad, self.asr, show_timing=True)
        with patch("app.input.audio_source.perf_counter_ns", side_effect=[0, 1_000_000, 2_000_000, 5_000_000, 6_000_000, 8_000_000]):
            transcript = source.read()
        self.assertEqual(transcript.vad_processing_ms, 4.0)
        self.assertEqual(transcript.transcription_time_ms, 2.0)
        self.audio.stop.assert_called_once()
        self.assertIsNone(source.read())

    def test_timing_disabled_keeps_original_transcript(self):
        self.audio.read.return_value = self.chunk
        self.vad.process.return_value = self.segment
        source = AudioTranscriptSource(self.audio, self.vad, self.asr)
        with patch("app.input.audio_source.perf_counter_ns") as clock:
            self.assertIs(source.read(), self.transcript)
        clock.assert_not_called()


if __name__ == "__main__":
    unittest.main()