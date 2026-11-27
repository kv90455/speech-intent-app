import io
import subprocess
import unittest
from unittest.mock import Mock, patch

from app.audio.microphone_source import MicrophoneAudioSource
from app.errors import AudioSourceError


class MicrophoneAudioSourceTest(unittest.TestCase):
    def test_start_reports_arecord_startup_failure(self):
        proc = Mock()
        proc.wait.return_value = 1
        proc.returncode = 1
        proc.stderr = io.BytesIO(b"capture device unavailable")
        proc.stdout = io.BytesIO()

        with patch("app.audio.microphone_source.subprocess.Popen", return_value=proc):
            with self.assertRaisesRegex(AudioSourceError, "capture device unavailable"):
                MicrophoneAudioSource(device="plughw:0,0").start()

    def test_eof_restarts_capture_instead_of_returning_end_of_stream(self):
        source = MicrophoneAudioSource(device="plughw:0,0")
        first_proc = Mock()
        first_proc.stdout = Mock()
        first_proc.stdout.read.return_value = b""
        second_proc = Mock()
        second_proc.stdout = io.BytesIO(bytes([1, 0]) * 1600)
        source._proc = first_proc
        source._started = True

        def restart_capture():
            source._proc = second_proc
            source._started = True

        with patch.object(source, "_restart_after_eof", side_effect=restart_capture):
            chunk = source.read()

        self.assertIsNotNone(chunk)
        self.assertEqual(len(chunk.pcm), 3200)
        self.assertEqual(source._proc, second_proc)

    def test_start_waits_for_a_live_arecord_process(self):
        proc = Mock()
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="arecord", timeout=0.1)

        with patch("app.audio.microphone_source.subprocess.Popen", return_value=proc):
            source = MicrophoneAudioSource(device="plughw:0,0")
            source.start()

        self.assertTrue(source._started)
        self.assertEqual(source._proc, proc)


if __name__ == "__main__":
    unittest.main()
