import importlib
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.errors import ASRError
from app.types import SpeechSegment


class AsrTensorTest(unittest.TestCase):
    def setUp(self):
        self.fake = types.ModuleType("pyneat")
        self.fake.GenerationRequest = type("GenerationRequest", (), {})
        self.fake.AudioSpec = type("AudioSpec", (), {})
        self.fake.TensorMemory = types.SimpleNamespace(CPU="cpu")
        self.fake.ASRTask = types.SimpleNamespace(Transcribe="transcribe")
        self.tensors = []

        def from_numpy(samples, **kwargs):
            tensor = types.SimpleNamespace(semantic=types.SimpleNamespace(), samples=samples.copy(), kwargs=kwargs)
            self.tensors.append(tensor)
            return tensor

        self.fake.Tensor = types.SimpleNamespace(from_numpy=from_numpy)
        self.result = types.SimpleNamespace(text="Hallo", language="de", no_speech_prob=0.1, avg_logprob=-0.2)
        self.requests = []

        class FakeModel:
            def __init__(model, path):
                model.path = path

            def model_id(model):
                return "mock"

            def run(model, request):
                self.requests.append(request)
                return self.result

        self.fake.ASRModel = FakeModel
        modules = patch.dict(sys.modules, {"pyneat": self.fake})
        modules.start()
        self.addCleanup(modules.stop)
        sys.modules.pop("platforms.sima.asr_backend", None)
        self.addCleanup(sys.modules.pop, "platforms.sima.asr_backend", None)
        self.module = importlib.import_module("platforms.sima.asr_backend")
        with patch.object(self.module, "validate_asr_model_dir"):
            self.asr = self.module.WhisperASR(Path("/fake/model"), language="de")

    def test_signed_pcm_to_audio_tensor_and_transcript(self):
        pcm = np.array([-32768, 0, 16384, 32767], dtype="<i2").tobytes()
        segment = SpeechSegment(pcm=pcm, sample_rate=16000, channels=1, start_ts=0, end_ts=0.1)
        with patch.object(self.module, "suppress_native_stdout", return_value=nullcontext()):
            transcript = self.asr.transcribe(segment)
        request = self.requests[0]
        np.testing.assert_array_equal(request.audio.samples, np.array([-1, 0, .5, 32767 / 32768], dtype=np.float32))
        self.assertEqual(request.audio.kwargs, {"copy": True, "memory": "cpu"})
        self.assertEqual(request.audio.semantic.audio.sample_rate, 16000)
        self.assertEqual(request.audio.semantic.audio.channels, 1)
        self.assertTrue(request.audio.semantic.audio.interleaved)
        self.assertEqual(request.language, "de")
        self.assertEqual(request.asr_task, "transcribe")
        self.assertEqual(transcript.text, "Hallo")
        self.assertEqual(transcript.language, "de")
        self.assertFalse(transcript.ignored)

    def test_invalid_audio_raises_asr_error(self):
        for pcm, rate, channels in ((b"\0", 16000, 1), (b"\0\0", 8000, 1), (b"\0\0", 16000, 2)):
            with self.subTest(pcm=pcm, rate=rate, channels=channels):
                with self.assertRaises(ASRError):
                    self.asr.transcribe(SpeechSegment(pcm=pcm, sample_rate=rate, channels=channels,
                                                      start_ts=0, end_ts=1))
        self.assertEqual(self.requests, [])

    def test_inference_failure_remains_asr_error(self):
        segment = SpeechSegment(pcm=b"\0\0", sample_rate=16000, channels=1, start_ts=0, end_ts=1)
        with patch.object(self.asr._model, "run", side_effect=RuntimeError("runtime unavailable")), \
             patch.object(self.module, "suppress_native_stdout", return_value=nullcontext()):
            with self.assertRaisesRegex(ASRError, "runtime unavailable"):
                self.asr.transcribe(segment)


if __name__ == "__main__":
    unittest.main()