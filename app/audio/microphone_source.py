"""Live microphone audio source backed by ALSA arecord."""

from __future__ import annotations

import subprocess
import time
from typing import Optional

from app.audio.base import AudioSource
from app.errors import AudioSourceError
from app.logging_setup import StageLogger
from app.types import AudioChunk

_log = StageLogger("AUDIO")


class MicrophoneAudioSource(AudioSource):
    """Read PCM audio from a live ALSA microphone via arecord."""

    def __init__(self, device: str = "default", chunk_ms: int = 100) -> None:
        self._device = device
        self._chunk_ms = chunk_ms
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._buffer = bytearray()
        self._chunk_size = max(1, int(16000 * (chunk_ms / 1000.0) * 2))
        self._started = False

    def start(self) -> None:
        if self._started:
            return

        cmd = [
            "arecord",
            "-D",
            self._device,
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
            "-t",
            "raw",
            "-q",
            "-",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
            )
        except FileNotFoundError as exc:
            raise AudioSourceError("arecord is not installed or not available on PATH") from exc

        # Fail fast when arecord rejects the device or capture format. Without
        # checking, its closed stdout looks like a normal end-of-stream and
        # the app exits after ASR warm-up with no useful explanation.
        try:
            self._proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            pass
        else:
            detail = self._read_stderr(self._proc)
            return_code = self._proc.returncode
            self._close_pipes(self._proc)
            self._proc = None
            message = f"arecord exited during microphone startup (exit code {return_code})"
            if detail:
                message += f": {detail}"
            raise AudioSourceError(message)

        self._started = True
        _log.info(f"live capture started on device={self._device!r}")

    def read(self) -> Optional[AudioChunk]:
        if not self._started or self._proc is None or self._proc.stdout is None:
            raise AudioSourceError("MicrophoneAudioSource.read() called before start()")

        while len(self._buffer) < self._chunk_size:
            chunk = self._proc.stdout.read(self._chunk_size)
            if not chunk:
                # A microphone is a live source, so EOF is not a normal end of
                # input. Recover if arecord dies instead of letting the main
                # loop mistake it for a completed recording and exit.
                self._restart_after_eof()
                continue
            self._buffer.extend(chunk)

        pcm = bytes(self._buffer[: self._chunk_size])
        del self._buffer[: self._chunk_size]
        return AudioChunk(
            pcm=pcm,
            sample_rate=16000,
            channels=1,
            timestamp=0.0,
        )

    def stop(self) -> None:
        if self._proc is not None:
            proc = self._proc
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            self._close_pipes(proc)
            self._proc = None
            self._started = False
            _log.info(f"live capture stopped on device={self._device!r}")

    def _restart_after_eof(self) -> None:
        proc = self._proc
        if proc is None:
            raise AudioSourceError("Microphone capture ended without an arecord process")

        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            # EOF with a still-running child is unexpected too; terminate it
            # before opening another capture stream.
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

        return_code = proc.returncode
        detail = self._read_stderr(proc)
        self.stop()
        self._buffer.clear()
        message = f"arecord stopped unexpectedly (exit code {return_code})"
        if detail:
            message += f": {detail}"
        _log.error(f"{message}; retrying microphone capture")

        while True:
            time.sleep(1)
            try:
                self.start()
                return
            except AudioSourceError as exc:
                _log.error(f"microphone restart failed: {exc}; retrying in 2 seconds")
                time.sleep(2)

    @staticmethod
    def _read_stderr(proc: subprocess.Popen[bytes]) -> str:
        if proc.stderr is None:
            return ""
        try:
            return proc.stderr.read().decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    @staticmethod
    def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
