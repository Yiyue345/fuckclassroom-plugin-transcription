"""Exercise decode failures and cancellation through the real chunk scheduler."""

from __future__ import annotations

import importlib.util
import struct
import sys
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "transcription_cleanup_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
engine_spec = importlib.util.spec_from_file_location(f"{PACKAGE}.engine", ROOT / "engine.py")
assert engine_spec and engine_spec.loader
engine = importlib.util.module_from_spec(engine_spec)
sys.modules[engine_spec.name] = engine
# Stub the two host contracts; exercise the plugin's real scheduler and decoder
# without a running host or a Whisper model.
config_module = types.ModuleType("fuckclassroom.core.config")
config_module.AppConfig = object
plugins_module = types.ModuleType("fuckclassroom.core.plugins")
plugins_module.PluginServiceError = RuntimeError
with patch.dict(sys.modules, {
    "fuckclassroom.core.config": config_module,
    "fuckclassroom.core.plugins": plugins_module,
}):
    engine_spec.loader.exec_module(engine)


def service():
    return engine.LocalTranscriptionService(SimpleNamespace(
        audio_prefetch_queue_size=1, asr_use_batched=False, asr_batch_size=1,
    ))


class ChunkCleanupTests(unittest.TestCase):
    def test_stalled_media_connection_has_a_timeout(self):
        try:
            import av
            import numpy  # noqa: F401 - required by the real decoder
        except ImportError:
            self.skipTest("PyAV / NumPy are not installed")

        release_response = threading.Event()

        class StalledMedia(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "1000000")
                self.end_headers()
                release_response.wait(3)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), StalledMedia)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            started = time.monotonic()
            transcription = service()
            with patch.object(engine, "_REMOTE_OPEN_TIMEOUT_SECONDS", 0.1), patch.object(
                engine, "_REMOTE_READ_TIMEOUT_SECONDS", 0.1,
            ), patch.object(transcription, "_can_pipeline_remote_audio", return_value=True), patch.object(
                transcription, "_transcribe_single_stream",
            ) as fallback:
                with self.assertRaises(engine.LocalTranscriptionError):
                    transcription._transcribe_with_model(
                        object(), f"http://127.0.0.1:{server.server_port}/video", 1200, None,
                    )
                fallback.assert_not_called()
            self.assertLess(time.monotonic() - started, 2)
        finally:
            release_response.set()
            server.shutdown()
            server.server_close()
            thread.join(2)

    def test_stalled_range_seek_has_a_protocol_timeout(self):
        try:
            import av  # noqa: F401 - required by the real decoder
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("PyAV / NumPy are not installed")

        size = 44 + 16000 * 60 * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI", b"RIFF", size - 8, b"WAVE", b"fmt ",
            16, 1, 1, 16000, 32000, 2, 16, b"data", size - 44,
        )
        release_response = threading.Event()
        seek_requested = threading.Event()

        class RangeMedia(BaseHTTPRequestHandler):
            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
                if start >= 44 + 30 * 16000 * 2:
                    seek_requested.set()
                    release_response.wait(3)
                try:
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size - start))
                    self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
                    self.end_headers()
                    offset = start
                    while offset < size:
                        count = min(32768, size - offset)
                        chunk = header[offset:offset + count] if offset < 44 else b""
                        self.wfile.write(chunk + b"\0" * (count - len(chunk)))
                        offset += count
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), RangeMedia)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            started = time.monotonic()
            with patch.object(engine, "_REMOTE_OPEN_TIMEOUT_SECONDS", 0.2), patch.object(
                engine, "_REMOTE_READ_TIMEOUT_SECONDS", 0.2,
            ):
                try:
                    engine._decode_audio_chunk(
                        f"http://127.0.0.1:{server.server_port}/audio.wav", 30, 31, 16000,
                    )
                except engine.LocalTranscriptionError:
                    pass
            self.assertTrue(seek_requested.is_set(), "test must reach a new Range request during seek")
            self.assertLess(time.monotonic() - started, 2)
        finally:
            release_response.set()
            server.shutdown()
            server.server_close()
            thread.join(2)

    def test_decode_failure_stops_other_workers_without_progress_rpc(self):
        other_started = threading.Event()
        release_rpc = threading.Event()
        finished = threading.Event()
        foreign_calls = []
        errors = []

        class Progress:
            def __init__(self):
                self.owner = threading.get_ident()

            def __call__(self, percent, message):
                pass

            def raise_if_cancelled(self):
                if threading.get_ident() != self.owner:
                    foreign_calls.append(threading.get_ident())
                    release_rpc.wait(3)

        def decode(url, start, end, rate, cancel_check):
            if start == 0:
                if not other_started.wait(1):
                    raise RuntimeError("second decoder did not start")
                raise EOFError("media connection ended")
            other_started.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                cancel_check()
                time.sleep(0.001)
            raise RuntimeError("decoder was not stopped")

        def run():
            try:
                service()._transcribe_chunked_remote(
                    object(), "https://example.test/video", 1200, Progress(),
                )
            except BaseException as exc:
                errors.append(exc)
            finally:
                finished.set()

        with patch.object(engine, "_decode_audio_chunk", side_effect=decode):
            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(finished.wait(0.5), "decode failure is stuck waiting for cleanup")
            finally:
                release_rpc.set()
                thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertEqual(foreign_calls, [], "decode workers must not use the owner's RPC connection")
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], engine._ChunkedDecodeError)
        self.assertIsInstance(errors[0].__cause__, EOFError)

    def test_decoder_timeout_is_an_error_instead_of_an_unfinished_future(self):
        reports = []

        def progress(percent, message):
            reports.append(message)
            if len(reports) > 4:
                raise AssertionError("completed TimeoutError future was polled repeatedly")

        with patch.object(engine, "_decode_audio_chunk", side_effect=TimeoutError("read timed out")):
            with self.assertRaises(engine.LocalTranscriptionError) as caught:
                service()._transcribe_chunked_remote(
                    object(), "https://example.test/video", 1200, progress,
                )
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)

    def test_media_timeout_does_not_enter_unbounded_whole_stream_fallback(self):
        transcription = service()
        with patch.object(transcription, "_can_pipeline_remote_audio", return_value=True), patch.object(
            engine, "_decode_audio_chunk", side_effect=TimeoutError("read timed out"),
        ), patch.object(transcription, "_transcribe_single_stream") as fallback:
            with self.assertRaises(engine.LocalTranscriptionError):
                transcription._transcribe_with_model(object(), "https://example.test/video", 1200, None)
            fallback.assert_not_called()

    def test_failure_reaches_whole_stream_fallback(self):
        transcription = service()
        with patch.object(transcription, "_can_pipeline_remote_audio", return_value=True), patch.object(
            engine, "_decode_audio_chunk", side_effect=EOFError("media connection ended"),
        ), patch.object(
            transcription, "_transcribe_single_stream", return_value=(["fallback result"], 1200),
        ) as fallback:
            self.assertEqual(
                transcription._transcribe_with_model(object(), "https://example.test/video", 1200, None),
                (["fallback result"], 1200),
            )
            fallback.assert_called_once()

    def test_user_cancellation_stops_prefetch_before_returning(self):
        started = threading.Event()
        finished = threading.Event()

        class Cancelled(RuntimeError):
            pass

        class Progress:
            def __call__(self, percent, message):
                pass

            def log(self, message, level="info"):
                if message.startswith("音频预取队列") and not started.wait(1):
                    raise AssertionError("decoder did not start")

            def raise_if_cancelled(self):
                if started.is_set():
                    raise Cancelled("user cancelled")

        def decode(url, start, end, rate, cancel_check):
            started.set()
            try:
                while True:
                    cancel_check()
                    time.sleep(0.001)
            finally:
                finished.set()

        with patch.object(engine, "_decode_audio_chunk", side_effect=decode):
            with self.assertRaises(Cancelled):
                service()._transcribe_chunked_remote(
                    object(), "https://example.test/video", 1200, Progress(),
                )
        self.assertTrue(finished.is_set())


if __name__ == "__main__":
    unittest.main()
