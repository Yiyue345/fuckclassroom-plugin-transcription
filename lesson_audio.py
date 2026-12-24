"""Bounded whole-lesson audio staging for the transcription worker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

_RATE = 16000
_IDLE = 90
_DEADLINE = 1800
_ATTEMPTS = 3
_turns = deque()
_changed = threading.Condition()


@contextmanager
def download_turn(check, *, max_concurrent: int = 1):
    # Keep the turn until the caller acquires an ASR slot. By default this bounds
    # concurrent downloads to one stream, preventing WAF throttling.
    limit = max(1, int(max_concurrent))
    ticket = object()
    with _changed:
        _turns.append(ticket)
    try:
        while True:
            # A paused task must not hold the queue lock while waiting.
            check()
            with _changed:
                try:
                    position = _turns.index(ticket)
                except ValueError:
                    position = limit
                if position < limit:
                    break
                _changed.wait(1)
        yield
    finally:
        with _changed:
            if ticket in _turns:
                _turns.remove(ticket)
            _changed.notify_all()


class _ReadGate:
    """Stop pulling packets when the parent is waiting for resume or a worker ACK."""

    def __init__(self):
        self._condition = threading.Condition()
        self._until = 0.0

    def allow(self):
        with self._condition:
            self._until = time.monotonic() + 0.6
            self._condition.notify_all()

    def wait(self):
        with self._condition:
            self._condition.wait_for(lambda: time.monotonic() < self._until)


def _decode(url, path, gate=None):
    import av

    if urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("invalid media scheme")
    if gate:
        gate.wait()
    with av.open(url, timeout=(15, 30), metadata_errors="ignore",
                 options={"protocol_whitelist": "http,https,tcp,tls,crypto"}) as source:
        stream = source.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_RATE)
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, _RATE, 0, "NONE", ""))
            packets = source.demux(stream)
            while True:
                if gate:
                    gate.wait()
                packet = next(packets, None)
                if packet is None:
                    break
                for frame in packet.decode():
                    for part in resampler.resample(frame):
                        audio.writeframesraw(bytes(part.planes[0])[:part.samples * 2])
            for part in resampler.resample(None):
                audio.writeframesraw(bytes(part.planes[0])[:part.samples * 2])


def _attempt(url, path, duration, check, report):
    # Isolate native decoders so a blocked read can be stopped on Windows.
    start = advanced = time.monotonic()
    size = 0
    last_report = start
    with subprocess.Popen(
        [sys.executable, "-I", str(Path(__file__).resolve()), str(path), "--watch"],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:
        try:
            child.stdin.write(json.dumps(url).encode("ascii") + b"\n")
            child.stdin.flush()
            while child.poll() is None:
                # Only renew permission to read after the task has passed its pause check.
                before = time.monotonic()
                check()
                now = time.monotonic()
                blocked = now - before
                start += blocked
                advanced += blocked
                last_report += blocked
                try:
                    child.stdin.write(b".")
                    child.stdin.flush()
                except BrokenPipeError:
                    break
                current = path.stat().st_size if path.exists() else 0
                if current > size:
                    advanced, size = now, current
                if now - advanced >= _IDLE or now - start >= _DEADLINE:
                    raise TimeoutError("音频下载超时")
                if now - last_report >= 5:
                    seconds = size / (2 * _RATE)
                    amount = f"{min(99, int(seconds * 100 / duration))}%" if duration else f"{seconds:.0f} 秒"
                    before = time.monotonic()
                    report(f"正在下载整节音频 {amount}，已等待 {int(now - advanced)} 秒无新增")
                    blocked = time.monotonic() - before
                    start += blocked
                    advanced += blocked
                    last_report = now + blocked
                time.sleep(0.2)
            if child.wait(timeout=3):
                raise OSError("音频读取或解码失败")
        finally:
            if child.poll() is None:
                child.stdin.close()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    with wave.open(str(path), "rb") as audio:
        seconds = audio.getnframes() / _RATE
        if seconds <= 0 or (duration and seconds < duration * 0.98):
            raise OSError("音频长度不足")


def download(url, path, duration, check, report):
    from .errors import LocalTranscriptionError

    for attempt in range(1, _ATTEMPTS + 1):
        check()
        report(f"正在下载整节音频（第 {attempt}/{_ATTEMPTS} 次）")
        try:
            try:
                _attempt(url, path, duration, check, report)
            except BaseException:
                # The child has exited. Preserve cancellation even on Windows file locks.
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return
        except (OSError, EOFError, wave.Error) as exc:
            check()
            reason = "超时" if isinstance(exc, TimeoutError) else "失败或音频不完整"
            if attempt == _ATTEMPTS:
                raise LocalTranscriptionError(f"整节音频下载{reason}，已尝试 {attempt} 次") from exc
            delay = 2 ** attempt
            report(f"音频下载{reason}，{delay} 秒后重试")
            for _ in range(delay):
                check()
                time.sleep(1)


def _watch_parent(gate):
    # Windows venv launchers may outlive the worker. EOF on the worker's pipe
    # reaches the decoder even when the launcher is the immediate parent.
    while os.read(sys.stdin.fileno(), 64):
        gate.allow()
    os._exit(1)


if __name__ == "__main__":
    if sys.argv[2:] == ["--watch"]:
        # Read the header without buffering any subsequent control bytes.
        source = json.loads(sys.stdin.buffer.raw.readline())
        gate = _ReadGate()
        threading.Thread(target=_watch_parent, args=(gate,), daemon=True).start()
    else:
        source = sys.stdin.buffer.read().decode("utf-8")
        gate = None
    _decode(source, sys.argv[1], gate)
