"""Parent side of out-of-process transcription.

Spawns `tapeback._worker`, streams its events back, and converts them into the same
`(segments, info)` a direct `Whisper.transcribe` call returns — so callers do not
have to know which side of a process boundary the work happened on.

Why this exists is in `_worker`'s docstring: a CUDA out-of-memory permanently leaks
VRAM inside the process that hit it, and the only reliable way to give that memory
back is for the process to end.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tapeback._errors import TapebackError
from tapeback._interrupts import interrupts_held
from tapeback._worker import (
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_INFO,
    EVENT_SEGMENT,
    EVENT_STATUS,
    WORKER_SETTINGS,
)
from tapeback.models import Segment, Word
from tapeback.settings import Settings

# How long to wait for a worker to exit after we ask it to stop, before killing it.
WORKER_SHUTDOWN_TIMEOUT_SEC = 10.0


def worker_command(module: str) -> list[str]:
    """How to run a tapeback module in a process of its own. -P: `-m` alone puts the directory
    tapeback was started in first on the import path, whoever's files lie there."""
    return [sys.executable, "-P", "-m", module]


class WorkerFailed(TapebackError):
    """The worker exited without delivering a result."""


class Workers:
    """The processes one model runs in, one after another. The terminal's Ctrl+C does not reach
    them: tapeback ends them itself, from another thread too, and then begins no other."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._at_work: subprocess.Popen[Any] | None = None
        self._given_up = False

    def start(self, command: list[str], **options: Any) -> subprocess.Popen[Any]:
        with self._lock:
            if self._given_up:
                raise WorkerFailed("nobody waits for it any more")
            self._at_work = subprocess.Popen(command, start_new_session=True, **options)
            _AT_WORK.add(self._at_work)
            return self._at_work

    def give_up(self) -> None:
        with self._lock:
            self._given_up = True
            if self._at_work is not None:
                stop_process(self._at_work)


_AT_WORK: weakref.WeakSet[subprocess.Popen[Any]] = weakref.WeakSet()


@atexit.register
def _end_what_is_at_work() -> None:
    """The tray quits with a thread at work, which does not live on to end its model."""
    for process in list(_AT_WORK):
        stop_process(process)


def run_program(
    command: list[str], *, timeout: float | None = None
) -> subprocess.CompletedProcess[bytes]:
    """`subprocess.run` for one that ends with tapeback, the tray quit for instance. What is typed
    in the terminal it would take for commands, and Ctrl+C there is for tapeback, which ends it."""
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        _AT_WORK.add(process)
        try:
            out, err = process.communicate(timeout=timeout)
        except BaseException:
            process.kill()
            raise
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def job_settings(settings: Settings) -> dict[str, Any]:
    """The subset of settings the worker needs, as JSON-safe values.

    An explicit allow-list rather than a full dump: `Settings` carries `hf_token` and
    `llm_api_key`, and a process that only transcribes audio has no use for either.
    """
    payload: dict[str, Any] = {}
    for name in WORKER_SETTINGS:
        value = getattr(settings, name)
        payload[name] = list(value) if isinstance(value, tuple) else value
    return payload


def _to_segment(data: dict[str, Any]) -> Segment:
    words = None
    if data.get("words"):
        words = [
            Word(start=w["start"], end=w["end"], word=w["word"], probability=w["probability"])
            for w in data["words"]
        ]
    return Segment(
        start=data["start"],
        end=data["end"],
        text=data["text"],
        words=words,
        speaker=data.get("speaker"),
    )


class IsolatedWhisper:
    """Whisper in a process of its own for each channel."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # The one asked for. The worker resolves the real one: doing it here as well would
        # wait out the thermal clamp twice.
        self.device: str = settings.device
        self._workers = Workers()

    def describe(self) -> str:
        """The worker reports the device it got as a status line of its own."""
        return f"Whisper: {self._settings.stt_model} in an isolated worker"

    def give_up(self) -> None:
        self._workers.give_up()

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str,
        on_status: Callable[[str], None],
        language_override: str | None = None,
    ) -> tuple[list[Segment], dict[str, Any]]:
        return transcribe_isolated(
            audio_path,
            self._settings,
            stage=stage,
            on_status=on_status,
            language_override=language_override,
            workers=self._workers,
        )


def _event(line: str) -> dict[str, Any]:
    """Empty for anything the worker's dependencies printed to stdout: not ours to interpret, but
    not worth failing over either."""
    event = None
    with contextlib.suppress(ValueError):
        event = json.loads(line)
    return event if isinstance(event, dict) else {}


def _listen(stdout: Iterable[str], lines: list[str], on_status: Callable[[str], None]) -> None:
    """Each line is kept before it is read: Ctrl+C in between would lose a phrase."""
    for line in stdout:
        lines.append(line)
        event = _event(line)
        if event.get("type") == EVENT_STATUS:
            on_status(event["message"])


@dataclass
class _Heard:
    """What the worker has said of the channel."""

    info: dict[str, Any] = field(default_factory=dict)
    segments: list[Segment] = field(default_factory=list)
    done: bool = False
    error: str | None = None


def _heard(lines: Iterable[str]) -> _Heard:
    """The whole channel, or the most of it: the CPU begins from the start where the card failed,
    and may break off sooner than the card did."""
    runs = [_Heard()]
    for event in map(_event, lines):
        kind = event.get("type")
        if kind == EVENT_INFO:
            runs.append(_Heard(event["data"]))
        elif kind == EVENT_SEGMENT:
            runs[-1].segments.append(_to_segment(event["data"]))
        elif kind == EVENT_DONE:
            runs[-1].done = True
        elif kind == EVENT_ERROR:
            runs[-1].error = event["message"]
    last = runs[-1]
    if last.done:
        return last
    furthest = max(reversed(runs), key=lambda run: run.segments[-1].end if run.segments else 0.0)
    return replace(furthest, error=last.error)


def transcribe_isolated(
    audio_path: Path,
    settings: Settings,
    *,
    stage: str = "transcribe",
    on_status: Callable[[str], None],
    language_override: str | None = None,
    workers: Workers | None = None,
) -> tuple[list[Segment], dict[str, Any]]:
    """Transcribe in a child process, returning what it delivered.

    Segments that arrived before a crash are kept: each is a complete line, so a
    worker killed by the OOM killer — or by the user — still leaves usable work
    behind. That is reported as a partial result rather than raised as an error,
    matching what an in-process interrupt does.
    """
    job = json.dumps(
        {
            "settings": job_settings(settings),
            "audio_path": str(audio_path),
            "stage": stage,
            "language_override": language_override,
        }
    )
    process = (workers or Workers()).start(
        worker_command("tapeback._worker"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stdin, stdout = process.stdin, process.stdout
    if stdin is None or stdout is None:  # pragma: no cover — both were opened as PIPEs
        stop_process(process)
        raise WorkerFailed("transcription worker pipes were not created")

    lines: list[str] = []
    try:
        stdin.write(job)
        stdin.close()
        _listen(stdout, lines, on_status)
    except KeyboardInterrupt:
        with contextlib.suppress(KeyboardInterrupt), interrupts_held():  # again means the same
            stop_process(process)
            _listen(stdout, lines, on_status)  # what was on its way
        heard = _heard(lines)
        on_status(f"Interrupted — keeping the {len(heard.segments)} segments the worker sent.")
        return heard.segments, heard.info | {"partial": True, "interrupted": True}
    finally:
        stop_process(process)
        stdout.close()

    heard = _heard(lines)
    if heard.done:
        return heard.segments, heard.info | {"partial": False}

    why = heard.error or f"transcription worker exited with code {process.returncode}"
    if not heard.segments:
        raise WorkerFailed(why)
    # Still worth keeping: this is the out-of-memory path the isolation exists for.
    on_status(
        f"Worker stopped early ({why}) — keeping the {len(heard.segments)} segments it produced."
    )
    return heard.segments, heard.info | {"partial": True}


def stop_process(process: subprocess.Popen[Any]) -> None:
    """Ask a worker to exit, then insist. Returning its VRAM is the whole point."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=WORKER_SHUTDOWN_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
