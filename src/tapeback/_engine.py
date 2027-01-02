"""transcribe.cpp in a process of its own: its start, its progress and its end, on the card and then
on the CPU.

A process for each run, as Whisper's is (ADR-003). The engine is native code on a graphics
driver: a crash there ends that process, not the one that holds the transcript. Part of the card
stays taken until the process ends, which in the tray would be for good. And the engine's own
log goes to stderr, which is quoted only when the run fails.

The process gets its arguments and the device last: "gpu", the graphics card if there is one, or
"cpu". Its stdout is a JSON object a line: {"device": "vulkan"} once the model is loaded, then
{"seconds": 60.0} for how far it has got, with whatever it has heard by then, and last the answer,
an object with neither key.
"""

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import IO, Any

from tapeback._device import resolve_device
from tapeback._errors import TapebackError
from tapeback._isolated import Workers, stop_process, worker_command
from tapeback.settings import Settings

# An engine that has not loaded the model by then hangs in a graphics driver. The first start on
# a card, which compiles its programs, took 6 s.
START_SECONDS = 120.0


@dataclass(frozen=True)
class Engine:
    """A model on transcribe.cpp, and the module its process runs."""

    model: str  # "Nemotron-3-Diarization"
    work: str  # "diarization"
    module: str
    vram_floor_mib: int


class EngineFailed(TapebackError):
    """The engine's process ended without an answer."""


def card_then_cpu[Result](
    engine: Engine,
    settings: Settings,
    report: Callable[[str], None],
    run_on: Callable[[str], Result],
) -> Result:
    """What run_on makes on "gpu" when the card is cleared for this work, and on "cpu" when it is
    not, or when the engine fails there."""
    device = resolve_device(
        settings, work=engine.work, vram_floor_mib=engine.vram_floor_mib, report=report
    )
    if device == "cuda":
        try:
            return run_on("gpu")
        except EngineFailed as exc:
            report(f"Warning: {engine.work} failed, trying again on the CPU: {exc}")
    return run_on("cpu")


def run(
    engine: Engine,
    arguments: Iterable[str],
    device: str,
    heard: Callable[[dict[str, Any]], None],
    report: Callable[[str], None],
    workers: Workers | None = None,
) -> dict[str, Any]:
    """The answer of one run. What the engine says on the way, each with its "seconds", goes to
    heard."""
    with (
        tempfile.TemporaryFile() as log,
        (workers or Workers()).start(
            [*worker_command(engine.module), *arguments, device],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            env=_environment(device),
        ) as process,
    ):
        try:
            answer = _listen(process, engine, device, heard, report)
        finally:
            # An answer or not, Ctrl+C included, the card is given back.
            stop_process(process)
        if answer is None:
            raise EngineFailed(_last_words(log, process.returncode))
    return answer


def _environment(device: str) -> dict[str, str]:
    """The engine's. It starts every graphics driver as it is imported, and a broken one would take
    the CPU's run down too. ggml's backtrace would come after the reason it died of."""
    env = os.environ | {"GGML_NO_BACKTRACE": "1"}
    return env if device == "gpu" else env | {"TRANSCRIBE_BACKENDS": "cpu"}


def _listen(
    process: subprocess.Popen[bytes],
    engine: Engine,
    device: str,
    heard: Callable[[dict[str, Any]], None],
    report: Callable[[str], None],
) -> dict[str, Any] | None:
    """The engine's answer; None when it ended without one."""
    hung = threading.Timer(START_SECONDS, process.kill)
    hung.start()
    try:
        for line in process.stdout or ():
            event = None
            with contextlib.suppress(ValueError):
                event = json.loads(line)
            if not isinstance(event, dict):
                continue  # a driver's own words, or a Vulkan layer's
            if "device" in event:
                hung.cancel()
                missing = device == "gpu" and event["device"] == "cpu"
                report(
                    f"{engine.work.capitalize()}: {engine.model} on {event['device']}"
                    + (": Vulkan finds no graphics card" if missing else "")
                )
            elif "seconds" in event:
                heard(event)
            else:
                return event
    finally:
        hung.cancel()
    return None


def _last_words(log: IO[bytes], returncode: int) -> str:
    """The last line the engine wrote, or how its process ended."""
    log.seek(0)
    lines = log.read().decode(errors="replace").strip().splitlines()
    if returncode == -signal.SIGKILL:  # ours, or the system's for want of memory
        return f"the engine did not start in {START_SECONDS:.0f} s, or ran out of memory"
    ended = f"the engine ended with code {returncode}"
    return f"{ended}: {lines[-1]}" if lines else ended
