"""Who speaks when, by NVIDIA's Nemotron-3-Diarization on transcribe.cpp (ADR-023).

The model hears up to eight people, needs no account, and tells short replies apart. It gives
no voices: `_voice` makes them from each speaker's own speech, for the profiles and for two
labels that are one person.
"""

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import IO, Any

from tapeback import _voice
from tapeback._device import resolve_device
from tapeback._isolated import stop_process, worker_command
from tapeback._models import PinnedModel, pinned_file
from tapeback._timing import ProgressReporter
from tapeback.models import Diarization, DiarizationSegment
from tapeback.settings import Settings
from tapeback.speaker_merge import join_same_voices

NAME = "Nemotron-3-Diarization"
MODEL = PinnedModel(
    what="speaker model",
    repo="handy-computer/Nemotron-3-Diarization-gguf",
    filename="Nemotron-3-Diarization-Q8_0.gguf",
    revision="dfb4385f5adcd8a108821404b787dbf3835b4590",
    sha256="8bb6dbb3de10c94f2b413e83e0219f6a7c4a86e3a9be3074e2b46e17b9770028",
    size=108664384,
)
# The model and its working memory take about 140 MiB of a card.
VRAM_FLOOR_MIB = 300
# An engine that has not loaded the model by then hangs in a graphics driver. The first start on
# a card, which compiles its programs, took 6 s.
START_SECONDS = 120.0


class EngineFailed(RuntimeError):
    """The engine's process ended without an answer."""


def diarize(settings: Settings, audio_path: Path, report: Callable[[str], None]) -> Diarization:
    """The speakers of a 16 kHz mono WAV, one label a person, with their voices.

    Raises ModelUnavailable when the model cannot be fetched, and EngineFailed when it runs
    neither on the card nor on the CPU.
    """
    model = pinned_file(MODEL, report)
    turns = _turns(model, audio_path, settings, report)
    try:
        voices = _voice.voices_of(audio_path, turns, report)
    except Exception as exc:
        # The turns are good without them, whatever the Hub or onnxruntime died of.
        why = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        report(f"Warning: speakers are not compared by voice: {why}.")
        voices = {}
    found = Diarization(turns, voices, "nemotron")
    return replace(found, segments=join_same_voices(found))


def _turns(
    model: Path, audio_path: Path, settings: Settings, report: Callable[[str], None]
) -> list[DiarizationSegment]:
    device = resolve_device(
        settings, work="diarization", vram_floor_mib=VRAM_FLOOR_MIB, report=report
    )
    if device == "cuda":
        try:
            return _run(model, audio_path, "gpu", report)
        except EngineFailed as exc:
            report(f"Warning: diarization failed, trying again on the CPU: {exc}")
    return _run(model, audio_path, "cpu", report)


def _run(
    model: Path, audio_path: Path, device: str, report: Callable[[str], None]
) -> list[DiarizationSegment]:
    """One run of the engine in a process of its own (`_nemotron_worker`)."""
    with wave.open(str(audio_path), "rb") as wav:
        progress = ProgressReporter("diarize", wav.getnframes() / wav.getframerate(), report)
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            [
                *worker_command("tapeback._nemotron_worker"),
                *(str(model), str(audio_path), device),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            env=_environment(device),
        ) as engine,
    ):
        try:
            answer = _listen(engine, device, progress, report)
        finally:
            # An answer or not, Ctrl+C included, the card is given back.
            stop_process(engine)
        if answer is None:
            raise EngineFailed(_last_words(log, engine.returncode))
    speakers = {speaker for speaker, _start, _end in answer["turns"]}
    if len(speakers) >= answer["most"]:
        report(
            f"Diarization found {len(speakers)} speakers, the most {NAME} can tell apart. If "
            "more people spoke, set TAPEBACK_DIARIZE_ENGINE=pyannote (README, Speaker diarization)."
        )
    # In time order: a word inside two people's turns goes to whoever began first.
    return sorted(
        (
            DiarizationSegment(f"SPEAKER_{speaker - 1:02d}", start / 1000, end / 1000)
            for speaker, start, end in answer["turns"]
        ),
        key=lambda turn: turn.start,
    )


def _environment(device: str) -> dict[str, str]:
    """The engine's. It starts every graphics driver as it is imported, and a broken one would take
    the CPU's run down too. ggml's backtrace would come after the reason it died of."""
    env = os.environ | {"GGML_NO_BACKTRACE": "1"}
    return env if device == "gpu" else env | {"TRANSCRIBE_BACKENDS": "cpu"}


def _listen(
    engine: subprocess.Popen[bytes],
    device: str,
    progress: ProgressReporter,
    report: Callable[[str], None],
) -> dict[str, Any] | None:
    """The engine's answer, its progress reported on the way; None when it ended without one."""
    hung = threading.Timer(START_SECONDS, engine.kill)
    hung.start()
    try:
        for line in engine.stdout or ():
            event = None
            with contextlib.suppress(ValueError):
                event = json.loads(line)
            if not isinstance(event, dict):
                continue  # a driver's own words, or a Vulkan layer's
            if "device" in event:
                hung.cancel()
                missing = device == "gpu" and event["device"] == "cpu"
                report(
                    f"Diarization: {NAME} on {event['device']}"
                    + (": Vulkan finds no graphics card" if missing else "")
                )
            elif "seconds" in event:
                progress.update(event["seconds"])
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
