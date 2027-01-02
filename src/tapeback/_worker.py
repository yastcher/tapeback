"""Out-of-process transcription worker.

Run as ``python -m tapeback._worker``. Reads one JSON job from stdin, writes
newline-delimited JSON events to stdout, exits.

The point is memory, not parallelism. A CUDA out-of-memory during model load leaks
its allocation on ctranslate2's C++ side for the life of the process — measured, free
VRAM went 3674 MiB to 95 MiB and never came back, which then starved diarization too.
Nothing reachable from Python can release it. A separate process can simply die, and
the kernel reclaims the device memory with it.

The protocol is deliberately plain text so the parent can keep whatever arrived before
a crash: every segment is a complete line, sent as soon as it is decoded, so a worker killed
mid-run still leaves the parent holding everything it had decoded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tapeback._errors import TapebackError
from tapeback._stt_models import WHISPER_SETTINGS
from tapeback.models import Segment

# Settings the worker needs. An explicit list, not the whole model: credentials have no
# business crossing into a process that only transcribes audio.
WORKER_SETTINGS = (
    "stt_backend",
    "stt_model",
    "language",
    "device",
    *WHISPER_SETTINGS,
    "min_free_vram_mib",
    "thermal_clamp_check",
    "thermal_clamp_wait",
    "thermal_clamp_cpu_fallback",
)

EVENT_STATUS = "status"
# The language and duration of the channel, before its segments. A second one opens them anew:
# CUDA failed half-way, and the CPU began from the start.
EVENT_INFO = "info"
EVENT_SEGMENT = "segment"
EVENT_DONE = "done"
EVENT_ERROR = "error"


def emit(stream: Any, event: str, **payload: Any) -> None:
    """Write one event as a self-contained line and flush it.

    Flushing per event is the whole contract: a line the parent has read is a line it
    keeps even if this process is killed a moment later.
    """
    stream.write(json.dumps({"type": event, **payload}, ensure_ascii=False) + "\n")
    stream.flush()


def _segment_payload(segment: Segment) -> dict[str, Any]:
    words = None
    if segment.words:
        words = [
            {"start": w.start, "end": w.end, "word": w.word, "probability": w.probability}
            for w in segment.words
        ]
    return {
        "start": segment.start,
        "end": segment.end,
        "text": segment.text,
        "speaker": segment.speaker,
        "words": words,
    }


def run_job(job: dict[str, Any], stdout: Any) -> int:
    """Transcribe one file, streaming events to ``stdout``. Returns an exit code."""
    # Imported here, not at module scope: the parent spawns this module for its side
    # effect of isolating a ~10s ML import that must not run when the job is invalid.
    from tapeback._whisper import Whisper  # noqa: PLC0415
    from tapeback.settings import Settings  # noqa: PLC0415

    def report(message: str) -> None:
        emit(stdout, EVENT_STATUS, message=message)

    whisper = Whisper(Settings(**job["settings"]), report)
    report(whisper.describe())

    for said in whisper.hear(
        Path(job["audio_path"]),
        stage=job.get("stage", "transcribe"),
        on_status=report,
        language_override=job.get("language_override"),
    ):
        if isinstance(said, Segment):
            emit(stdout, EVENT_SEGMENT, data=_segment_payload(said))
        else:
            emit(stdout, EVENT_INFO, data=said)
    emit(stdout, EVENT_DONE)
    return 0


def main() -> int:
    raw = sys.stdin.read()
    try:
        job = json.loads(raw)
    except ValueError as exc:
        emit(sys.stdout, EVENT_ERROR, message=f"invalid job: {exc}")
        return 2
    try:
        return run_job(job, sys.stdout)
    except KeyboardInterrupt:  # the parent has every segment, and says so
        return 130
    except BaseException as exc:  # the process boundary: report, never traceback
        own = isinstance(exc, TapebackError)
        emit(sys.stdout, EVENT_ERROR, message=str(exc) if own else f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
