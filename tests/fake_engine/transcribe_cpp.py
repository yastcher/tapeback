"""transcribe.cpp as `_nemotron_worker` uses it, first on the PYTHONPATH of the engine's process.

It hears the tones of `tones.py` and answers as the real package does, its speakers numbered
from 1 in the order they are first heard. Only what the worker touches is here, and
tests/test_nemotron_engine.py holds it to the real package. FAKE_ENGINE spoils it:
"no card", "the card fails", "the card crashes", "a chatty driver", "fails", "hangs",
"dies" (without a word), "the driver crashes", "the driver hangs", "two labels" (everyone gets
another one at 20 s).
"""

import ctypes
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from tones import who_speaks  # ty: ignore[unresolved-import] -- beside it on that path

RATE = 16000
MOOD = os.environ.get("FAKE_ENGINE", "")
NEW_LABEL_MS = 20_000 if MOOD == "two labels" else sys.maxsize


def _crash(reason: bytes) -> None:
    sys.stderr.buffer.write(reason + b"\n")
    sys.stderr.flush()
    if "GGML_NO_BACKTRACE" not in os.environ:  # as ggml's abort looks for it
        print("[Inferior 1 (process 1) detached]", file=sys.stderr, flush=True)
    ctypes.CDLL(None).prctl(4, 0)  # PR_SET_DUMPABLE: no core dump for the system to keep
    os.abort()


if MOOD == "dies":
    sys.exit(3)
# The real package starts every graphics driver as it is imported, but for the backends left out.
if os.environ.get("TRANSCRIBE_BACKENDS") != "cpu":
    if MOOD == "the driver crashes":
        _crash(
            b"fake engine: \xff vk_icdNegotiateLoaderICDInterfaceVersion"
        )  # not every one is UTF-8
    if MOOD == "the driver hangs":
        time.sleep(60)


class TranscribeError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackendDevice:
    kind: str
    device_type: str


@dataclass(frozen=True)
class SpeakerSegment:
    t0_ms: int
    t1_ms: int
    speaker_id: int
    p: float


@dataclass(frozen=True)
class DiarizeUpdate:
    segments: tuple[SpeakerSegment, ...]
    processed_ms: int


@dataclass(frozen=True)
class DiarizeInfo:
    sample_rate: int = RATE
    max_speakers: int = 8


def backends() -> list[BackendDevice]:
    card = BackendDevice(kind="vulkan", device_type="gpu")
    shared = BackendDevice(kind="vulkan", device_type="igpu")
    cpu = BackendDevice(kind="cpu", device_type="cpu")
    return [shared, cpu] if MOOD == "no card" else [shared, card, cpu]


class _Closing:
    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        pass


class Model(_Closing):
    diarize_info = DiarizeInfo()

    def __init__(self, path, *, backend: str = "auto", device: BackendDevice | None = None) -> None:
        with open(path, "rb"):
            pass
        print("fake engine: loading the model", file=sys.stderr)
        if MOOD == "a chatty driver":  # on stdout, where the answer goes
            sys.stdout.buffer.write(b"MESA: warning: \xff a layer is loaded\n42\n")
            sys.stdout.flush()
        self.on_card = device is not None and device.device_type == "gpu"
        assert self.on_card or backend == "cpu"
        if MOOD == "fails" or (MOOD == "the card fails" and self.on_card):
            raise TranscribeError("loading the model: out of memory (status 9)")

    def diarize_session(self) -> "DiarizeSession":
        return DiarizeSession(self)


class DiarizeSession(_Closing):
    def __init__(self, model: Model) -> None:
        self._model = model

    def stream(self) -> "DiarizeStream":
        return DiarizeStream(self._model)


@dataclass
class DiarizeStream:
    model: Model
    pieces: list[np.ndarray] = field(default_factory=list)

    def feed(self, pcm: np.ndarray) -> DiarizeUpdate:
        if MOOD == "the card crashes" and self.model.on_card:
            _crash(b"fake engine: vk::DeviceLostError")
        if MOOD == "hangs":
            time.sleep(60)
        assert pcm.dtype == np.float32
        self.pieces.append(pcm)
        return DiarizeUpdate((), 0)

    def flush(self) -> DiarizeUpdate:
        sound = np.concatenate(self.pieces) if self.pieces else np.zeros(0, np.float32)
        numbers: dict[tuple[str, bool], int] = {}
        turns = [
            SpeakerSegment(
                t0_ms=round(start * 1000),
                t1_ms=round(end * 1000),
                speaker_id=numbers.setdefault(
                    (who, start * 1000 >= NEW_LABEL_MS), len(numbers) + 1
                ),
                p=float("nan"),
            )
            for who, start, end in who_speaks(sound, RATE)
        ]
        # As the engine gives them: one speaker's turns after another's.
        turns.sort(key=lambda turn: (turn.speaker_id, turn.t0_ms))
        return DiarizeUpdate(tuple(turns), round(len(sound) / RATE * 1000))
