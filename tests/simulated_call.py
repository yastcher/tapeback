"""A call as the sound server plays it to a running `tapeback start`, a second of it between
two polls: what comes to each recorder, what comes late, what never does, and who dies.

The `recorded` fixture in tests/fixtures.py runs it; the recorders are the fake parecord.
"""

import datetime
import json
import os
import signal
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import Result

from tapeback import cli as cli_module
from tapeback import recorder as recorder_module
from tests.fake_parecord import Calls, gone, wait_until

RATE = 48000
STARTED = datetime.datetime(2026, 12, 28, 23, 10, 45, tzinfo=datetime.UTC)
CHANNELS = ("monitor", "mic")

type Seconds = Mapping[str, Iterable[int]]
# (from second, to second, words) on each side.
type Said = Mapping[str, list[tuple[int, int, str]]]


def session_file() -> Path:
    return Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "session.json"


class SimulatedCall:
    """`tapeback start`'s wait between two polls is a second of the call, by the recorder's
    clock too. Ctrl+C comes after the last one."""

    NAME = "2026-12-28_23-10-45"
    START = ("start", NAME, "--no-diarize", "--no-summarize", "--no-live")

    def __init__(self, recorders: Calls, said: Said, seconds: int, **troubles: Seconds) -> None:
        """`lost`, `late` and `dies`: a channel's seconds whose sound never comes, comes with
        the first one after them, or finds its recorder dying."""
        self._recorders = recorders
        self._said = said
        self._seconds = seconds
        self._lost, self._late, self._dies = (
            {channel: set(row) for channel, row in troubles.pop(name, {}).items()}
            for name in ("lost", "late", "dies")
        )
        assert not troubles
        self._kept: dict[str, list[int]] = {channel: [] for channel in CHANNELS}
        self._passed = 0
        # What came to each side's recorders, at the seconds it was said in.
        self.heard = {channel: np.zeros(seconds * RATE, dtype=np.int16) for channel in CHANNELS}
        # What the terminal said of the recorders, the note and the saved stereo: the
        # `recorded` fixture fills them in.
        self.result: Result
        self.watch: list[str]
        self.note: str
        self.stereo: np.ndarray | None

    def plays(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Let it go by while `tapeback start` records it, on PulseAudio."""
        monkeypatch.setenv("TAPEBACK_TIMEZONE", "UTC")
        monkeypatch.setenv("FAKE_PACTL_INFO", '{"server_name": "pulseaudio"}')
        monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=self.sleep))
        monkeypatch.setattr(recorder_module, "_utc_now", self.clock)
        monkeypatch.setattr(recorder_module, "_ticks", lambda: self.clock().timestamp())

    @staticmethod
    def said_meanwhile(terminal: str) -> list[str]:
        """The terminal's lines between the last one before the recording and the stop."""
        lines = terminal.splitlines()
        begins = lines.index("Or press Ctrl+C to stop and transcribe now.") + 1
        return lines[begins : lines.index("Stopping...") - 1]

    def words(self, channel: str) -> list[tuple[int, int, str]]:
        return [it for it in self._said[channel] if it[0] not in self._lost.get(channel, ())]

    def clock(self) -> datetime.datetime:
        return STARTED + datetime.timedelta(seconds=self._passed)

    def sleep(self, _seconds: float) -> None:
        takes = json.loads(session_file().read_text())["takes"]
        assert wait_until(lambda: len(self._recorders()) == sum(map(len, takes.values())))
        if self._passed == self._seconds:
            raise KeyboardInterrupt
        for channel, row in takes.items():
            if self._passed in self._dies.get(channel, ()):
                _end(row[-1])
            if not gone(row[-1]["pid"]) and self._passed not in self._lost.get(channel, ()):
                self._kept[channel].append(self._passed)
                if self._passed not in self._late.get(channel, ()):
                    self._play(channel, Path(row[-1]["path"]))
        self._passed += 1

    def _play(self, channel: str, wav: Path) -> None:
        """Give the recorder this second and every one kept back before it."""
        tone = (np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE) * 0.5 * 32767).astype(np.int16)
        spoken = {n for begins, ends, _ in self._said[channel] for n in range(begins, ends)}
        for second in self._kept[channel]:
            samples = tone if second in spoken else np.zeros(RATE, dtype=np.int16)
            self.heard[channel][second * RATE : (second + 1) * RATE] = samples
            _record(wav, samples)
        self._kept[channel].clear()


def _record(wav: Path, samples: np.ndarray) -> None:
    """Add to a recorder's file, with the header parecord leaves when it is stopped."""
    with wav.open("r+b") as recording:
        size = recording.seek(0, os.SEEK_END) + recording.write(samples.tobytes())
        for at, count in ((4, size - 8), (40, size - 44)):
            recording.seek(at)
            recording.write(count.to_bytes(4, "little"))


def _end(take: dict) -> None:
    """A recorder whose sound server went away."""
    with Path(take["path"]).with_suffix(".log").open("a") as log:
        log.write("Stream error: Connection terminated\n")
    os.kill(take["pid"], signal.SIGKILL)
    assert wait_until(lambda: gone(take["pid"]))
