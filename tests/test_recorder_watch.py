"""The recorder watch: a recorder that dies is restarted after a wait that doubles while
restarts keep dying, and only by the process that started the recording (ADR-022).

The recorders are the fake parecord, dying on cue, and the session file is real; only the
recorder's clock is the test's, so each wait can be stepped to its edge.
"""

import datetime
import json
import os
import re
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tapeback import _session
from tapeback._recorder_watch import RecorderWatch
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests.fake_parecord import gone, kill_leftovers, process_state, wait_until
from tests.fixtures import requires_dbus_next

# Shorter than any wait, and exact both in binary and in a datetime's microseconds, so a
# boundary stepped in it lands on the boundary.
TICK = 2.0**-6

DIED = (
    "Warning: the microphone recorder stopped at HH:MM:SS "
    "(Stream error: Connection terminated). Restarting it."
)
AGAIN = "The microphone is being recorded again from HH:MM:SS."


class _Clock:
    """A recorder's clock that moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = float(int(time.time()))

    def __call__(self) -> datetime.datetime:
        return datetime.datetime.fromtimestamp(self.now, datetime.UTC)


def _masked(lines: list[str]) -> list[str]:
    return [re.sub(r"\b\d\d:\d\d:\d\d\b", "HH:MM:SS", line) for line in lines]


@pytest.fixture
def watched(recording_started, vault_env, monkeypatch):
    """`watched("fake.mic.0")`: a recording on the test's clock whose listed recorders
    die, and a watch over it."""

    def begin(dying: str) -> SimpleNamespace:
        monkeypatch.setenv("FAKE_PARECORD_DIE", dying)
        clock = _Clock()
        recording_started("meeting", clock)
        recorder = Recorder(clock=clock)
        watch = RecorderWatch(recorder, Settings(vault_path=vault_env))
        return SimpleNamespace(watch=watch, clock=clock, recorder=recorder)

    return begin


def _last_mic(fake_parecord):
    return [call for call in fake_parecord() if call.device == "fake.mic"][-1]


def _restarts_after(it, fake_parecord, wait: float) -> None:
    """Not a tick before `wait`, and at `wait` exactly."""
    recorders = len(fake_parecord())
    it.clock.now += wait - TICK
    assert it.watch.poll() == []
    assert len(fake_parecord()) == recorders
    it.clock.now += TICK
    assert _masked(it.watch.poll()) == [AGAIN]
    assert wait_until(lambda: len(fake_parecord()) == recorders + 1)


def test_a_recorder_started_as_its_test_ends_does_not_outlive_it(fake_parecord, tmp_path):
    """Dozens of them once kept this machine busy after a run of failing tests."""
    pid = _session.spawn_take(48000, "fake.mic", tmp_path / "mic.wav")

    kill_leftovers(tmp_path / "fake-bin" / "parecord")

    assert process_state(pid) is None


def test_a_restart_waits_a_second_then_twice_as_long_while_restarts_die(watched, fake_parecord):
    it = watched("fake.mic.0 fake.mic.1")

    assert _masked(it.watch.poll()) == [DIED]
    assert it.watch.restarting == ["the microphone recorder"]
    # Marked for the merge: this take did not run until the stop.
    takes = json.loads(it.recorder.session_file.read_text())["takes"]
    assert (takes["mic"][0].get("ended"), takes["monitor"][0].get("ended")) == (True, None)
    _restarts_after(it, fake_parecord, 1.0)
    assert it.watch.restarting == []
    assert {ch: [Path(t["path"]).name for t in row] for ch, row in it.watch.takes.items()} == {
        "monitor": ["monitor.wav"],
        "mic": ["mic.wav", "mic.1.wav"],
    }

    # The restarted recorder dies at once too: the next wait is twice as long.
    assert wait_until(lambda: gone(_last_mic(fake_parecord).pid))
    assert _masked(it.watch.poll()) == [DIED]
    _restarts_after(it, fake_parecord, 2.0)


def test_the_wait_stops_growing_at_half_a_minute(watched, fake_parecord):
    it = watched(" ".join(f"fake.mic.{n}" for n in range(6)))

    for wait in [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]:
        mic = _last_mic(fake_parecord)
        assert wait_until(lambda mic=mic: gone(mic.pid))
        assert _masked(it.watch.poll()) == [DIED]
        _restarts_after(it, fake_parecord, wait)


@pytest.mark.parametrize(("ran", "wait"), [(30.0 - TICK, 4.0), (30.0, 1.0)])
def test_a_recorder_that_ran_for_the_longest_wait_dies_into_the_shortest_one(
    watched, fake_parecord, ran, wait
):
    it = watched("fake.mic.0 fake.mic.1")
    it.watch.poll()
    _restarts_after(it, fake_parecord, 1.0)
    assert wait_until(lambda: gone(_last_mic(fake_parecord).pid))
    it.watch.poll()
    _restarts_after(it, fake_parecord, 2.0)

    it.clock.now += ran
    os.kill(_last_mic(fake_parecord).pid, signal.SIGKILL)
    assert wait_until(lambda: gone(_last_mic(fake_parecord).pid))
    # Killed, it had no last word on why: the reason is the last line it did write.
    assert _masked(it.watch.poll()) == [
        "Warning: the microphone recorder stopped at HH:MM:SS "
        "(fake parecord recording fake.mic). Restarting it."
    ]
    _restarts_after(it, fake_parecord, wait)


def test_a_watch_in_a_process_that_did_not_start_the_recording_restarts_nothing(
    watched, fake_parecord
):
    """The tray adopts a session it finds at startup; the `tapeback start` that owns it
    is the one to restart its recorders, or two processes would."""
    it = watched("fake.mic.0")
    session = json.loads(it.recorder.session_file.read_text())
    it.recorder.session_file.write_text(json.dumps({**session, "owner": os.getppid()}))
    adopted = it.recorder.session_file.read_bytes()

    assert it.watch.poll() == []
    it.clock.now += 60.0
    assert it.watch.poll() == []
    assert it.watch.restarting == []
    assert len(fake_parecord()) == 2
    assert it.recorder.session_file.read_bytes() == adopted


def test_a_stop_that_claims_the_session_during_the_wait_gets_no_new_recorder(
    watched, fake_parecord
):
    it = watched("fake.mic.0")
    assert _masked(it.watch.poll()) == [DIED]
    session = json.loads(it.recorder.session_file.read_text())
    it.recorder.session_file.write_text(json.dumps({**session, "stopping": os.getpid()}))

    it.clock.now += 1.0
    assert it.watch.poll() == []
    assert it.watch.restarting == []
    assert len(fake_parecord()) == 2


def test_a_restart_that_cannot_start_says_so_and_tries_again_later(
    watched, fake_parecord, monkeypatch, tmp_path
):
    it = watched("fake.mic.0")
    fake_path = os.environ["PATH"]
    it.watch.poll()
    (tmp_path / "no-parecord").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no-parecord"))

    it.clock.now += 1.0
    assert it.watch.poll() == [
        "Warning: the microphone recorder could not be restarted "
        "([Errno 2] No such file or directory: 'parecord'). Retrying."
    ]
    assert it.watch.restarting == ["the microphone recorder"]
    monkeypatch.setenv("PATH", fake_path)
    _restarts_after(it, fake_parecord, 2.0)


def test_a_ctrl_c_during_a_restart_leaves_the_new_recorder_where_a_stop_finds_it(
    watched, fake_parecord
):
    """SIGINT reaches the terminal's whole process group; a recorder spawned a moment
    after it misses it, and must be in session.json, or no stop would ever end it."""
    it = watched("fake.mic.0")
    real_spawn = _session.spawn_recorder

    def spawn_then_interrupted(command, log):
        pid = real_spawn(command, log)
        os.kill(os.getpid(), signal.SIGINT)
        return pid

    with (
        patch.object(_session, "spawn_recorder", spawn_then_interrupted),
        pytest.raises(KeyboardInterrupt),
    ):
        it.recorder.restart("mic")

    assert wait_until(lambda: len(fake_parecord()) == 3)
    takes = json.loads(it.recorder.session_file.read_text())["takes"]["mic"]
    assert [take["pid"] for take in takes] == [
        call.pid for call in fake_parecord() if call.device == "fake.mic"
    ]


@requires_dbus_next
def test_the_tray_restarts_a_recorder_of_its_own_recording_and_its_tooltip_says_so(
    tray_app, watched, fake_parecord
):
    it = watched("fake.mic.0")
    tray_app._recorder = it.recorder
    tray_app._state = type(tray_app._state).RECORDING

    tray_app._poll_recorders()

    assert tray_app._tooltip_text() == "Recording (meeting) — restarting the microphone recorder"
    tray_app._sni.set_tooltip.assert_called_once_with("tapeback", tray_app._tooltip_text())
    it.clock.now += 1.0
    tray_app._poll_recorders()
    assert wait_until(lambda: len(fake_parecord()) == 3)
    assert tray_app._tooltip_text() == "Recording (meeting)"


@requires_dbus_next
def test_a_tray_that_adopted_a_recording_restarts_none_of_its_recorders(
    tray_app, watched, fake_parecord
):
    it = watched("fake.mic.0")
    session = json.loads(it.recorder.session_file.read_text())
    it.recorder.session_file.write_text(json.dumps({**session, "owner": os.getppid()}))
    tray_app._recorder = it.recorder
    tray_app._state = type(tray_app._state).RECORDING

    tray_app._poll_recorders()
    it.clock.now += 60.0
    tray_app._poll_recorders()

    assert tray_app._tooltip_text() == "Recording (meeting)"
    assert len(fake_parecord()) == 2
