"""The recorder watch: a recorder that dies is restarted after a wait that doubles while
restarts keep dying, one that gets no sound is told of, when the sound of each was heard is
noted, and only the process that started the recording does any of it (ADR-022).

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
from unittest.mock import MagicMock, patch

import pytest

from tapeback import _session
from tapeback._recorder_watch import RecorderWatch
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests.fake_parecord import gone, kill_leftovers, process_state, wait_until
from tests.fixtures import create_mono_wav_segments, requires_dbus_next

# Shorter than any wait, and exact both in binary and in a datetime's microseconds, so a
# boundary stepped in it lands on the boundary.
TICK = 2.0**-6

DIED = (
    "Warning: the microphone recorder stopped at HH:MM:SS "
    "(Stream error: Connection terminated). Restarting it."
)
LOST = (
    "Warning: the microphone is not being recorded: no sound has come to its recorder since "
    "HH:MM:SS."
)
# With no word from the sound server on which one it is.
HELPS = (
    "  Restarting the sound server may help\n"
    "  (every app loses sound for a moment; the recording goes on by itself)"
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
    _hears(it, "monitor")
    it.clock.now += wait - TICK
    assert it.watch.poll() == []
    assert len(fake_parecord()) == recorders
    it.clock.now += TICK
    assert it.watch.poll() == []
    assert wait_until(lambda: len(fake_parecord()) == recorders + 1)


def _takes(it, channel: str) -> list[dict]:
    return json.loads(it.recorder.session_file.read_text())["takes"][channel]


def _hears(it, channel: str, seconds: float = 1.0) -> None:
    with Path(_takes(it, channel)[-1]["path"]).open("ab") as recording:
        recording.write(bytes(round(seconds * 48000) * 2))


def _polls_on(it, seconds: int, *hearing: str) -> list[str]:
    """What the watch says over so many polls, a second apart, while sound comes to the
    monitor, and to the channels named."""
    said = []
    for _ in range(seconds):
        it.clock.now += 1.0
        for channel in ("monitor", *hearing):
            _hears(it, channel)
        said += _masked(it.watch.poll())
    return said


def _heard(it, channel: str) -> list[list[float]]:
    """When the sound of the channel's last take was heard: [seconds of it before, since]."""
    return [[byte / 96000, second] for byte, second in _takes(it, channel)[-1]["heard"]]


def test_a_recorder_started_as_its_test_ends_does_not_outlive_it(fake_parecord, tmp_path):
    """Dozens of them once kept this machine busy after a run of failing tests."""
    pid = _session.spawn_take(48000, "fake.mic", tmp_path / "mic.wav")

    kill_leftovers(tmp_path / "fake-bin" / "parecord")

    assert process_state(pid) is None


def test_a_restart_waits_a_second_then_twice_as_long_while_restarts_die(watched, fake_parecord):
    it = watched("fake.mic.0 fake.mic.1")

    assert _masked(it.watch.poll()) == [DIED]
    assert it.watch.lost == ["the microphone"]
    # Noted for the merge: this take did not run until the stop.
    assert [_takes(it, channel)[0].get("ended") for channel in ("mic", "monitor")] == [0.0, None]
    _restarts_after(it, fake_parecord, 1.0)
    names = {ch: [Path(t["path"]).name for t in row] for ch, row in it.watch.takes.items()}
    assert names == {"monitor": ["monitor.wav"], "mic": ["mic.wav", "mic.1.wav"]}

    # The restarted recorder dies at once too: the next wait is twice as long.
    assert wait_until(lambda: gone(_last_mic(fake_parecord).pid))
    assert _masked(it.watch.poll()) == [DIED]
    assert it.watch.lost == ["the microphone"]
    _restarts_after(it, fake_parecord, 2.0)

    # That it is recorded again is said once sound has come to the third one, and its time
    # is not before the recorder's own start, however much sound came at once.
    assert it.watch.lost == ["the microphone"]
    restarted = datetime.datetime.fromtimestamp(it.clock.now, datetime.UTC).astimezone()
    assert it.watch.poll() == [f"The microphone is being recorded again from {restarted:%H:%M:%S}."]
    assert it.watch.lost == []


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


@pytest.fixture
def deaf(fake_audio):
    """Recorders that get nothing but what a test gives them."""
    for device in ("fake.mic", "fake.monitor"):
        create_mono_wav_segments(fake_audio / f"{device}.wav", 48000, [(0, 0)])


@pytest.fixture
def deaf_mic(watched, deaf):
    return watched("")


def test_a_recorder_that_gets_no_sound_is_told_of_once_and_left_running(deaf_mic, fake_parecord):
    """Another one hears no more, and what the sound server still holds for the first is lost
    with it: 12 s of a call, when the server had hung for 15."""
    it = deaf_mic
    it.watch.poll()

    assert _polls_on(it, 9) == []
    assert it.watch.lost == []
    assert _polls_on(it, 1) == [LOST, HELPS]
    assert it.watch.lost == ["the microphone"]
    assert _polls_on(it, 60) == []
    assert [gone(call.pid) for call in fake_parecord()] == [False, False]

    assert _polls_on(it, 1, "mic") == [AGAIN]
    assert it.watch.lost == []
    # Sound that goes again gets the same wait, counted from its last byte.
    assert _polls_on(it, 9) == []
    assert _polls_on(it, 1, "mic") == []
    assert _polls_on(it, 9) == []
    assert _polls_on(it, 1) == [LOST, HELPS]


def test_both_sides_without_sound_are_told_of_together(deaf_mic):
    it = deaf_mic
    it.watch.poll()
    for _ in range(9):
        it.clock.now += 1.0
        assert it.watch.poll() == []

    it.clock.now += 1.0
    assert _masked(it.watch.poll()) == [LOST.replace("microphone", "system audio"), LOST, HELPS]
    assert it.watch.lost == ["the system audio", "the microphone"]


def test_when_sound_came_to_a_recorder_is_noted(deaf_mic):
    it = deaf_mic
    it.watch.poll()
    assert "heard" not in _takes(it, "mic")[-1]

    _polls_on(it, 2)
    it.clock.now += 1.0
    _hears(it, "mic", 0.25)  # a buffer may still be on its way
    it.watch.poll()
    assert _heard(it, "mic") == [[0.0, 2.75]]

    it.clock.now += 1.0
    _hears(it, "mic", 1.15)
    it.watch.poll()
    assert _heard(it, "mic") == [[0.0, 2.6]]


def test_sound_that_comes_while_the_watch_looks_is_not_heard_any_earlier(deaf_mic, monkeypatch):
    it, size = deaf_mic, _session.sound_bytes

    def comes_meanwhile(take):
        it.clock.now += 0.25
        _hears(it, "monitor", 0.25)
        _hears(it, "mic", 0.25)
        return size(take)

    monkeypatch.setattr(_session, "sound_bytes", comes_meanwhile)
    it.clock.now += 2.0
    assert [it.watch.poll() for _ in range(3)] == [[], [], []]

    assert _heard(it, "monitor") == _heard(it, "mic") == [[0.0, 2.0]]


def test_the_time_it_is_recorded_again_from_is_when_the_sound_came(deaf_mic):
    it = deaf_mic
    it.watch.poll()
    _polls_on(it, 5, "mic")
    _polls_on(it, 12)

    it.clock.now += 1.0
    _hears(it, "mic", 0.5)
    _hears(it, "monitor")
    came = datetime.datetime.fromtimestamp(it.clock.now - 0.5, datetime.UTC).astimezone()
    assert it.watch.poll() == [f"The microphone is being recorded again from {came:%H:%M:%S}."]


@pytest.mark.parametrize(
    ("info", "helps"),
    [
        ('{"server_name": "pulseaudio"}', "may help: systemctl --user restart pulseaudio"),
        (
            '{"server_name": "PulseAudio (on PipeWire 1.4.2)"}',
            "may help: systemctl --user restart pipewire pipewire-pulse wireplumber",
        ),
        ('{"server_name": null}', "may help"),
        ('["pulseaudio"]', "may help"),
    ],
)
def test_the_command_that_restarts_the_sound_server_is_the_one_for_the_server_here(
    watched, deaf, monkeypatch, info, helps
):
    """Asked where the recording starts: a server that hangs later does not say who it is."""
    monkeypatch.setenv("FAKE_PACTL_INFO", info)
    it = watched("")
    monkeypatch.delenv("FAKE_PACTL_INFO")
    it.watch.poll()

    assert _polls_on(it, 10) == [LOST, HELPS.replace("may help", helps)]


def test_both_channels_come_back_by_themselves_once_the_sound_server_is_restarted(
    deaf_mic, fake_parecord
):
    """What the terminal advises: the recorders end with the server, and the next ones hear."""
    it = deaf_mic
    it.watch.poll()
    assert _polls_on(it, 10) == [LOST, HELPS]

    recorders = [_takes(it, channel)[-1]["pid"] for channel in ("monitor", "mic")]
    for pid in recorders:
        os.kill(pid, signal.SIGKILL)
    assert wait_until(lambda: all(map(gone, recorders)))
    assert [line.split(" stopped at ")[0] for line in it.watch.poll()] == [
        "Warning: the system audio recorder",
        "Warning: the microphone recorder",
    ]
    it.clock.now += 1.0
    assert it.watch.poll() == []
    assert wait_until(lambda: len(fake_parecord()) == 4)

    assert _polls_on(it, 1, "mic") == [
        "The system audio is being recorded again from HH:MM:SS.",
        AGAIN,
    ]
    assert it.watch.lost == []


def test_a_machine_that_froze_does_not_make_a_recorder_without_sound(deaf_mic):
    """It gave the recorders no time either: a poll that came late counts for one. Nor do
    many polls in no time at all."""
    it = deaf_mic
    it.watch.poll()

    for _ in range(9):
        it.clock.now += 60.0
        _hears(it, "monitor")
        assert it.watch.poll() == []
    for _ in range(20):
        assert it.watch.poll() == []
    assert _polls_on(it, 1) == [LOST, HELPS]


@pytest.mark.parametrize("jump", [600.0, -3600.0], ids=["the machine slept", "set back an hour"])
def test_a_clock_that_jumps_is_no_break_in_the_sound(deaf_mic, jump):
    """Ten minutes of sleep stood in the middle of the call as ten minutes of silence."""
    it = deaf_mic
    ticks = SimpleNamespace(now=it.clock.now)
    it.recorder._ticks = lambda: ticks.now
    it.watch.poll()

    for second in range(20):
        ticks.now += 1.0
        it.clock.now += jump if second == 10 else 1.0
        for channel in ("monitor", "mic"):
            _hears(it, channel)
        assert it.watch.poll() == []

    assert _heard(it, "mic") == [[0.0, 0.0]]
    it.recorder.restart("mic")
    assert _takes(it, "mic")[-1]["start"] == 20.0


def test_a_full_disk_does_not_end_the_watch(deaf_mic, monkeypatch):
    """It ended `tapeback start` with a traceback, and the recorders went on without it."""
    it = deaf_mic
    it.watch.poll()
    with monkeypatch.context() as full:
        full.setattr(_session, "write_session", MagicMock(side_effect=OSError(28, "No space")))
        assert _polls_on(it, 3, "mic") == []
    assert "heard" not in _takes(it, "mic")[-1]

    _polls_on(it, 1, "mic")
    assert _heard(it, "mic") == [[0.0, 0.0]]


def test_a_stop_that_claims_the_session_first_finds_it_as_it_was(deaf_mic, monkeypatch):
    it = deaf_mic
    it.watch.poll()
    session = json.loads(it.recorder.session_file.read_text())

    def too_late(lock_file, takes_the_lock=_session.locked):
        it.recorder.session_file.write_text(json.dumps({**session, "stopping": os.getpid()}))
        return takes_the_lock(lock_file)

    monkeypatch.setattr(_session, "locked", too_late)

    assert _polls_on(it, 1, "mic") == []
    assert "heard" not in _takes(it, "mic")[-1]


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
    assert it.watch.lost == []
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
    assert it.watch.lost == []
    assert len(fake_parecord()) == 2


def test_a_restart_that_cannot_start_says_so_and_tries_again_later(
    watched, fake_parecord, monkeypatch, tmp_path
):
    it = watched("fake.mic.0")
    it.watch.poll()
    it.clock.now += 1.0

    with monkeypatch.context() as no_parecord:
        no_parecord.setenv("PATH", str(tmp_path))
        assert it.watch.poll() == [
            "Warning: the microphone recorder could not be restarted "
            "([Errno 2] No such file or directory: 'parecord'). Retrying."
        ]
    assert it.watch.lost == ["the microphone"]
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
    mics = [call.pid for call in fake_parecord() if call.device == "fake.mic"]
    assert [take["pid"] for take in _takes(it, "mic")] == mics


@requires_dbus_next
def test_the_tray_restarts_a_recorder_of_its_own_recording_and_its_tooltip_says_so(
    tray_app, watched, fake_parecord
):
    it = watched("fake.mic.0")
    tray_app._recorder = it.recorder
    tray_app._state = type(tray_app._state).RECORDING

    tray_app._poll_recorders()

    assert tray_app._tooltip_text() == "Recording (meeting) — the microphone is not being recorded"
    tray_app._sni.set_tooltip.assert_called_once_with("tapeback", tray_app._tooltip_text())
    it.clock.now += 1.0
    tray_app._poll_recorders()
    assert wait_until(lambda: len(fake_parecord()) == 3)
    tray_app._poll_recorders()
    assert tray_app._tooltip_text() == "Recording (meeting)"
    tray_app._sni.set_tooltip.assert_called_with("tapeback", "Recording (meeting)")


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
