"""Regression: a recording stopped elsewhere reached into the next one (ADR-022).

`tapeback start` looks at its recording once a second. Stopped from another terminal, with the next
one begun before that look, it took the next one for its own. Its live transcript read the new
call, and uploaded it if set to; Ctrl+C in the old terminal ended the new call; and what the old
one had to note of its recorders, or a recorder it restarted, went into the new session.
"""

import errno
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from click.testing import Result

from tapeback import _session, pipeline
from tapeback import cli as cli_module
from tapeback import recorder as recorder_module
from tapeback._session import SessionData
from tapeback.cli import cli
from tapeback.live import LiveTranscriber
from tapeback.recorder import NoActiveRecording, Recorder
from tapeback.settings import Settings
from tests.fake_openai import reply, stt_endpoint
from tests.fake_parecord import Calls, gone, wait_until
from tests.fixtures import create_mono_wav_segments, requires_dbus_next

RATE = 48000
# In which a live transcript that reads once a second does so twice.
LIVE_SECONDS = 2.5


class _Recordings:
    """The first one, and the next, which another terminal begins once it has stopped the first
    and made its note."""

    def __init__(self, recorders: Calls, settings: Settings) -> None:
        self._recorders = recorders
        self._settings = settings
        self._next = b""

    def first_has_begun(self) -> None:
        assert wait_until(lambda: len(self._recorders()) == 2)

    def first_gets_sound(self) -> None:
        for (take,) in self._in_progress()["takes"].values():
            with Path(take["path"]).open("ab") as recording:
                recording.write(bytes(RATE * 2))

    def microphone_of_the_first_dies(self) -> None:
        (take,) = self._in_progress()["takes"]["mic"]
        os.kill(take["pid"], signal.SIGKILL)
        assert wait_until(lambda: gone(take["pid"]))

    def next_begins(self, name: str) -> None:
        shutil.rmtree(_session.directory(Recorder().stop()))
        with patch("os.getpid", return_value=os.getppid()):
            Recorder().start(self._settings, name)
        self._next_has(4)

    def microphone_of_the_next_is_restarted(self) -> None:
        Recorder().restart("mic")
        self._next_has(5)

    def next_goes_on(self) -> None:
        takes = self._in_progress()["takes"]
        assert Recorder().session_file.read_bytes() == self._next
        running = {call.pid for call in self._recorders() if not gone(call.pid)}
        assert running == {take["pid"] for row in takes.values() for take in row}

    def _next_has(self, recorders_in_all: int) -> None:
        assert wait_until(lambda: len(self._recorders()) == recorders_in_all)
        self._next = Recorder().session_file.read_bytes()

    def _in_progress(self) -> SessionData:
        session = Recorder().get_session_info()
        assert session is not None
        return session


@pytest.fixture
def recordings(vault_env, fake_parecord, fake_audio, monkeypatch):
    for device in ("fake.mic", "fake.monitor"):
        create_mono_wav_segments(fake_audio / f"{device}.wav", RATE, [(0, 0)])
    # A recording that should not have been stopped would load a real model.
    no_model = MagicMock(side_effect=RuntimeError("nothing is transcribed here"))
    monkeypatch.setattr(pipeline, "load_transcriber", no_model)
    return _Recordings(fake_parecord, Settings(vault_path=vault_env, stt_backend="local"))


@pytest.fixture
def overtaken(recordings, monkeypatch):
    """`overtaken()`: as this process is about to change the session once more, the other terminal
    gets there first. The next recording has the name of the first, and so its directory: neither
    tells them apart."""
    takes_the_lock = _session.locked

    def arm() -> None:
        def too_late(lock_file):
            monkeypatch.setattr(_session, "locked", takes_the_lock)
            recordings.next_begins("daily")
            return takes_the_lock(lock_file)

        monkeypatch.setattr(_session, "locked", too_late)

    return arm


@pytest.fixture
def first_terminal(runner, monkeypatch):
    """`first_terminal([...], [...])`: `tapeback start`, and what happens in each of its waits for
    the next look. A wait is a second by the recorder's clock."""
    clock = SimpleNamespace(ticks=1000.0)
    monkeypatch.setattr(recorder_module, "_ticks", lambda: clock.ticks)

    def start(*waits: list[Callable[[], object]]) -> Result:
        each = iter(waits)

        def wait(_seconds: float) -> None:
            clock.ticks += 1.0
            for happens in next(each):
                happens()

        monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=wait))
        result = runner.invoke(cli, ["start", "daily", "--no-diarize", "--no-summarize"])
        assert result.exit_code == 0, result.output + repr(result.exception)
        return result

    return start


def _ctrl_c() -> None:
    raise KeyboardInterrupt


def _rewritten_as_before_takes(session_file: Path) -> None:
    session = json.loads(session_file.read_text())
    before = {name: session[name] for name in ("session_name", "started_at")}
    for channel, (take,) in session["takes"].items():
        before |= {f"pid_{channel}": take["pid"], f"{channel}_path": take["path"]}
    session_file.write_text(json.dumps(before))


def test_a_recording_stopped_elsewhere_neither_hears_the_next_one_nor_ends_it(
    first_terminal, recordings, fake_audio, vault_env, monkeypatch
):
    """The first call was to be uploaded as it went, and the next one was not."""
    create_mono_wav_segments(fake_audio / "fake.mic.2.wav", RATE, [(6.0, 0.8)])
    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    monkeypatch.setenv("TAPEBACK_LIVE_INTERVAL", "1")
    monkeypatch.setenv("TAPEBACK_LIVE_MIN_CHUNK", "1")

    with stt_endpoint(monkeypatch, [reply("The offer.")] * 9) as uploads:
        first_terminal(
            [recordings.first_has_begun],
            [
                partial(recordings.next_begins, "standup"),
                recordings.microphone_of_the_next_is_restarted,
            ],
            [partial(time.sleep, LIVE_SECONDS)],
            [_ctrl_c],
        )
        assert wait_until(lambda: "live-transcriber" not in {t.name for t in threading.enumerate()})

    assert uploads == []
    recordings.next_goes_on()
    assert not (vault_env / "meetings" / "standup.md").exists()


@pytest.fixture
def waiting_for_the_live_transcript(recordings, fake_audio, monkeypatch):
    """`waiting_for_the_live_transcript(then)`: Ctrl+C waits for its last piece, for a minute and
    more. Meanwhile the recording is stopped elsewhere, and the next one begins in its directory."""
    create_mono_wav_segments(fake_audio / "fake.mic.1.wav", RATE, [(6.0, 0.8)])
    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    stop = LiveTranscriber.stop

    def arm(then: Callable[[], object]) -> None:
        def waits(live: LiveTranscriber) -> None:
            recordings.next_begins("daily")
            try:
                then()
            finally:
                stop(live)

        monkeypatch.setattr(LiveTranscriber, "stop", waits)

    return arm


def test_the_last_piece_of_the_first_recording_is_not_read_off_the_next(
    first_terminal, recordings, waiting_for_the_live_transcript, monkeypatch
):
    waiting_for_the_live_transcript(then=lambda: None)

    with stt_endpoint(monkeypatch, [reply("The offer.")] * 9) as uploads:
        first_terminal([recordings.first_has_begun], [_ctrl_c])

    assert uploads == []
    recordings.next_goes_on()


def test_a_second_ctrl_c_does_not_tell_to_stop_the_next_recording(
    first_terminal, recordings, waiting_for_the_live_transcript
):
    waiting_for_the_live_transcript(then=_ctrl_c)

    result = first_terminal([recordings.first_has_begun], [_ctrl_c])

    assert "Aborted" in result.output
    assert "run 'tapeback stop'" not in result.output
    recordings.next_goes_on()


@pytest.mark.parametrize("about_to", ["note its sound", "note a death", "restart one", "stop"])
def test_what_was_meant_for_the_first_recording_does_not_reach_the_next(
    first_terminal, recordings, overtaken, vault_env, about_to
):
    waits = {
        "note its sound": [[recordings.first_gets_sound, overtaken]],
        "note a death": [[recordings.microphone_of_the_first_dies, overtaken]],
        "restart one": [[recordings.microphone_of_the_first_dies], [overtaken]],
        "stop": [[overtaken, _ctrl_c]],
    }

    first_terminal([recordings.first_has_begun], *waits[about_to], [_ctrl_c])

    recordings.next_goes_on()
    assert not (vault_env / "meetings").exists()


def test_a_second_stop_of_the_first_recording_does_not_end_the_next(
    runner, recording_started, recordings, overtaken
):
    """A hotkey pressed twice: it is still loading when the first stop is done."""
    recording_started("daily")
    overtaken()

    result = runner.invoke(cli, ["stop"])

    assert isinstance(result.exception, NoActiveRecording)
    recordings.next_goes_on()


@pytest.mark.parametrize(
    ("claimed", "said"),
    [
        (False, "No recording in progress."),
        (True, "The recording is already being stopped."),
    ],
)
def test_a_stop_with_nothing_to_stop_does_not_look_again(runner, recording_started, claimed, said):
    """The next recording may have begun by the time the pipeline is loaded."""
    if claimed:
        recording_started("daily")
        session = json.loads(Recorder().session_file.read_text())
        Recorder().session_file.write_text(json.dumps({**session, "stopping": os.getpid()}))

    with patch("tapeback.pipeline.stop_and_process") as stops:
        result = runner.invoke(cli, ["stop"])

    stops.assert_not_called()
    assert isinstance(result.exception, NoActiveRecording)
    assert str(result.exception) == said


@pytest.fixture
def tray(recordings, tray_app):
    """A tray that has begun the first recording."""
    tray_app._recorder = Recorder()
    tray_app._state = type(tray_app._state).RECORDING
    tray_app._do_start()
    recordings.first_has_begun()
    return tray_app


@requires_dbus_next
def test_a_tray_whose_recording_was_stopped_elsewhere_leaves_the_next_one_alone(
    recordings, overtaken, tray
):
    recordings.first_gets_sound()
    overtaken()

    tray._poll_recorders()
    tray._poll_recorders()
    tray._on_quit()

    recordings.next_goes_on()


@requires_dbus_next
@pytest.mark.parametrize("menu", ["_do_stop_and_process", "_on_quit"])
def test_a_tray_too_late_to_end_its_recording_does_not_end_the_next(
    recordings, overtaken, tray, menu
):
    overtaken()

    getattr(tray, menu)()

    recordings.next_goes_on()


@pytest.fixture
def quit_a_tray_that_found_it(tray_app):
    def quit_it() -> None:
        tray_app._recorder = Recorder()
        tray_app._state = type(tray_app._state).RECORDING
        tray_app._poll_recorders()
        tray_app._on_quit()

    return quit_it


@requires_dbus_next
def test_quitting_a_tray_leaves_a_recording_that_runs_in_a_terminal(
    recordings, recording_started, quit_a_tray_that_found_it
):
    recording_started("first")
    recordings.next_begins("daily")

    quit_a_tray_that_found_it()

    recordings.next_goes_on()


@requires_dbus_next
@pytest.mark.parametrize("its_pid", ["nobody's", "another user's", "not told"])
def test_quitting_a_tray_ends_a_recording_nobody_watches(
    fake_parecord, recording_started, quit_a_tray_that_found_it, monkeypatch, its_pid
):
    """Its terminal was closed: left alone, the microphone would be recorded with nothing to show
    for it. After a restart of the machine the pid may be anybody's, and a tapeback older than
    ADR-022 did not tell it."""
    closed = subprocess.Popen(["true"])
    closed.wait()
    with patch("os.getpid", return_value=closed.pid):
        recording_started("daily")
    if its_pid == "not told":
        _rewritten_as_before_takes(Recorder().session_file)
    signals = os.kill

    def kill(pid: int, signum: int) -> None:
        if pid == closed.pid and its_pid == "another user's":
            raise PermissionError(errno.EPERM, "Operation not permitted")
        signals(pid, signum)

    monkeypatch.setattr(os, "kill", kill)

    quit_a_tray_that_found_it()

    assert Recorder().get_session_info() is None
    assert [gone(call.pid) for call in fake_parecord()] == [True, True]
