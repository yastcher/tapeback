"""Regression: a disk too full for session.json left the recorders running, the microphone's too.

A stop failed at its claim before it ended them; a start, and a recorder restarted, had no session
to be found by, so nothing but a kill by hand ended theirs (ADR-022).
"""

import errno
import os
import shutil
from pathlib import Path

import pytest

from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.calls import LOUD, SESSION, lines
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_parecord import process_state, wait_until
from tests.simulated_call import session_file

pytestmark = pytest.mark.usefixtures("cpu_only", "nemotron")


def _full(file: Path) -> Path:
    """The disk is full for this session.json: /dev/full takes what is written for it."""
    written = file.with_name(f".{file.name}.partial")
    written.parent.mkdir(parents=True, exist_ok=True)
    written.symlink_to("/dev/full")
    return written


@pytest.fixture
def recorders(fake_parecord):
    """The devices recorded at this moment, by the processes of the machine: one that has just
    been started is in no log yet."""

    def running() -> list[str]:
        devices = []
        for process in Path("/proc").glob("[0-9]*"):
            try:
                command = (process / "cmdline").read_bytes().decode().split("\0")
            except (FileNotFoundError, ProcessLookupError):
                continue
            ours = any(arg.startswith(os.environ["XDG_STATE_HOME"]) for arg in command)
            if ours and process_state(int(process.name)) not in (None, "Z"):
                devices += [arg for arg in command if arg.startswith("--device=")]
        return sorted(devices)

    return running


@pytest.fixture
def call(fake_audio, monkeypatch):
    record(fake_audio / "fake.mic.wav", 5.5, [(0.0, 2.0, "Me", LOUD)])
    record(fake_audio / "fake.monitor.wav", 5.5, [(2.0, 5.0, "Ann", LOUD)])
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")


SAID = ["[00:00:00] **You:** Shall we start?", "[00:00:02] **Speaker 1:** The report is ready."]


def test_a_start_that_cannot_note_its_recorders_ends_them(runner, vault_env, recorders):
    _full(session_file())

    started = runner.invoke(cli, ["start"])

    assert recorders() == []
    assert started.exit_code == 1
    assert started.output == f"Error: No space left on device: {session_file()}\n"


def test_a_start_whose_second_recorder_does_not_begin_ends_the_first(
    runner, vault_env, recorders, monkeypatch
):
    spawn = os.posix_spawnp

    def no_process_for_the_microphone(program, arguments, *rest, **options):
        if "--device=fake.mic" in arguments:
            raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN), program)
        return spawn(program, arguments, *rest, **options)

    monkeypatch.setattr(os, "posix_spawnp", no_process_for_the_microphone)

    started = runner.invoke(cli, ["start"])

    assert recorders() == []
    assert started.output == "Error: Resource temporarily unavailable: parecord\n"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_a_stop_that_cannot_claim_the_recording_makes_its_note(
    runner, vault_env, recording_started, recorders, call
):
    """Its sound lies on another disk, `TAPEBACK_SESSIONS_DIR`."""
    recording_started(SESSION)
    _full(session_file())

    stopped = runner.invoke(cli, ["stop"])

    assert recorders() == []
    assert stopped.exit_code == 0, stopped.output
    assert lines(vault_env) == SAID
    assert not session_file().exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_a_stop_with_no_space_at_all_ends_the_recording_and_is_repeated(
    runner, vault_env, recording_started, recorders, call
):
    recording_started(SESSION)
    kept = session_file().parent / "sessions" / SESSION / "session.json"
    full = [_full(session_file()), _full(kept)]

    stopped = runner.invoke(cli, ["stop"])

    assert recorders() == []
    assert stopped.exit_code == 1
    assert stopped.output.splitlines()[-1] == (
        f"Error: The recording has ended, but there is no note: No space left on device: {kept}. "
        "Once that is mended, `tapeback stop` makes it."
    )
    for written in full:
        written.unlink()
    assert runner.invoke(cli, ["stop"]).exit_code == 0
    assert lines(vault_env) == SAID


def test_a_recorder_restarted_outside_the_session_is_ended(
    recording_started, recorders, monkeypatch, fake_parecord
):
    """The watch asks again every half a minute, and each time left one more."""
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    recording_started(SESSION)
    full = _full(session_file())
    for _ in range(2):
        with pytest.raises(OSError, match="No space left on device"):
            Recorder().restart("mic")
    assert recorders() == ["--device=fake.monitor"]

    full.unlink()
    Recorder().restart("mic")

    assert wait_until(lambda: recorders() == ["--device=fake.mic", "--device=fake.monitor"])
    Recorder().stop()
    assert recorders() == []
