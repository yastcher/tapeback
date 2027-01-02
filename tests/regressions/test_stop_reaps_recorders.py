"""Regression: stopping a recording waited out the whole kill timeout, every time.

Bug: Recorder.stop() sent SIGTERM to the two parecord processes and then polled
os.kill(pid, 0) until they were gone. A process that has exited stays a zombie until
its parent reaps it, and kill(pid, 0) still succeeds on a zombie. `tapeback start`
(Ctrl+C) and the tray stop processes they spawned themselves and never reap, and
`tapeback stop` from another terminal looks at the zombies of the `start` process —
so every stop waited the full 5 s, then sent SIGKILL to processes already dead. The
same check would hide a parecord that died mid-meeting from the recorder watch.

Real processes, not mocks: the bug lives in how the kernel reports them.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tapeback._session import (
    Take,
    born,
    process_running,
    recorder_runs,
    spawn_recorder,
    terminate_process,
    wait_and_kill,
)
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests.fake_parecord import wait_until
from tests.fixtures import create_session_file, process_state

# Bounds a wait for a state the kernel reaches within milliseconds, on a busy machine within
# seconds; never asserted on.
_STATE_WAIT_SECONDS = 30.0


def _start_like_recorder(log: Path) -> int:
    """A child started the way Recorder.start() starts parecord: a bare pid."""
    return spawn_recorder(["sleep", "100"], log)


def _start_recording_into(wav: Path) -> int:
    """A recorder of `wav` as stop() recognises one: the file is on its command line."""
    sleeper = [sys.executable, "-c", "import time; time.sleep(100)", str(wav)]
    return spawn_recorder(sleeper, wav.with_suffix(".log"))


def _wait_for_state(pid: int, state: str) -> None:
    deadline = time.monotonic() + _STATE_WAIT_SECONDS
    while process_state(pid) != state and time.monotonic() < deadline:
        time.sleep(0.01)
    assert process_state(pid) == state


def _wait_for_command(pid: int, command: str) -> None:
    comm = Path(f"/proc/{pid}/comm")
    deadline = time.monotonic() + _STATE_WAIT_SECONDS
    while comm.read_text().strip() != command and time.monotonic() < deadline:
        time.sleep(0.01)
    assert comm.read_text().strip() == command


def _session(recorder: Recorder, tmp_path: Path, monitor_pid: int, mic_pid: int) -> None:
    create_session_file(recorder.session_file, pids=(monitor_pid, mic_pid), wav_dir=tmp_path)


def test_stop_reaps_the_recorders_it_started(tmp_path):
    """The Ctrl+C and tray path: the stopping process is the parent."""
    pids = [
        _start_recording_into(tmp_path / "monitor.wav"),
        _start_recording_into(tmp_path / "mic.wav"),
    ]
    recorder = Recorder(state_dir=tmp_path)
    _session(recorder, tmp_path, *pids)

    recorder.stop()

    # Reaped, not left behind as zombies: their /proc entries are gone.
    assert [process_state(pid) for pid in pids] == [None, None]


@pytest.mark.parametrize("it_has", ["that of its parent", "none"])
def test_a_recorder_whose_program_is_still_loading_is_stopped(fake_parecord, monkeypatch, it_has):
    """The command line of a new process is its parent's for a moment, and then none until its
    program is loaded, which takes a busy disk a while. The recorder read as a stranger, and went on
    recording when the meeting was over."""
    Recorder().start(Settings())
    Recorder().restart("mic")
    assert wait_until(lambda: len(fake_parecord()) == 3)
    command = Path("/proc/self/cmdline").read_bytes() if it_has == "that of its parent" else b""
    read = Path.read_bytes

    # No longer than the stop: what this test leaves recording is told by its command line too.
    with monkeypatch.context() as loading:
        loading.setattr(Path, "read_bytes", lambda p: command if p.name == "cmdline" else read(p))
        Recorder().stop()

    assert [process_state(call.pid) for call in fake_parecord()] == [None, None, None]


def test_a_recorder_that_died_before_it_was_noted_does_not_run(tmp_path):
    dead = _start_like_recorder(tmp_path / "dead.log")
    os.kill(dead, signal.SIGKILL)
    _wait_for_state(dead, "Z")
    noted: Take = {"path": "", "pid": dead, "born": born(dead), "start": 0.0}

    assert recorder_runs(noted) is False
    os.waitpid(dead, 0)


@pytest.mark.parametrize(
    "noted_by",
    ["this tapeback", "it before a reboot", "an older one", "one without the boot, before it"],
)
def test_stop_leaves_alone_a_process_that_took_a_dead_recorders_pid(
    tmp_path, monkeypatch, noted_by
):
    """A session outlives its recorders, a reboot included (ADR-022): by the time it is
    stopped, the pid in session.json may be another program's. Only the process the session
    was recorded with is signalled."""
    recorder_pid = _start_recording_into(tmp_path / "monitor.wav")
    stranger = _start_like_recorder(tmp_path / "stranger.log")
    _wait_for_state(stranger, "S")
    recorder = Recorder(state_dir=tmp_path)
    _session(recorder, tmp_path, recorder_pid, stranger)
    if noted_by != "an older one":
        session = json.loads(recorder.session_file.read_text())
        session["takes"]["monitor"][0]["born"] = born(recorder_pid)
        session["takes"]["mic"][0]["born"] = born(os.getpid())  # of a process that is not it
        if noted_by == "it before a reboot":
            # The kernel counts from the boot: the stranger was started as long after this one.
            read = Path.read_text
            with monkeypatch.context() as before:
                before.setattr(
                    Path, "read_text", lambda p: "before" if p.name == "boot_id" else read(p)
                )
                session["takes"]["mic"][0]["born"] = born(stranger)
        if noted_by == "one without the boot, before it":
            session["takes"]["mic"][0]["born"] = (born(stranger) or "").rpartition(":")[2]
        recorder.session_file.write_text(json.dumps(session))
    try:
        recorder.stop()

        assert [process_state(recorder_pid), process_state(stranger)] == [None, "S"]
    finally:
        os.kill(stranger, signal.SIGKILL)
        os.waitpid(stranger, 0)


def test_a_recorder_noted_by_an_earlier_version_is_ended(tmp_path):
    """It noted when a recorder was started and not on which boot. After an upgrade the stop said
    that the recording was over, and the microphone was recorded on."""
    pids = [_start_recording_into(tmp_path / f"{side}.wav") for side in ("monitor", "mic")]
    recorder = Recorder(state_dir=tmp_path)
    _session(recorder, tmp_path, *pids)
    session = json.loads(recorder.session_file.read_text())
    for side, pid in zip(("monitor", "mic"), pids, strict=True):
        session["takes"][side][0]["born"] = (born(pid) or "").rpartition(":")[2]
    recorder.session_file.write_text(json.dumps(session))

    recorder.stop()

    assert [process_state(pid) for pid in pids] == [None, None]


def test_a_process_whose_name_is_cut_short_in_a_letter_is_one_like_any_other(tmp_path):
    """The kernel keeps 15 bytes of a name, and any program may have a dead recorder's pid: the
    stop failed on it, and there was no note for as long as that program ran."""
    named = "import time; open('/proc/self/comm', 'wb').write('телеграм'.encode()); time.sleep(100)"
    pid = spawn_recorder([sys.executable, "-c", named], tmp_path / "log")
    comm = Path(f"/proc/{pid}/comm")
    try:
        assert wait_until(lambda: comm.read_bytes() == "телеграм".encode()[:15] + b"\n")

        assert process_running(pid) is True
        assert (born(pid) or "").rpartition(":")[2].isdecimal()
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)


def test_a_zombie_left_for_another_process_reads_as_stopped(tmp_path):
    """The `tapeback stop` path: the recorders belong to the `start` process, so this
    one cannot reap them — an exited one must still read as stopped."""
    parent = subprocess.Popen(
        ["bash", "-c", "sleep 100 & echo $!; exec sleep 100"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert parent.stdout is not None
        orphan = int(parent.stdout.readline())
        # Until bash has exec'd into `sleep` it reaps its own children, and the orphan
        # would vanish instead of becoming a zombie.
        _wait_for_command(parent.pid, "sleep")
        os.kill(orphan, signal.SIGTERM)
        # Its parent is now a plain `sleep`, which never reaps it.
        _wait_for_state(orphan, "Z")

        assert process_running(orphan) is False
    finally:
        parent.kill()
        parent.wait()
        assert parent.stdout is not None
        parent.stdout.close()


def test_a_recorder_that_died_reads_as_stopped(tmp_path):
    """A parecord that exits mid-meeting is a zombie of the `start` process, and must
    not read as recording."""
    alive = _start_like_recorder(tmp_path / "alive.log")
    dead = _start_like_recorder(tmp_path / "dead.log")
    os.kill(dead, signal.SIGTERM)
    _wait_for_state(dead, "Z")
    try:
        assert [process_running(alive), process_running(dead)] == [True, False]
    finally:
        os.kill(alive, signal.SIGKILL)
        os.waitpid(alive, 0)


def test_a_recorder_that_ignores_sigterm_is_killed_and_reaped(tmp_path):
    """The last resort must not leave a zombie behind either. `exec` keeps the ignored
    SIGTERM, so the recorder outlives the polite stop and needs SIGKILL."""
    pid = spawn_recorder(["bash", "-c", "trap '' TERM; exec sleep 100"], tmp_path / "log")
    _wait_for_state(pid, "S")
    terminate_process(pid)

    wait_and_kill([pid], timeout=0.2)

    assert process_state(pid) is None
