"""Regression: two stops raced over one session (BACKLOG §10, ADR-022).

stop() read session.json, signalled the recorders and removed the file, with no lock: a
second stop, or a `tapeback start` that removed the session of dead recorders, got there
first, and the stop failed with FileNotFoundError and no note. A stop now claims the
session under a lock before it signals anything, and only a stop removes the file.

Real processes stand in for the recorders: a claim is judged by whether its owner runs.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback import _session
from tapeback._session import spawn_recorder
from tapeback.recorder import NoActiveRecording, Recorder
from tests.fake_parecord import process_state, wait_until
from tests.fixtures import create_session_file


def _recording(tmp_path: Path) -> tuple[Recorder, list[int]]:
    """A session whose two recorders run, each with its file on its command line."""
    directory = tmp_path / "sessions" / "daily"
    directory.mkdir(parents=True)
    wavs = [directory / "monitor.wav", directory / "mic.wav"]
    sleeper = [sys.executable, "-c", "import time; time.sleep(100)"]
    pids = [spawn_recorder([*sleeper, str(wav)], wav.with_suffix(".log")) for wav in wavs]
    recorder = Recorder(state_dir=tmp_path)
    create_session_file(recorder.session_file, pids=pids, wav_dir=directory)
    return recorder, pids


def _claim(recorder: Recorder, claimant: int) -> bytes:
    session = json.loads(recorder.session_file.read_text())
    recorder.session_file.write_text(json.dumps({**session, "stopping": claimant}))
    return recorder.session_file.read_bytes()


def _dead_pid() -> int:
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


def _kill(pids: list[int]) -> None:
    for pid in pids:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)


def test_a_second_stop_leaves_a_claimed_session_to_the_first(tmp_path):
    recorder, pids = _recording(tmp_path)
    claimed = _claim(recorder, os.getpid())
    try:
        wait_until(lambda: [process_state(pid) for pid in pids] == ["S", "S"])
        assert recorder.is_recording() is False
        with pytest.raises(NoActiveRecording, match=r"^The recording is already being stopped\.$"):
            recorder.stop()

        assert recorder.session_file.read_bytes() == claimed
        assert [process_state(pid) for pid in pids] == ["S", "S"]
    finally:
        _kill(pids)


def test_a_claim_left_by_a_dead_stop_is_taken_over(tmp_path):
    """A stop killed after its claim must not leave a session nobody can stop."""
    recorder, pids = _recording(tmp_path)
    _claim(recorder, _dead_pid())

    assert recorder.is_recording() is True
    stopped = recorder.stop()["takes"]
    assert [stopped[ch][0]["path"] for ch in ("monitor", "mic")] == [
        str(tmp_path / "sessions" / "daily" / "monitor.wav"),
        str(tmp_path / "sessions" / "daily" / "mic.wav"),
    ]
    assert [process_state(pid) for pid in pids] == [None, None]
    assert not recorder.session_file.exists()


def test_a_recording_started_after_the_claim_keeps_its_session(tmp_path):
    """A claimed session reads as over, so a new recording may start while the stop
    still waits for the old recorders. The stop's last step must not remove it."""
    recorder, pids = _recording(tmp_path)
    real_wait = _session.wait_and_kill

    def wait_while_a_new_recording_starts(stopping: list[int]) -> None:
        real_wait(stopping)
        begun = {"session_name": "next", "started_at": "2026-03-17T14:30:00.000001"}
        create_session_file(recorder.session_file, **begun)

    with patch.object(_session, "wait_and_kill", wait_while_a_new_recording_starts):
        recorder.stop()

    assert json.loads(recorder.session_file.read_text())["session_name"] == "next"
    assert [process_state(pid) for pid in pids] == [None, None]


def test_the_session_file_is_private_and_never_half_written(recording_started):
    recording_started("meeting")

    state_dir = Path(os.environ["XDG_STATE_HOME"]) / "tapeback"
    assert sorted(p.name for p in state_dir.iterdir()) == [
        "session.json",
        "session.lock",
        "sessions",
    ]
    assert (state_dir / "session.json").stat().st_mode & 0o777 == 0o600
