"""Regression: one dead recorder ended a recording silently (ADR-022).

A recorder that died mid-meeting made `is_recording()` remove session.json: `tapeback
start` returned with no note and no message, the other `parecord` kept recording, and
a later `tapeback stop` found no session. A real Ctrl+C reaches the recorders as well
and ends them first, so the same silent exit followed a plain Ctrl+C. Spec:
docs/spec/2026-12-09-recording-survives-a-dead-recorder.md.

Faked, as in tests/test_recording_flow.py: `parecord` (a script on PATH), the Whisper
model and the user's Ctrl+C. Everything inside tapeback is real.
"""

import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tapeback import cli as cli_module
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.fake_parecord import WAIT_SECONDS, gone, process_state, wait_until
from tests.fixtures import (
    mock_whisper_by_channel,
    requires_dbus_next,
)

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-12-14_15-16-23"
START = ["start", SESSION, "--no-diarize", "--no-summarize", "--no-live"]
# Bounds the peer stop's processing, done in seconds with the fake model; never asserted on.
PEER_STOP_SECONDS = 60.0


def _session_file() -> Path:
    return Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "session.json"


def test_a_ctrl_c_that_ends_the_recorders_first_still_gives_the_note(
    runner, vault_env, fake_parecord, ctrl_c
):
    """The terminal's SIGINT reaches parecord too, and it exits within milliseconds:
    before `tapeback start` looks at it. Recorders found dead at a stop are not a gap."""
    ctrl_c(ends_recorders=True)
    model = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert "[!warning]" not in note
    assert note.endswith(
        "[00:00:00] **You:** I will send the report.\n\n"
        "[00:00:02] **Other:** Thanks, see you Friday.\n"
    )
    assert len(fake_parecord()) == 2
    assert not _session_file().exists()


def test_status_leaves_a_recording_with_a_dead_recorder_alone(
    runner, recording_started, monkeypatch
):
    """`tapeback status` only asks, yet it removed the session it was asked about."""
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    recording_started(SESSION)
    session = _session_file().read_bytes()

    result = runner.invoke(cli, ["status"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert result.output.startswith(f"Recording in progress: {SESSION}\n")
    assert _session_file().read_bytes() == session


@requires_dbus_next
def test_the_tray_status_leaves_a_recording_with_a_dead_recorder_alone(
    tray_app, recording_started, monkeypatch
):
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    recording_started(SESSION)
    session = _session_file().read_bytes()
    tray_app._recorder = Recorder()

    tray_app._on_status()

    assert _session_file().read_bytes() == session


def test_a_stop_from_another_terminal_while_a_recorder_is_down_gives_one_note(
    runner, vault_env, fake_parecord, monkeypatch
):
    """The mic dies, and `tapeback stop` claims the session before `tapeback start` looks
    again: start must neither restart the mic under the stop nor take the session from
    it. Before ADR-022 start removed session.json under the stop, which then failed with
    FileNotFoundError and wrote no note."""
    real_sleep = time.sleep
    peer: dict = {}

    def _peer_stop() -> None:
        try:
            cli.main(["stop"], standalone_mode=False)
        except Exception as error:  # the assertion below names it
            peer["error"] = error

    def _sleep(_seconds: float) -> None:
        if "thread" in peer:
            if time.monotonic() > peer["deadline"]:
                raise KeyboardInterrupt
            real_sleep(0.01)
            return
        wait_until(lambda: len(fake_parecord()) == 2)
        mic, monitor = sorted(fake_parecord(), key=lambda call: call.device)
        os.kill(mic.pid, signal.SIGKILL)
        wait_until(lambda: gone(mic.pid))
        peer["thread"] = threading.Thread(target=_peer_stop)
        peer["thread"].start()
        # The stop has claimed the session and signalled the recorders.
        wait_until(lambda: gone(monitor.pid))
        peer["deadline"] = time.monotonic() + WAIT_SECONDS

    monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=_sleep))
    model = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, START)
        # Inside the patch: start returns once the stop has claimed the session, while
        # the stop is still processing with the fake model.
        thread = peer.get("thread")
        if thread is not None:
            thread.join(PEER_STOP_SECONDS)
            assert not thread.is_alive()

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert thread is not None
    assert peer.get("error") is None
    assert [p.name for p in (vault_env / "meetings").iterdir()] == [f"{SESSION}.md"]
    recorders = fake_parecord()
    assert sorted(call.device for call in recorders) == ["fake.mic", "fake.monitor"]
    assert [process_state(call.pid) for call in recorders] == [None, None]
    assert not _session_file().exists()
