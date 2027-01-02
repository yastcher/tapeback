"""Regression: `tapeback start daily` recorded over the audio an earlier `daily` had left.

A call whose processing failed leaves its audio in a directory named after it, and says so. The
next recording of that name took the same directory, and removed it once its own note was made.
"""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import click
import pytest

from tapeback import _session
from tapeback import cli as cli_module
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests.fixtures import mock_whisper_by_channel


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.usefixtures("cpu_only")
def test_the_next_call_records_beside_it(runner, vault_env, recording_started, ctrl_c, monkeypatch):
    """Its live draft stays too, and the new note still goes by the name it was given."""
    recording_started("daily")
    with patch("tapeback._stopped.merge_takes", side_effect=OSError("disk full")):
        failed = runner.invoke(cli, ["stop"])
    left = Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions" / "daily"
    assert f"run `tapeback process {left}`" in failed.stderr
    audio = {path.name: path.read_bytes() for path in left.iterdir()}
    assert {"mic.wav", "monitor.wav"} <= audio.keys()
    meetings = vault_env / "meetings"
    assert list(meetings.iterdir()) == []
    (meetings / "daily_live.md").write_text("The draft of the call that failed.")

    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    ctrl_c(after_recorders=4)
    today = mock_whisper_by_channel([(0.0, 2.0, "Good morning.")], [(2.0, 4.0, "Morning.")])
    with patch("tapeback._whisper.WhisperModel", return_value=today):
        result = runner.invoke(cli, ["start", "daily", "--no-diarize", "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Recording started: daily" in result.stderr.splitlines()
    assert {path.name: path.read_bytes() for path in left.iterdir()} == audio
    assert [path.name for path in left.parent.iterdir()] == ["daily"]
    notes = {path.name: path.read_text() for path in meetings.iterdir()}
    assert notes.keys() == {"daily.md", "daily_live.md"}
    assert "**You:** Good morning." in notes["daily.md"]
    assert notes["daily_live.md"] == "The draft of the call that failed."


@pytest.mark.parametrize("command", ["stop", "start"])
@pytest.mark.parametrize(
    ("trouble", "said"),
    [
        (OSError("disk full"), "Error: Processing failed: disk full."),
        (KeyboardInterrupt, "Stopped."),
    ],
    ids=["fails", "is interrupted"],
)
def test_a_call_left_without_a_note_names_the_directory_it_is_in(
    runner, recording_started, ctrl_c, command, trouble, said
):
    """The recording goes by `daily`, and its audio is beside the first one's."""
    sessions = Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions"
    recording_started("daily")
    Recorder().stop()
    if command == "stop":
        recording_started("daily")
    ctrl_c(after_recorders=4)

    with patch("tapeback._stopped.merge_takes", side_effect=trouble):
        args = ["daily", "--no-live"] if command == "start" else []
        result = runner.invoke(cli, [command, *args])

    assert result.exit_code == 1
    assert result.stderr.splitlines()[-1] == (
        f"{said} The recording is kept. To make its note, run "
        f"`tapeback process {sessions / 'daily_1'}`."
    )
    assert sorted(path.name for path in sessions.iterdir()) == ["daily", "daily_1"]


@pytest.mark.parametrize(
    "interrupted_in",
    ["tapeback.cli._echo_remote_stt_notice", "tapeback._session.wait_and_kill"],
    ids=["before it began", "before the recorders had ended"],
)
def test_an_interrupted_stop_says_how_to_finish(runner, recording_started, interrupted_in):
    recording_started("daily")

    with patch(interrupted_in, side_effect=KeyboardInterrupt):
        result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 1
    assert result.stderr.splitlines()[-1] == (
        "Stopped. The recording is not finished: run `tapeback stop` to make its note."
    )


@pytest.mark.usefixtures("vault_env", "ctrl_c_while_recording")
def test_a_second_ctrl_c_right_after_the_first_says_how_to_finish(runner, monkeypatch):
    """Held down, the keys send one after another. It was "Aborted!" and no more."""
    says = click.echo

    def echo(line: str, **options) -> None:
        if line == "\nStopping...":
            raise KeyboardInterrupt
        says(line, **options)

    monkeypatch.setattr(click, "echo", echo)

    result = runner.invoke(cli, ["start", "daily", "--no-live"])

    assert result.stderr.splitlines()[-1] == (
        "Stopped. The recording is not finished: run `tapeback stop` to make its note."
    )


@pytest.mark.usefixtures("vault_env", "fake_parecord")
def test_a_second_ctrl_c_before_it_says_so_tells_how_to_finish_too(runner, monkeypatch):
    sleep = MagicMock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=sleep))
    # Two looks of the start, one of the loop, and the one after the first Ctrl+C.
    looks = MagicMock(side_effect=[False, False, True, KeyboardInterrupt])
    monkeypatch.setattr(Recorder, "is_recording", looks)

    result = runner.invoke(cli, ["start", "daily", "--no-live"])

    assert result.stderr.splitlines()[-1] == (
        "Stopped. The recording is not finished: run `tapeback stop` to make its note."
    )


def test_an_interrupted_stop_does_not_take_the_next_recording_for_its_own(
    runner, recording_started
):
    recording_started("daily")

    def the_next_one_begins(*_args):
        recording_started("review")
        raise KeyboardInterrupt

    with patch("tapeback._stopped.merge_takes", side_effect=the_next_one_begins):
        result = runner.invoke(cli, ["stop"])

    daily = Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions" / "daily"
    assert result.stderr.splitlines()[-1] == (
        f"Stopped. The recording is kept. To make its note, run `tapeback process {daily}`."
    )


def test_every_recording_left_without_a_note_keeps_a_directory_of_its_own(tmp_path, fake_parecord):
    """Whatever else stands in its place."""
    recorder = Recorder(state_dir=tmp_path / "state")
    settings = Settings(vault_path=tmp_path / "vault", sessions_dir=tmp_path / "sessions")

    directories = []
    for _ in range(3):
        recorder.start(settings, session_name="daily")
        directories.append(_session.directory(recorder.stop()).name)
        (tmp_path / "sessions" / "daily_1").touch()

    assert directories == ["daily", "daily_2", "daily_3"]
