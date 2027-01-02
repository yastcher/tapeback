"""Regression: a Ctrl+C right after the start ended tapeback, and not the recording.

Before its first look at the recorders `tapeback start` says what it records, loads the live
transcript if there is to be one, and asks the sound server for its name, for up to two seconds when
that hangs. "Aborted!" was all a Ctrl+C got by then: the recording stayed in progress, and the next
start was refused.
"""

import importlib.abc
import os
import signal
import sys
from unittest.mock import MagicMock, patch

import click
import pytest

import tapeback
from tapeback import _monitor_watch, _session, recorder
from tapeback import live as live_module
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.fake_parecord import WAIT_SECONDS, gone, wait_until
from tests.fixtures import mock_whisper_by_channel

# Once both recorders have sound. The terminal's Ctrl+C ends this one too.
_CTRL_C_WHILE_IT_HANGS = """#!/usr/bin/env bash
until [ "$(wc -l < "$FAKE_PARECORD_LOG")" = 2 ]; do sleep 0.01; done
kill -INT "$PPID"
exit 130
"""


@pytest.fixture(autouse=True)
def ctrl_c_counts():
    """A shell starts what runs in its background with Ctrl+C ignored, pytest included."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.fixture
def press_ctrl_c(fake_parecord):
    """Once both recorders have sound."""

    def press() -> None:
        assert wait_until(lambda: len(fake_parecord()) == 2)
        os.kill(os.getpid(), signal.SIGINT)

    return press


@pytest.fixture
def while_it_says_what_it_records(press_ctrl_c, monkeypatch):
    says = click.echo

    def echo(line: str, **options) -> None:
        says(line, **options)
        if line.startswith("Recording started"):
            press_ctrl_c()

    monkeypatch.setattr(click, "echo", echo)


@pytest.fixture
def while_the_live_transcript_is_loaded(press_ctrl_c, monkeypatch):
    class Loading(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "tapeback.live":
                press_ctrl_c()

    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    monkeypatch.setattr(tapeback, "live", live_module)  # for the one below to be put back whole
    monkeypatch.delitem(sys.modules, "tapeback.live")
    monkeypatch.setattr(sys, "meta_path", [Loading(), *sys.meta_path])
    yield
    # What is cut short on its way in may not come in again: numpy does not.
    assert "tapeback.live" in sys.modules


@pytest.fixture
def before_the_live_transcript_runs(press_ctrl_c, monkeypatch):
    begin = live_module.LiveTranscriber.start

    def start(live) -> None:
        press_ctrl_c()
        begin(live)

    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    monkeypatch.setattr(live_module.LiveTranscriber, "start", start)


@pytest.fixture
def while_the_sound_server_is_asked(fake_parecord, tmp_path, monkeypatch):
    monkeypatch.setattr(_monitor_watch, "PACTL_TIMEOUT_SECONDS", WAIT_SECONDS)
    (tmp_path / "fake-bin" / "pactl").write_text(_CTRL_C_WHILE_IT_HANGS)


@pytest.mark.usefixtures("cpu_only")
@pytest.mark.parametrize(
    "ctrl_c_comes",
    [
        "while_it_says_what_it_records",
        "while_the_live_transcript_is_loaded",
        "before_the_live_transcript_runs",
        "while_the_sound_server_is_asked",
    ],
)
def test_ctrl_c_before_the_first_look_makes_the_note(
    request, runner, vault_env, fake_parecord, ctrl_c_comes
):
    request.getfixturevalue(ctrl_c_comes)
    words = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")], monitor_segments=[]
    )

    with patch("tapeback._whisper.WhisperModel", return_value=words):
        result = runner.invoke(cli, ["start", "daily", "--no-diarize", "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert Recorder().get_session_info() is None
    assert [gone(call.pid) for call in fake_parecord()] == [True, True]
    assert "I will send the report." in (vault_env / "meetings" / "daily.md").read_text()


def test_ctrl_c_right_before_the_recorders_are_spawned_says_aborted(
    runner, fake_parecord, monkeypatch
):
    """It was a traceback: there was no recording yet to end."""
    monkeypatch.setattr(recorder, "interrupts_held", MagicMock(side_effect=KeyboardInterrupt))

    result = runner.invoke(cli, ["start", "daily"])

    assert result.output.endswith("Aborted!\n")
    assert fake_parecord() == []


def test_ctrl_c_while_the_recorders_are_spawned_leaves_none_of_them(
    runner, fake_parecord, monkeypatch
):
    """It is held until both are noted in the session, and a recorder spawned after it is no part
    of what the terminal ends: "Aborted!", and the microphone was recorded on."""
    spawn, pids = _session.spawn_take, []

    def spawned_after_it(*take) -> int:
        os.kill(os.getpid(), signal.SIGINT)
        pids.append(spawn(*take))
        return pids[-1]

    monkeypatch.setattr(_session, "spawn_take", spawned_after_it)

    result = runner.invoke(cli, ["start", "daily"])

    assert result.output.endswith("Aborted!\n")
    assert [gone(pid) for pid in pids] == [True, True]
    assert not Recorder().is_unfinished()
