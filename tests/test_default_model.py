"""A recording with nothing set: the model and the speakers of a fresh install (ADR-023, ADR-024),
ended by Ctrl+C, by another terminal or by the tray, and its live note.

The recorder, the session, ffmpeg, the engines' processes and the vault are real. Faked are
`parecord`, which records people as tones, and the engine that hears them (tests/fake_engine).
"""

import os
import shlex
import shutil
import signal
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tapeback import cli as cli_module
from tapeback.cli import cli
from tapeback.models import Segment
from tapeback.settings import get_settings
from tests.calls import LOUD, SESSION, TWO_PEOPLE, WITHOUT_SPEAKERS, lines, note
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_hub import hub
from tests.fake_parecord import WAIT_SECONDS, process_state, wait_until
from tests.fixtures import requires_dbus_next
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.default_model,
    pytest.mark.usefixtures("cpu_only", "nemotron", "call"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]

START = ["start", SESSION, "--no-summarize"]


@pytest.fixture
def call(fake_audio, fake_parecord, monkeypatch):
    """What is recorded: you, then two people on the other side."""
    record(fake_audio / "fake.mic.wav", 8.5, [(0.0, 2.0, "Me", LOUD)])
    theirs = [(2.0, 5.0, "Ann", LOUD), (5.0, 8.0, "Boris", LOUD)]
    record(fake_audio / "fake.monitor.wav", 8.5, theirs)
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )


def _is_the_whole_note(vault_env) -> None:
    assert "\nlanguage: en\nstt_model: gigaam-v4\n" in note(vault_env)
    assert lines(vault_env) == TWO_PEOPLE
    assert "[!warning]" not in note(vault_env)


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_call_stopped_with_ctrl_c_gets_its_note(runner, vault_env):
    result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Speech model: GigaAM v4, for Russian and English" in result.output.splitlines()
    _is_the_whole_note(vault_env)


def test_a_call_stopped_from_another_terminal_gets_its_note(runner, vault_env, recording_started):
    recording_started(SESSION, summarize=False)

    result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    _is_the_whole_note(vault_env)


def test_the_draft_of_the_terminal_that_recorded_goes_too(runner, vault_env, recording_started):
    recording_started(SESSION, summarize=False)
    draft = vault_env / "meetings" / f"{SESSION}_live.md"
    draft.parent.mkdir(exist_ok=True)
    draft.write_text("recording in progress")

    result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert [path.name for path in draft.parent.iterdir()] == [f"{SESSION}.md"]


@requires_dbus_next
def test_a_call_stopped_from_the_tray_gets_its_note(vault_env, recording_started):
    from tapeback.tray import TrayApp  # noqa: PLC0415 -- optional dep

    recording_started(SESSION, summarize=False)

    app = TrayApp(get_settings())
    app._find_recording()
    assert app._shown is not None
    app._do_stop_and_process(app._shown)

    _is_the_whole_note(vault_env)


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_first_call_without_a_network_gets_its_note_later(
    runner, vault_env, tmp_path, monkeypatch
):
    """Scenario: the first run has no network."""
    with monkeypatch.context() as offline:
        hub(offline, tmp_path, cached=False, down=ConnectionError("no route"))
        result = runner.invoke(cli, START)

    why, command = result.output.splitlines()[-1].split(" To make its note, run `tapeback ")
    assert result.exit_code == 1
    assert why.startswith(
        "Error: Processing failed: the speech model could not be downloaded from huggingface.co "
        "(ConnectionError). The recording is kept."
    )
    assert list((vault_env / "meetings").iterdir()) == []

    again = runner.invoke(cli, shlex.split(command.removesuffix("`.")))

    assert again.exit_code == 0, again.output + repr(again.exception)
    _is_the_whole_note(vault_env)


@pytest.mark.usefixtures("ctrl_c_while_recording")
@pytest.mark.parametrize("until", ["the recording has stopped", "the call has its note"])
def test_ctrl_c_again_skips_the_rest_of_the_live_note_and_the_call_gets_its_own(
    runner, vault_env, fake_parecord, monkeypatch, capsys, until
):
    """A piece of the draft may take minutes, and the finished note needs none of it. The one being
    heard goes on in the background, and nothing may come of it."""
    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    finished = vault_env / "meetings" / f"{SESSION}.md"
    its_end = {
        "the recording has stopped": lambda: not session_file().exists(),
        "the call has its note": finished.exists,
    }[until]
    drafting: list[threading.Thread] = []

    def a_slow_model(_piece, *, on_status):
        drafting.append(threading.current_thread())
        if len(drafting) == 1:
            os.kill(os.getpid(), signal.SIGINT)
            wait_until(its_end)
        on_status("Warning: transcription failed, trying again on the CPU")
        return [Segment(0.0, 1.0, "Too late for anybody.")], {"language": "en", "duration": 1.0}

    monkeypatch.setattr("tapeback.live.load_transcriber", lambda _: Mock(transcribe=a_slow_model))

    result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    _is_the_whole_note(vault_env)
    (draft,) = drafting
    draft.join(WAIT_SECONDS)
    assert [path.name for path in finished.parent.iterdir()] == [finished.name]
    assert "Warning" not in result.output + capsys.readouterr().err
    assert [process_state(recorder.pid) for recorder in fake_parecord()] == [None, None]


def test_the_live_note_is_there_during_the_call_and_the_finished_one_after_it(
    runner, vault_env, monkeypatch
):
    for name, value in {"LIVE": "true", "LIVE_INTERVAL": "1", "LIVE_MIN_CHUNK": "1"}.items():
        monkeypatch.setenv(f"TAPEBACK_{name}", value)
    draft = f"{SESSION}_live"
    read: list[str] = []

    def until_both_sides_are_there(_seconds: float) -> None:
        path = vault_env / "meetings" / f"{draft}.md"
        wait_until(lambda: path.exists() and lines(vault_env, draft) == WITHOUT_SPEAKERS)
        read.extend(lines(vault_env, draft))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=until_both_sides_are_there))

    result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert read == WITHOUT_SPEAKERS
    assert "Warning" not in result.output
    assert [path.name for path in (vault_env / "meetings").iterdir()] == [f"{SESSION}.md"]
    _is_the_whole_note(vault_env)
