"""Ctrl+C after a call, line by line of what the terminal says, and what it leaves (ADR-022).

Scenarios: docs/spec/2027-01-02-what-a-stop-leaves.md. The signals, the recorder's session, ffmpeg,
the models' processes and the vault are real; people are tones.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tapeback import _interrupts, _session, pipeline
from tapeback import cli as cli_module
from tapeback.cli import cli
from tests.calls import LOUD, SESSION, TWO_PEOPLE, WITHOUT_SPEAKERS, lines, note, two_people
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_parecord import process_state, wait_until
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron", "call"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
FOLDER = Path("sessions") / SESSION


@pytest.fixture
def call(fake_audio, fake_parecord, monkeypatch, llm_endpoint):
    """You, then two people on the other side, and a summary to be written."""
    record(fake_audio / "fake.mic.wav", 8.5, [(0.0, 2.0, "Me", LOUD)])
    theirs = [(2.0, 5.0, "Ann", LOUD), (5.0, 8.0, "Boris", LOUD)]
    record(fake_audio / "fake.monitor.wav", 8.5, theirs)
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen3.5-4b")


def _ctrl_c() -> None:
    os.kill(os.getpid(), signal.SIGINT)


@pytest.fixture
def pressed_at(monkeypatch):
    """`pressed_at("Merging")`: Ctrl+C comes as the terminal says so."""

    def arm(line: str) -> None:
        says, waiting = cli_module._echo_status, [line]

        def echo(message: str) -> None:
            says(message)
            if waiting and message.startswith(waiting[0]):
                waiting.clear()
                _ctrl_c()

        monkeypatch.setattr(cli_module, "_echo_status", echo)

    return arm


# What is said as Ctrl+C comes, and what would be said next.
KEPT = {
    "Merging audio channels...": "Stage 'merge' took",
    "Stage 'merge' took": "Stage 'load channels' took",
    "Stage 'load channels' took": "Splitting channels...",
    "Splitting channels...": "Stage 'split' took",
    "Transcribing (this may take a few minutes)...": "Stage 'load model' took",
    "Speech model: GigaAM v4": "Transcription: GigaAM v4 on cpu",
    "Transcription: GigaAM v4 on cpu": "Stage 'transcribe mic' took",
}


@pytest.mark.usefixtures("ctrl_c_while_recording")
@pytest.mark.parametrize(("line", "next_one"), KEPT.items())
def test_before_a_word_is_heard_the_recording_is_kept(
    runner, vault_env, llm_endpoint, pressed_at, line, next_one
):
    pressed_at(line)

    result = runner.invoke(cli, ["start", SESSION])

    said = result.output.splitlines()
    assert said[said.index("Stopping...") + 1] == (
        "The note takes a few minutes. Ctrl+C again ends it now, with what is ready."
    )
    assert next_one not in result.output
    assert "No speech detected" not in result.output
    folder = session_file().parent / FOLDER
    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        f"Stopped. The recording is kept. To make its note, run `tapeback process {folder}`."
    )
    assert [path for path in vault_env.rglob("*") if path.is_file()] == []

    later = runner.invoke(cli, ["process", str(folder)])

    assert later.exit_code == 0, later.output + repr(later.exception)
    assert [line for line in lines(vault_env) if line in TWO_PEOPLE] == TWO_PEOPLE
    assert len(llm_endpoint.requests) == 1
    assert not folder.exists()


def test_while_the_recorders_end_it_waits_for_them(
    runner, recording_started, fake_parecord, monkeypatch
):
    """Both commands were the right one then, each for a moment."""
    recording_started(SESSION)
    end = _session.wait_and_kill
    monkeypatch.setattr(_session, "wait_and_kill", lambda pids: _ctrl_c() or end(pids))

    result = runner.invoke(cli, ["stop"])

    assert result.output.splitlines()[-1] == (
        "Stopped. The recording is kept. To make its note, run "
        f"`tapeback process {session_file().parent / FOLDER}`."
    )
    assert [process_state(recorder.pid) for recorder in fake_parecord()] == [None, None]
    assert not session_file().exists()


PARTIAL = (
    "Interrupted: this transcript covers only a part of the recording. To try again, run "
    f"`tapeback process attachments/audio/{SESSION}.wav --model gigaam-v4` in the vault."
)
ALONE = (
    "The speakers are not told apart: stopped with Ctrl+C. To try again, run "
    f"`tapeback process attachments/audio/{SESSION}.wav --model gigaam-v4` in the vault."
)


@pytest.mark.usefixtures("ctrl_c_while_recording")
@pytest.mark.parametrize(
    ("line", "left"),
    [
        ("Stage 'transcribe monitor' took", (WITHOUT_SPEAKERS[1:], PARTIAL)),
        ("Stage 'transcribe mic' took", (WITHOUT_SPEAKERS, ALONE)),
        ("Diarizing speakers...", (WITHOUT_SPEAKERS, ALONE)),
        ("Diarization: Nemotron-3-Diarization on cpu", (WITHOUT_SPEAKERS, ALONE)),
        ("Stage 'diarize' took", (TWO_PEOPLE, None)),
        ("Audio saved: ", (TWO_PEOPLE, None)),
        ("Saved: ", (TWO_PEOPLE, None)),
        ("Summarizing...", (TWO_PEOPLE, None)),
    ],
)
def test_once_there_are_words_the_note_has_them_and_nobody_waits_for_more(
    runner, vault_env, llm_endpoint, pressed_at, line, left
):
    """The speakers take minutes, and the summary may; and what was broken off is not sent out."""
    transcript, notice = left
    pressed_at(line)

    result = runner.invoke(cli, ["start", SESSION])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == transcript
    notices = [it for it in note(vault_env).splitlines() if it.startswith("> [!warning]")]
    assert notices == ([f"> [!warning] {notice}"] if notice else [])
    assert ("\npartial: true\n" in note(vault_env)) == (notice == PARTIAL)
    written = vault_env / "meetings" / f"{SESSION}.md"
    summary = f"No summary: stopped with Ctrl+C. To add it, run `tapeback summarize {written}`."
    assert result.output.splitlines()[-1] == (PARTIAL if notice == PARTIAL else summary)
    assert llm_endpoint.requests == []
    assert not (session_file().parent / FOLDER).exists()


def test_two_presses_while_the_speakers_are_told_apart_lose_no_word(
    runner, vault_env, pressed_at, monkeypatch, ctrl_c_while_recording
):
    """The second one came where the first was being answered, and there was no note."""
    monkeypatch.setattr(_interrupts, "ONE_PRESS_SECONDS", 0.0)
    monkeypatch.setattr(pipeline, "free_gpu_memory", _ctrl_c)
    pressed_at("Diarization: Nemotron-3-Diarization on cpu")

    result = runner.invoke(cli, ["start", SESSION, "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == WITHOUT_SPEAKERS


def test_a_file_of_ones_own_gets_no_note_without_a_word_either(
    runner, vault_env, tmp_path, pressed_at
):
    """And nothing of it stays in the vault."""
    pressed_at("Transcription: GigaAM v4 on cpu")

    result = runner.invoke(cli, ["process", str(two_people(tmp_path)), "--name", SESSION])

    assert (result.exit_code, result.output.splitlines()[-1]) == (1, "Aborted!")
    assert [path for path in vault_env.rglob("*") if path.is_file()] == []


SLOW_FFMPEG = """#!/bin/sh
echo "$$" >> "$FFMPEG_RUNS"
sleep 0.5
exec "{ffmpeg}" "$@"
"""


@pytest.mark.parametrize("presses", [1, 10], ids=["pressed twice", "held for half a second"])
def test_ctrl_c_twice_in_a_row_is_one(vault_env, fake_parecord, tmp_path, monkeypatch, presses):
    """In a terminal it goes to every process of the command, the merge's ffmpeg included, and the
    note was lost at any pause of up to a second."""
    runs = tmp_path / "ffmpeg-runs"
    runs.touch()
    ffmpeg = tmp_path / "fake-bin" / "ffmpeg"
    ffmpeg.write_text(SLOW_FFMPEG.format(ffmpeg=shutil.which("ffmpeg")))
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("FFMPEG_RUNS", str(runs))
    command = [sys.executable, "-c", "from tapeback.cli import cli; cli()", "start", SESSION]

    with subprocess.Popen(
        [*command, "--no-summarize"],
        cwd=vault_env,
        start_new_session=True,
        stderr=subprocess.PIPE,
        text=True,
    ) as run:
        assert run.stderr is not None
        assert any(line.startswith("Or press Ctrl+C") for line in run.stderr)
        assert wait_until(lambda: len(fake_parecord()) == 2)
        os.killpg(run.pid, signal.SIGINT)
        assert wait_until(lambda: runs.read_text() != "")
        for _ in range(presses):
            os.killpg(run.pid, signal.SIGINT)
            time.sleep(0.05)
        said = run.stderr.read()

    assert run.returncode == 0, said
    assert lines(vault_env) == TWO_PEOPLE
