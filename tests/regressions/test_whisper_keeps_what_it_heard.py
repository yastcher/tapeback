"""Regression: Whisper's process gave its phrases only once it had them all.

Ctrl+C twenty minutes into a recording left a note without a word, and so did a process the system
killed for want of memory. Now every phrase is on its way as it is heard, and a channel that broke
off by itself does not take the other one along. The processes are real; in Whisper's,
faster-whisper is tests/fake_engine.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tapeback.cli import cli
from tests.calls import LOUD, SESSION, lines, note, two_people
from tests.fake_engine import they_say
from tests.fake_engine.tones import record

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
RUN = ["--name", SESSION, "--no-diarize", "--no-summarize"]


@pytest.fixture
def three_phrases(tmp_path, monkeypatch):
    """You, then two people on the other side, for a Whisper in a process of its own."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "tiny")
    monkeypatch.setenv("TAPEBACK_ISOLATE_TRANSCRIPTION", "true")
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )
    return two_people(tmp_path)


@pytest.mark.parametrize("twice", [False, True], ids=["once", "twice"])
def test_ctrl_c_keeps_the_phrases_heard_by_then(vault_env, three_phrases, monkeypatch, twice):
    """In a terminal it reaches both processes. Pressed again while the model's one ends, it means
    the same."""
    monkeypatch.setenv("FAKE_ENGINE", "hangs later" + ", and ends slowly" * twice)
    command = [sys.executable, "-c", "from tapeback.cli import cli; cli()", "process"]

    with subprocess.Popen(
        [*command, str(three_phrases), *RUN],
        cwd=vault_env,
        start_new_session=True,
        stderr=subprocess.PIPE,
        text=True,
    ) as run:
        assert run.stderr is not None
        said = ""
        for moment in ("one phrase is out", "ending")[: 1 + twice]:
            while moment not in said and (line := run.stderr.readline()):
                said += line
            os.killpg(run.pid, signal.SIGINT)
        said += run.stderr.read()

    assert run.returncode == 0, said
    assert "Skipping the mic channel" in said
    assert lines(vault_env) == ["[00:00:02] **Other:** The report is ready."]
    assert "\npartial: true\n" in note(vault_env)
    assert "**Duration:** 8s | **Language:** en" in note(vault_env)


def test_ctrl_c_as_a_phrase_comes_in_keeps_it(runner, vault_env, three_phrases, monkeypatch):
    """Once in many runs it came between the phrase's line and the list of phrases."""
    monkeypatch.setenv("FAKE_ENGINE", "hangs later")
    read, ctrl_c = json.loads, iter([KeyboardInterrupt()])

    def loads(line, **options):
        if "The report" in line:
            for pressed in ctrl_c:
                raise pressed
        return read(line, **options)

    monkeypatch.setattr("tapeback._isolated.json.loads", loads)

    result = runner.invoke(cli, ["process", str(three_phrases), *RUN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert next(ctrl_c, None) is None
    assert "keeping the 1 segments the worker sent" in result.output
    assert lines(vault_env) == ["[00:00:02] **Other:** The report is ready."]


@pytest.mark.parametrize("model", ["tiny", "gpt-transcribe"])
def test_ctrl_c_before_a_word_is_heard_still_gives_a_note(
    runner, vault_env, tmp_path, monkeypatch, model
):
    """How long the recording is nobody has said by then, and which language it is."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", model)
    stopped = Mock(side_effect=KeyboardInterrupt)
    if model == "gpt-transcribe":
        monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
        monkeypatch.setenv("TAPEBACK_STT_API_KEY", "sk-synthetic-stt")
        monkeypatch.setattr("openai.resources.audio.transcriptions.Transcriptions.create", stopped)
    else:
        monkeypatch.setattr(
            "tapeback._whisper.WhisperModel", Mock(return_value=Mock(transcribe=stopped))
        )

    result = runner.invoke(cli, ["process", str(two_people(tmp_path)), *RUN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    stopped.assert_called_once()
    assert lines(vault_env) == []
    assert "\npartial: true\n" in note(vault_env)
    assert "**Duration:** 8s | **Language:** unknown" in note(vault_env)


def test_a_process_that_died_leaves_its_phrases_and_the_other_channel(
    runner, vault_env, three_phrases, monkeypatch
):
    monkeypatch.setenv("FAKE_ENGINE", "dies later")

    result = runner.invoke(cli, ["process", str(three_phrases), *RUN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Other:** The report is ready.",
    ]
    assert "\npartial: true\n" in note(vault_env)
    assert "**Duration:** 8s | **Language:** en" in note(vault_env)


@pytest.mark.parametrize("mine", [["Shall we start?"], []], ids=["heard", "it fails there too"])
def test_an_engine_that_died_leaves_its_words_and_the_other_channel(
    runner, vault_env, tmp_path, monkeypatch, mine
):
    """GigaAM and Parakeet. When the microphone cannot be heard either, what there is stays."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("FAKE_ENGINE", "dies later")
    they_say(monkeypatch, Me=mine, Ann=["The report is ready.", "Go."])
    audio = record(
        tmp_path / "call.wav",
        43.0,
        [(0.0, 2.0, "Me", LOUD)],
        [(2.0, 5.0, "Ann", LOUD), (40.0, 42.0, "Ann", LOUD)],
    )

    result = runner.invoke(cli, ["process", str(audio), *RUN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == [
        *("[00:00:00] **You:** " + line for line in mine),
        "[00:00:02] **Other:** The report is ready.",
    ]
    assert "\npartial: true\n" in note(vault_env)
    failed = "Warning: your side is not transcribed: the engine ended" in result.output
    assert failed == (not mine)
