"""The engine or its model cannot be had: the note is written all the same, and says how to get the
speakers (ADR-023). Recordings go through the CLI as in tests/test_nemotron.py.
"""

import errno
import json
import shlex
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from tapeback import _engine
from tapeback.cli import cli
from tests import fake_pyannote
from tests.calls import (
    AGAIN,
    CALL,
    LOUD,
    MINE,
    SESSION,
    TWO_PEOPLE,
    WITHOUT_SPEAKERS,
    lines,
    note,
    process,
    two_people,
)
from tests.fake_engine.tones import record
from tests.fake_hub import hub
from tests.fixtures import mock_whisper_by_channel, requires_pyannote

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


def test_cached_models_need_no_network(runner, vault_env, nemotron, tmp_path):
    process(runner, two_people(tmp_path), [MINE], CALL)

    assert lines(vault_env) == TWO_PEOPLE
    assert nemotron == [
        (
            "handy-computer/Nemotron-3-Diarization-gguf",
            "Nemotron-3-Diarization-Q8_0.gguf",
            "dfb4385f5adcd8a108821404b787dbf3835b4590",
            True,
        )
    ]


def test_without_the_model_the_note_has_no_speakers_and_says_how_to_run_it_again(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    """Scenario: the first run is offline."""
    hub(monkeypatch, tmp_path, cached=False, down=ConnectionError("no route"))

    result = process(runner, two_people(tmp_path), [MINE], CALL)

    why = "the speaker model could not be downloaded from huggingface.co (ConnectionError)"
    assert lines(vault_env) == WITHOUT_SPEAKERS
    assert (
        f"\n> [!warning] The speakers are not told apart: {why}. To try again, run "
        f"`tapeback process attachments/audio/{SESSION}.wav --model large-v3-turbo "
        "--no-summarize` in the vault.\n\n---\n"
    ) in note(vault_env)
    assert f"Warning: speakers are not told apart: {why}." in result.output


def test_running_it_again_as_the_note_says_adds_the_speakers_to_the_same_words(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    """The second run tells the speakers apart, and does not transcribe the call once more."""
    with monkeypatch.context() as offline:
        hub(offline, tmp_path, cached=False, down=ConnectionError("no route"))
        process(runner, two_people(tmp_path), [MINE], CALL)
    command = note(vault_env).split("run `tapeback ")[1].split("`")[0]
    monkeypatch.chdir(vault_env)

    model = mock_whisper_by_channel([], [])
    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, shlex.split(command))

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env, AGAIN) == TWO_PEOPLE
    assert "[!warning]" not in note(vault_env, AGAIN)
    model.transcribe.assert_not_called()


def test_the_command_to_run_it_again_keeps_what_this_run_was_told(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    hub(monkeypatch, tmp_path, cached=False, down=ConnectionError("no route"))

    process(runner, two_people(tmp_path), [MINE], CALL, "--with", "Anna Maria", "--diarize-mic")

    assert (
        f"run `tapeback process attachments/audio/{SESSION}.wav --model large-v3-turbo "
        "--with 'Anna Maria' --diarize-mic --no-summarize` in the vault."
    ) in note(vault_env)


def test_the_command_to_run_it_again_does_not_go_to_an_llm(
    runner, vault_env, nemotron, tmp_path, monkeypatch, llm_endpoint
):
    """--with may name somebody who never spoke, and masking knows the names of those who did."""
    hub(monkeypatch, tmp_path, cached=False, down=ConnectionError("no route"))
    alone = record(tmp_path / "call.wav", 8.5, [(0.0, 2.0, "Me", LOUD)], [])
    process(runner, alone, [MINE], [], "--with", "Anna Maria", "--diarize-mic")
    assert "--with 'Anna Maria'" in note(vault_env)
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen3.5-4b")

    result = runner.invoke(cli, ["summarize", str(vault_env / "meetings" / f"{SESSION}.md")])

    assert result.exit_code == 0, result.output + repr(result.exception)
    [request] = llm_endpoint.requests
    assert b"Anna Maria" not in request.raw
    _, user = json.loads(request.body)["messages"]
    assert user["content"].endswith(
        "to an output tapeback did not record.\n\n---\n\n[00:00:00] **Room:** Shall we start?\n"
    )


@pytest.mark.parametrize(
    "failure",
    [
        (
            OSError(errno.ENOMEM, "Cannot allocate memory", str(Path.home() / ".cache/m.gguf")),
            "[Errno 12] Cannot allocate memory: '~/.cache/m.gguf'",
        ),
        (NotImplementedError(), "NotImplementedError"),
    ],
    ids=["no memory", "no message"],
)
def test_whatever_breaks_the_engine_the_note_is_written(
    runner, vault_env, nemotron, tmp_path, monkeypatch, failure
):
    """Native code and an operating system lie under it, each with errors of its own. The note
    may go to an LLM, so what it quotes has no home directory in it."""
    error, why = failure
    monkeypatch.setattr("tapeback._engine.worker_command", Mock(side_effect=error))

    result = process(runner, two_people(tmp_path), [MINE], CALL)

    assert lines(vault_env) == WITHOUT_SPEAKERS
    assert f"> [!warning] The speakers are not told apart: {why}. " in note(vault_env)
    assert f"Warning: speakers are not told apart: {why}." in result.output


@pytest.mark.usefixtures("nemotron")
def test_ctrl_c_while_the_speakers_are_told_apart_leaves_the_words(
    runner, vault_env, tmp_path, monkeypatch
):
    """They are all there by then, and an hour's speakers take a processor three minutes more."""
    read, ctrl_c = json.loads, iter([KeyboardInterrupt()])

    def loads(line, **options):
        if b"device" in line:
            for pressed in ctrl_c:
                raise pressed
        return read(line, **options)

    monkeypatch.setattr("tapeback._engine.json.loads", loads)

    result = process(runner, two_people(tmp_path), [MINE], CALL)

    assert next(ctrl_c, None) is None
    said = "speakers are not told apart: stopped with Ctrl+C."
    assert f"Warning: {said}" in result.output.splitlines()
    assert lines(vault_env) == WITHOUT_SPEAKERS
    assert f"\n> [!warning] The {said} To try again, run " in note(vault_env)


@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
@pytest.mark.parametrize(
    "needs",
    [
        ("", "pyannote needs a Hugging Face token in TAPEBACK_HF_TOKEN"),
        (
            "hf_fake",
            "pyannote needs its package: tapeback-diarize, or tapeback[diarize] with pip or uv",
        ),
    ],
    ids=["no token", "no package"],
)
def test_pyannote_without_what_it_needs_leaves_a_note_that_says_so(
    runner, vault_env, tmp_path, monkeypatch, needs, channels
):
    token, lack = needs
    monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "pyannote")
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", token)
    fake_pyannote.package(tmp_path, monkeypatch, installed=False)
    memo = [(2.0, 5.0, "Ann", LOUD), (5.0, 8.0, "Boris", LOUD)]
    audio = two_people(tmp_path) if channels == 2 else record(tmp_path / "memo.wav", 8.5, memo)

    result = process(runner, audio, [MINE], CALL)

    assert len(lines(vault_env)) == channels
    assert "**Speaker" not in note(vault_env)
    assert (
        f"> [!warning] The speakers are not told apart: {lack}. To try again, run "
        f"`tapeback process attachments/audio/{SESSION}.wav --model large-v3-turbo "
        "--no-summarize` in the vault.\n"
    ) in note(vault_env)
    assert f"Warning: speakers are not told apart: {lack}." in result.output


def test_when_only_the_room_fails_the_note_says_whom_it_does_not_tell_apart(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    """The other side was told apart before the engine broke."""
    engine = _engine.worker_command
    commands = Mock(side_effect=[engine("tapeback._nemotron_worker"), OSError("broken")])
    monkeypatch.setattr(_engine, "worker_command", commands)

    result = process(runner, two_people(tmp_path), [MINE], CALL, "--diarize-mic")

    assert lines(vault_env) == [
        "[00:00:00] **Room:** Shall we start?",
        *TWO_PEOPLE[1:],
    ]
    assert "> [!warning] The people at the microphone are not told apart: broken. To" in note(
        vault_env
    )
    assert "Warning: people at the microphone are not told apart: broken." in result.output


@requires_pyannote
def test_whatever_breaks_pyannote_the_note_is_written(runner, vault_env, tmp_path, monkeypatch):
    """Installed and broken: torch built for another CUDA, a token without the terms accepted."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    broken = OSError("\nlibtorch_cuda.so: cannot open shared object file\nmore lines")

    with patch("pyannote.audio.Pipeline.from_pretrained", side_effect=broken):
        process(runner, two_people(tmp_path), [MINE], CALL)

    assert lines(vault_env) == WITHOUT_SPEAKERS
    assert (
        "The speakers are not told apart: libtorch_cuda.so: cannot open shared object file. To"
    ) in note(vault_env)
