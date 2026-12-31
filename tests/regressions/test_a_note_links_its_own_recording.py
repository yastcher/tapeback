"""Regression: a note named a recording that was not its own.

The vault never overwrites, so a second recording under a taken name is stored as `call_1.wav`,
and one that already lies in the vault keeps the name it has. The note linked `<its name>.wav`
all the same: somebody else's meeting, or no file at all.
"""

import shutil
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.fixtures import create_mono_wav, mock_whisper_transcribe

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


def _process(runner, audio, name: str) -> None:
    model = mock_whisper_transcribe([(0.0, 1.0, "Hello there.")])
    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        command = ["process", str(audio), "--name", name, "--no-diarize", "--no-summarize"]
        result = runner.invoke(cli, command)
    assert result.exit_code == 0, result.output + repr(result.exception)


def _linked(vault, note: str) -> str:
    text = (vault / "meetings" / f"{note}.md").read_text()
    return text.split("[[attachments/audio/")[1].split("]]")[0]


def test_when_the_name_is_taken(runner, vault_env, tmp_path):
    first, second = tmp_path / "monday.wav", tmp_path / "tuesday.wav"
    create_mono_wav(first, 1.0)
    create_mono_wav(second, 2.0)

    _process(runner, first, "call")
    _process(runner, second, "call")

    stored = vault_env / "attachments" / "audio"
    assert _linked(vault_env, "call") == "call.wav"
    assert _linked(vault_env, "call_1") == "call_1.wav"
    assert (stored / "call_1.wav").read_bytes() == second.read_bytes()


def test_when_a_recording_is_started_under_a_taken_name(
    runner, vault_env, cpu_only, fake_parecord, ctrl_c_while_recording
):
    stored = vault_env / "attachments" / "audio" / "weekly.wav"
    stored.parent.mkdir(parents=True)
    create_mono_wav(stored, 1.0)

    model = mock_whisper_transcribe([(0.0, 1.0, "Hello there.")])
    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        command = ["start", "weekly", "--no-live", "--no-diarize", "--no-summarize"]
        result = runner.invoke(cli, command)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert _linked(vault_env, "weekly") == "weekly_1.wav"


def test_when_the_recording_lies_in_the_vault_under_another_name(runner, vault_env, tmp_path):
    stored = vault_env / "attachments" / "audio" / "2026-12-01.wav"
    stored.parent.mkdir(parents=True)
    create_mono_wav(stored, 1.0)

    _process(runner, stored, "planning")

    assert _linked(vault_env, "planning") == "2026-12-01.wav"
