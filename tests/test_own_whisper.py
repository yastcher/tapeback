"""A Whisper of one's own, by a folder or a repository on the Hub: one that cannot work is known
before the call ends, not after it."""

import shutil
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tapeback.settings import SettingsRefused, get_settings
from tests.fake_hub import hub, no_such_file, whisper_in_cache
from tests.fixtures import (
    create_silent_wav,
    mock_whisper_by_channel,
    mock_whisper_transcribe,
)

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
PLAIN = ["--no-diarize", "--no-summarize"]
OPENAIS_OWN = "openai/whisper-large-v3"
IN_ANOTHER_FORMAT = (
    "huggingface.co has no model.bin in openai/whisper-large-v3: Whisper has to be converted to "
    "CTranslate2, as Systran/faster-whisper-large-v3 is"
)


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_call_is_recorded_and_the_warning_comes_at_its_beginning(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", OPENAIS_OWN)
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())

    result = runner.invoke(cli, ["start", "call", *PLAIN])

    lines = result.stderr.splitlines()
    warned = lines.index(f"Warning: this call will get no transcript: {IN_ANOTHER_FORMAT}")
    assert lines.index("Recording started: call") < warned < lines.index("Stopping...")
    assert lines[-1].startswith(f"Error: Processing failed: {IN_ANOTHER_FORMAT}. Its audio stays")
    assert (vault_env / "attachments" / "audio" / "call.wav").exists()


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_repository_that_holds_a_whisper_is_no_news(runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "Systran/faster-whisper-large-v3")
    hub(monkeypatch, tmp_path, cached=False)
    model = mock_whisper_by_channel([(0.0, 2.0, "Hello.")], [(2.0, 4.0, "Hi.")])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["start", "call", *PLAIN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Warning" not in result.stderr


def test_the_hub_is_not_asked_about_a_model_that_is_here(runner, vault_env, tmp_path, monkeypatch):
    whisper_in_cache(monkeypatch, tmp_path / "cache", "model.bin")
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())
    create_silent_wav(tmp_path / "call.wav", duration=2.0)
    command = ["process", str(tmp_path / "call.wav"), "--model", "Systran/faster-whisper-tiny"]
    model = mock_whisper_transcribe([(0.0, 2.0, "Hello.")])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, [*command, *PLAIN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Hello." in (vault_env / "meetings" / "call.md").read_text()


def test_a_recording_is_refused_with_the_reason(runner, vault_env, tmp_path, monkeypatch):
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())
    create_silent_wav(tmp_path / "call.wav")

    result = runner.invoke(cli, ["process", str(tmp_path / "call.wav"), "--model", OPENAIS_OWN])

    assert result.exit_code == 1
    assert result.stderr.splitlines()[-1] == f"Error: {IN_ANOTHER_FORMAT}"


@pytest.mark.parametrize("folder", ["./whisper", "../whisper", "models/whisper/large"])
def test_a_folder_that_is_not_there_is_not_taken_for_a_repository(folder, monkeypatch):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", folder)

    with pytest.raises(SettingsRefused) as refused:
        get_settings()

    assert str(refused.value) == f"TAPEBACK_STT_MODEL names a folder that is not there: {folder}"
