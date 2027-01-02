"""Regression: an everyday refusal of a command came as a page of traceback.

The sentences were written for a person, and nothing caught them: a second `tapeback start`, a file
with no sound in it. The tray logged such a page for every call it could not process.
"""

import json
import shutil
from unittest.mock import MagicMock, patch

import pytest

from tapeback.cli import cli
from tapeback.settings import get_settings
from tapeback.tray import TrayApp, _Shown
from tests.fixtures import create_silent_wav, mock_whisper_by_channel, mock_whisper_transcribe

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
SAID = "We ship it on Friday."
PLAIN = ["--no-diarize", "--no-summarize"]


@pytest.fixture
def told(runner):
    """What a command that cannot do its work ends with: one line on stderr, and code 1."""

    def run(*command: str) -> str:
        result = runner.invoke(cli, list(command))
        assert (result.exit_code, type(result.exception)) == (1, SystemExit), result.output
        return result.stderr.splitlines()[-1]

    return run


def test_there_is_nothing_to_stop(told, vault_env):
    assert told("stop") == "Error: No recording in progress."


def test_a_recording_is_in_progress_already(told, recording_started):
    recording_started("2026-10-06_10-30-00")

    assert told("start") == (
        "Error: Recording already in progress. Run 'tapeback stop' to finish it first."
    )


@pytest.mark.parametrize("missing", ["pactl", "parecord"])
def test_the_tools_that_record_are_not_installed(missing, told, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    if missing == "pactl":
        (tmp_path / "parecord").touch(0o755)

    assert told("start") == (
        f"Error: {missing} not found. Install: sudo apt install pulseaudio-utils"
    )


def test_a_file_holds_no_sound(told, vault_env, tmp_path):
    text, empty = tmp_path / "notes.mp3", tmp_path / "empty.wav"
    text.write_text("not a sound")
    empty.touch()

    line = told("process", str(text))
    assert line.startswith("Error: ffmpeg failed to convert notes.mp3 (exit ")
    assert line.partition("): ")[2]  # and its reason
    assert " @ 0x" not in line
    assert told("process", str(empty)) == "Error: empty.wav is empty."


def test_ffmpeg_is_not_installed(told, vault_env, tmp_path, monkeypatch):
    create_silent_wav(tmp_path / "call.wav")
    monkeypatch.setenv("PATH", str(tmp_path))

    assert told("process", str(tmp_path / "call.wav")) == (
        "Error: ffmpeg not found. Install: sudo apt install ffmpeg"
    )


def test_the_vault_is_out_of_reach(told, tmp_path, monkeypatch):
    create_silent_wav(tmp_path / "call.wav")
    (tmp_path / "vault").touch()
    monkeypatch.setenv("TAPEBACK_VAULT_PATH", str(tmp_path / "vault"))

    line = told("process", str(tmp_path / "call.wav"))

    assert line == f"Error: Not a directory: {tmp_path / 'vault' / 'attachments' / 'audio'}"


def test_no_llm_can_be_asked_for_a_summary(told, vault_env, tmp_path):
    note, sound = tmp_path / "call.md", tmp_path / "call.wav"
    note.write_text("# Meeting 2026-10-06 10:30\n\n[00:00:00] **You:** Hello.\n")
    create_silent_wav(sound)

    assert told("summarize", str(note)) == (
        "Error: Summarization failed: No LLM providers available. "
        "Set TAPEBACK_LLM_API_KEY or a provider-specific API key environment variable."
    )
    assert told("summarize", str(sound)) == f"Error: {sound} is not a note: it is not UTF-8 text."


def test_the_tray_logs_a_call_it_could_not_process_in_a_line(recording_started, caplog):
    session = "2026-10-06_10-30-00"
    recording_started(session)
    broken = RuntimeError("decoder exploded")
    app = TrayApp(get_settings())
    app._find_recording()
    assert app._shown is not None

    with (
        patch("tapeback._whisper.WhisperModel", side_effect=broken),
        caplog.at_level("ERROR", logger="tapeback.tray"),
    ):
        app._do_stop_and_process(app._shown)

    [record] = caplog.records
    assert record.getMessage().startswith("Processing failed: decoder exploded. The recording is")
    assert record.exc_info is None


@pytest.mark.parametrize("defect", [False, True])
def test_the_tray_says_why_it_does_not_record(defect, vault_env, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("PATH", str(tmp_path))
    app = TrayApp(get_settings())

    if defect:
        start = MagicMock(side_effect=IndexError("list index out of range"))
        monkeypatch.setattr(app._recorder, "start", start)

    with caplog.at_level("ERROR", logger="tapeback.tray"):
        app._do_start(_Shown())

    [record] = caplog.records
    if defect:
        assert record.getMessage() == "Failed to start recording: list index out of range"
        assert record.exc_info is not None
    else:
        assert record.getMessage() == (
            "Failed to start recording: parecord not found. Install: "
            "sudo apt install pulseaudio-utils"
        )
        assert record.exc_info is None


@pytest.mark.parametrize("given", [[], ["--name", "../client: call"]], ids=["its own", "given"])
def test_any_name_will_do_for_a_file(given, runner, vault_env, tmp_path):
    """A file is named by whoever made it, and `My meeting.mp3` is as good a name as any."""
    audio = tmp_path / "My meeting (1).wav"
    create_silent_wav(audio, duration=2.0)
    model = mock_whisper_transcribe([(0.0, 2.0, SAID)])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), *given, *PLAIN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    [note] = (vault_env / "meetings").iterdir()
    assert note.name == ("client-call.md" if given else "My-meeting-1.md")
    assert SAID in note.read_text()


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_call_is_recorded_whatever_its_name(runner, vault_env, fake_parecord):
    """A refusal here is the beginning of the call, lost."""
    model = mock_whisper_by_channel([(0.0, 2.0, SAID)], [(2.0, 4.0, "Good.")])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["start", "weekly standup", *PLAIN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Recording started: weekly-standup" in result.stderr.splitlines()
    assert (vault_env / "meetings" / "weekly-standup.md").exists()


@pytest.mark.parametrize(("first", "kept"), [("", "Ж" * 100), ("a", "a" + "Ж" * 99)])
def test_a_long_name_is_cut_before_the_work_and_not_after_it(
    first, kept, runner, vault_env, tmp_path
):
    """A Cyrillic letter is two bytes, and the disk takes 255 with all that tapeback adds: the whole
    transcription was lost to "File name too long"."""
    audio = tmp_path / f"{first}{'Ж' * 124}.wav"
    create_silent_wav(audio, duration=2.0)
    model = mock_whisper_transcribe([(0.0, 2.0, SAID)])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), *PLAIN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert [note.stem for note in (vault_env / "meetings").iterdir()] == [kept]
    assert [sound.stem for sound in (vault_env / "attachments" / "audio").iterdir()] == [kept]


def test_a_name_with_nothing_to_keep_is_refused(told, vault_env, tmp_path):
    why = "cannot name a note: it has no letter and no digit. For a file, give a name with --name."
    (tmp_path / "🎉.wav").touch()

    assert told("start", "...") == f"Error: '...' {why}"
    assert told("process", str(tmp_path / "🎉.wav")) == f"Error: '🎉' {why}"


def test_a_defect_keeps_its_traceback(runner, vault_env, tmp_path):
    """It is for whoever mends it: `list index out of range` alone tells nothing."""
    create_silent_wav(tmp_path / "call.wav")
    defect = IndexError("list index out of range")

    with patch("tapeback.pipeline.process_mono_file", side_effect=defect):
        result = runner.invoke(cli, ["process", str(tmp_path / "call.wav"), *PLAIN])

    assert result.exception is defect


def test_the_run_record_names_the_error(runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_RUN_LOG_DIR", str(tmp_path / "runs"))
    (tmp_path / "empty.wav").touch()

    runner.invoke(cli, ["process", str(tmp_path / "empty.wav")])

    [record] = (tmp_path / "runs").iterdir()
    assert json.loads(record.read_text())["error"] == "TapebackError: empty.wav is empty."
