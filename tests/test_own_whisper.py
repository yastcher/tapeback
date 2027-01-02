"""A Whisper of one's own, by a folder or a repository on the Hub. Whether it is there changes with
the disk and the Hub, not with the settings: a call is recorded without it and says so at its
beginning, what transcribes at once refuses, and what needs no speech model does not ask."""

import shutil
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tapeback import _models, cli_setup
from tapeback import cli as cli_module
from tapeback.cli import cli
from tapeback.settings import get_settings
from tests.calls import LONG_CALL, MINE, SESSION, note, process, two_long_speeches
from tests.fake_hub import hub, no_such_file, whisper_in_cache
from tests.fake_parecord import WAIT_SECONDS, gone, wait_until
from tests.fixtures import (
    create_silent_wav,
    mock_whisper_by_channel,
    mock_whisper_transcribe,
    requires_dbus_next,
)
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
PLAIN = ["--no-diarize", "--no-summarize"]
GONE = "TAPEBACK_STT_MODEL names a folder that is not there: ./whisper"
CANNOT_WORK = {
    "openai/whisper-large-v3": "huggingface.co has no model.bin in openai/whisper-large-v3: "
    "Whisper has to be converted to CTranslate2, as Systran/faster-whisper-large-v3 is",
    "./whisper": GONE,
    "models/whisper/large": (
        "TAPEBACK_STT_MODEL names a folder that is not there: models/whisper/large"
    ),
    "./cut-off": "TAPEBACK_STT_MODEL names a folder with no Whisper in it, no model.bin: ./cut-off",
}


@pytest.fixture(params=CANNOT_WORK.items(), ids=list(CANNOT_WORK))
def cannot_work(request, tmp_path, monkeypatch):
    """A model that is set and is not there, and why."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cut-off").mkdir()
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())
    monkeypatch.setenv("TAPEBACK_STT_MODEL", request.param[0])
    return request.param


@pytest.mark.usefixtures("ctrl_c_while_recording")
def test_a_call_is_recorded_and_the_warning_comes_at_its_beginning(runner, vault_env, cannot_work):
    _model, why = cannot_work

    result = runner.invoke(cli, ["start", "call", *PLAIN])

    lines = result.stderr.splitlines()
    warned = lines.index(f"Warning: this call will get no transcript: {why}")
    assert lines.index("Recording started: call") < warned < lines.index("Stopping...")
    assert lines[-1].startswith(f"Error: Processing failed: {why}. The recording is kept.")
    kept = session_file().parent / "sessions" / "call"
    assert {"mic.wav", "monitor.wav", "session.json"} <= {path.name for path in kept.iterdir()}


def test_the_recorders_are_watched_while_the_hub_is_silent(
    runner, vault_env, fake_parecord, monkeypatch
):
    """It was asked first, for up to ten seconds, and one that had died was not restarted."""
    answers, answered = threading.Event(), threading.Event()

    def silent_hub(_url, *, timeout):
        answers.wait(WAIT_SECONDS)
        answered.set()
        raise no_such_file()

    monkeypatch.setattr(_models, "get_hf_file_metadata", silent_hub)
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "openai/whisper-large-v3")
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    watched = []

    def until_it_is_restarted(_seconds: float) -> None:
        if len(fake_parecord()) == 3:
            watched.append(not answered.is_set())
            answers.set()
            raise KeyboardInterrupt
        time.sleep(0.01)

    monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=until_it_is_restarted))

    runner.invoke(cli, ["start", "call", *PLAIN])

    assert watched == [True]


@requires_dbus_next
def test_the_tray_runs_and_records_and_says_so_too(vault_env, fake_parecord, cannot_work, caplog):
    from tapeback.tray import TrayApp, _Shown  # noqa: PLC0415 -- optional dep

    app, shown = TrayApp(get_settings()), _Shown()
    with caplog.at_level("INFO", logger="tapeback.tray"):
        app._do_start(shown)

    assert [record.getMessage() for record in caplog.records] == [
        f"Recording started: {shown.name}",
        f"This call will get no transcript: {cannot_work[1]}",
    ]
    assert wait_until(lambda: len(fake_parecord()) == 2)
    assert not any(gone(recorder.pid) for recorder in fake_parecord())


@requires_dbus_next
def test_a_stop_in_the_tray_does_not_wait_for_what_the_hub_says(
    vault_env, fake_parecord, monkeypatch
):
    from tapeback.tray import TrayApp  # noqa: PLC0415 -- optional dep

    asked, answers = threading.Event(), threading.Event()

    def slow_hub(_url, *, timeout):
        asked.set()
        answers.wait(WAIT_SECONDS)
        raise no_such_file()

    monkeypatch.setattr(_models, "get_hf_file_metadata", slow_hub)
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "openai/whisper-large-v3")
    app = TrayApp(get_settings())
    app._on_start()
    assert asked.wait(WAIT_SECONDS)
    assert wait_until(lambda: len(fake_parecord()) == 2)

    app._on_stop()

    assert app._shown is not None
    assert app._shown.stopping is not None
    assert wait_until(lambda: all(gone(recorder.pid) for recorder in fake_parecord()))
    assert not answers.is_set()
    answers.set()
    app._shown.stopping.join()


def test_a_recording_is_refused_at_once(runner, vault_env, tmp_path, cannot_work):
    create_silent_wav(tmp_path / "call.wav")

    result = runner.invoke(cli, ["process", str(tmp_path / "call.wav"), *PLAIN])

    assert (result.exit_code, result.output) == (1, f"Error: {cannot_work[1]}\n")
    assert list(vault_env.iterdir()) == []


@pytest.mark.usefixtures("nemotron")
def test_what_needs_no_speech_model_does_without_it(runner, vault_env, tmp_path, monkeypatch):
    process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)
    its_note = str(vault_env / "meetings" / f"{SESSION}.md")
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "./whisper")

    status = runner.invoke(cli, ["status"])
    learn = runner.invoke(cli, ["voices", "learn", its_note, "Speaker 1=Boris"])
    summarize = runner.invoke(cli, ["summarize", its_note, "--show-masked"])

    assert status.exit_code == 0, status.output
    assert f"\nSTT model: {GONE}\n" in status.output
    assert learn.output.splitlines()[-1] == "Learned Boris's voice."
    assert "**Boris:** I will start with the numbers." in note(vault_env)
    assert "**Boris:** I will start with the numbers." in summarize.stdout


def test_status_asks_nobody_on_the_network(runner, vault_env, tmp_path, monkeypatch):
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "openai/whisper-large-v3")

    result = runner.invoke(cli, ["status"])

    assert "\nSTT model: openai/whisper-large-v3\n" in result.output


def test_a_folder_named_as_a_cloud_model_is_not_asked_about(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gpt-transcribe").mkdir()
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")

    result = runner.invoke(cli, ["status"])

    assert "\nSTT model: gpt-transcribe\n" in result.output


@pytest.mark.parametrize("asked", [True, False], ids=["at the terminal", "another switch"])
def test_setup_tells_of_it_and_mends_it(runner, real_env_files, monkeypatch, asked):
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_STT_MODEL=./whisper\n")
    monkeypatch.setattr(cli_setup, "_stdin_is_terminal", lambda: asked)
    monkeypatch.setattr(cli_setup, "_fetch", lambda _model: None)

    result = runner.invoke(cli, ["setup"] if asked else ["setup", "--no-summarize"], input="\n\n\n")

    said = result.output.splitlines()
    assert result.exit_code == 0, result.output
    assert said[0] == GONE if asked else f"Hint: {GONE}." in said
    model = "gigaam-v4" if asked else "./whisper"
    assert f"TAPEBACK_STT_MODEL={model}" in user_config.read_text().splitlines()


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
