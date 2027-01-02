"""Regression: Ctrl+C did not stop a recording that goes to OpenAI in pieces.

All that were left were still sent, after the person had stopped it, and then the note had no word,
though some had come back (ADR-022).
"""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

from tapeback import _stt_openai, const
from tapeback._stt_caps import OpenAITranscriptionError
from tapeback._stt_openai import OpenAITranscriber
from tapeback.cli import cli
from tapeback.settings import Settings
from tests.calls import LOUD, SESSION, lines, note
from tests.fake_engine.tones import record
from tests.fake_openai import reply, stt_endpoint
from tests.fake_parecord import WAIT_SECONDS
from tests.fixtures import create_mono_wav

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
# Ten seconds of sound in each piece, where a real one holds ten minutes.
IN_PIECES = (
    "from tapeback import const; const.OPENAI_GPT_TRANSCRIBE_TARGET_UPLOAD_SECONDS = 10.0; "
    "from tapeback.cli import cli; cli()"
)
PLAIN = ["--name", SESSION, "--no-diarize", "--no-summarize"]


@pytest.fixture
def long_call(tmp_path, monkeypatch):
    """Four pieces on either side, in English, one after the other."""
    monkeypatch.setenv("TAPEBACK_LANGUAGE", "en")
    monkeypatch.setenv("TAPEBACK_STT_CONCURRENCY", "1")
    return record(
        tmp_path / "call.wav",
        40.0,
        [(0.0, 40.0, "Me", LOUD)],
        [(0.0, 40.0, "Ann", LOUD)],
    )


def test_no_other_piece_is_sent_and_the_note_has_those_that_came_back(
    vault_env, long_call, monkeypatch
):
    """The one on its way is not waited for either, by the end of the process included."""
    on_its_way, over, answered = threading.Event(), threading.Event(), threading.Event()

    def never_in_time() -> dict:
        on_its_way.set()
        over.wait(WAIT_SECONDS)
        answered.set()
        return {}

    replies = [reply("The report is ready."), (200, never_in_time)]
    with stt_endpoint(monkeypatch, replies) as calls:
        command = [sys.executable, "-c", IN_PIECES, "process", str(long_call), *PLAIN]
        with subprocess.Popen(
            command, cwd=vault_env, start_new_session=True, stderr=subprocess.PIPE, text=True
        ) as run:
            assert on_its_way.wait(WAIT_SECONDS)
            os.killpg(run.pid, signal.SIGINT)
            assert run.stderr is not None
            said = run.stderr.read()
        sent, waited_for = len(calls), answered.is_set()
        over.set()

    assert run.returncode == 0, said
    assert not waited_for
    assert sent == 2
    assert lines(vault_env) == ["[00:00:00] **Other:** The report is ready."]
    assert "\npartial: true\n" in note(vault_env)


@pytest.mark.parametrize("status", [200, 503], ids=["it comes back", "it fails"])
def test_nothing_follows_the_piece_that_was_on_its_way(
    runner, vault_env, long_call, monkeypatch, capfd, status
):
    """The process may live on: the note is still written, and the tray stays."""
    monkeypatch.setattr(const, "OPENAI_GPT_TRANSCRIBE_TARGET_UPLOAD_SECONDS", 10.0)
    monkeypatch.setenv("TAPEBACK_STT_RETRY_BASE_DELAY", "0.01")
    over = threading.Event()

    def ctrl_c() -> dict:
        os.kill(os.getpid(), signal.SIGINT)
        over.wait(WAIT_SECONDS)
        return {"text": "Too late."}

    made, encode = [], _stt_openai._encode_mp3
    monkeypatch.setattr(
        _stt_openai,
        "_encode_mp3",
        lambda *piece, **how: made.append(piece) or encode(*piece, **how),
    )
    replies = [reply("The report is ready."), (status, ctrl_c), reply("One."), reply("Two.")]
    with stt_endpoint(monkeypatch, replies) as calls:
        result = runner.invoke(cli, ["process", str(long_call), *PLAIN])
        uploads = [thread for thread in threading.enumerate() if thread.name == "stt-upload"]
        over.set()
        for upload in uploads:
            upload.join(WAIT_SECONDS)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == ["[00:00:00] **Other:** The report is ready."]
    assert len(uploads) == 1
    assert (len(made), len(calls)) == (2, 2)
    assert "OpenAI STT" not in capfd.readouterr().err


def test_so_it_is_with_a_model_that_tells_the_speakers_apart(
    runner, vault_env, long_call, monkeypatch
):
    """Its pieces go one after the other, each with the speakers of those before it."""
    monkeypatch.setattr(const, "OPENAI_DIARIZE_TARGET_UPLOAD_SECONDS", 10.0)
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gpt-4o-transcribe-diarize")
    turn = {"start": 0.0, "end": 9.0, "text": "The report is ready.", "speaker": "A"}
    said = {"duration": 10.0, "language": "english", "segments": [turn], "text": turn["text"]}

    def ctrl_c() -> dict:
        os.kill(os.getpid(), signal.SIGINT)
        return said

    with stt_endpoint(monkeypatch, [(200, said), (200, ctrl_c)]) as calls:
        result = runner.invoke(cli, ["process", str(long_call), *PLAIN[:2], "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert len(calls) == 2
    assert lines(vault_env) == ["[00:00:00] **Speaker 1:** The report is ready."]
    assert "\npartial: true\n" in note(vault_env)


def test_a_piece_of_the_live_note_is_not_sent_again_after_the_stop(
    tmp_path, tmp_vault, monkeypatch
):
    """It failed, and another try was due half a minute later."""
    create_mono_wav(tmp_path / "piece.wav", sample_rate=16000)
    models = []

    def over() -> dict:
        models[0].give_up()
        return {"error": "busy"}

    with stt_endpoint(monkeypatch, [(503, over), reply("Again.")]) as calls:
        models.append(OpenAITranscriber(Settings(vault_path=tmp_vault, stt_retry_base_delay=30.0)))
        began = time.monotonic()
        with pytest.raises(OpenAITranscriptionError):
            models[0].transcribe(tmp_path / "piece.wav")
        took = time.monotonic() - began

    assert len(calls) == 1
    assert took < 15


def test_a_piece_that_fails_is_told_of_at_once(runner, vault_env, long_call, monkeypatch):
    """The others were sent first."""
    monkeypatch.setattr(const, "OPENAI_GPT_TRANSCRIBE_TARGET_UPLOAD_SECONDS", 10.0)
    refusal = (401, {"error": {"message": "no", "type": "x", "code": "invalid_api_key"}})

    with stt_endpoint(monkeypatch, [refusal]) as calls:
        result = runner.invoke(cli, ["process", str(long_call), *PLAIN])

    assert result.exit_code == 1
    assert "HTTP 401" in result.output.splitlines()[-1]
    assert len(calls) == 1
