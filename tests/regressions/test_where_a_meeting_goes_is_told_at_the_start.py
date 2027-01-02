"""Regression: a stop from the tray or another terminal sent a meeting where its start would not.

Masking, the LLM and the speech backend can be set in one terminal's environment. A recording begun
there and stopped elsewhere went by the other one's: words to be masked went out as they were, and
what was meant for a model on this machine went to a company.
"""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback import _session
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.fake_openai import reply, stt_endpoint
from tests.fixtures import mock_whisper_by_channel

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
SESSION = "2026-10-06_10-30-00"
SAID = "Write to ann@example.com about it, Zoltan."


@pytest.fixture
def an_endpoint_here(monkeypatch, llm_endpoint):
    """What the terminal of the stop is set to: a server of its own, and nothing masked."""
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen3.5-4b")
    return llm_endpoint


@pytest.fixture(params=["the stop", "a later command"])
def stop(request, runner, vault_env, monkeypatch):
    """`tapeback stop` in another terminal, or `tapeback process` there after a stop that made no
    note; returns what it said."""
    monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    heard = mock_whisper_by_channel([(0.0, 2.0, SAID)], [(2.0, 4.0, "The offer is ready.")])

    def run() -> str:
        command = ["stop"]
        if request.param == "a later command":
            command = ["process", str(_session.directory(Recorder().stop()))]
        with patch("tapeback._whisper.WhisperModel", return_value=heard):
            result = runner.invoke(cli, command)
        assert result.exit_code == 0, result.output + repr(result.exception)
        assert SAID in (vault_env / "meetings" / f"{SESSION}.md").read_text()
        return result.stderr

    return run


def test_what_was_to_be_masked_is_masked(recording_started, an_endpoint_here, stop):
    recording_started(SESSION, mask_pii=True, mask_terms="offer")

    stop()

    (request,) = an_endpoint_here.requests
    assert b"about it" in request.body
    assert b"ann@example.com" not in request.raw
    assert b"offer" not in request.raw


def test_the_name_the_stop_would_have_masked_is_masked(
    recording_started, an_endpoint_here, stop, monkeypatch
):
    """The note goes by the names of the start, and the stop's own was left in the clear."""
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Zoltan")
    recording_started(SESSION)

    stop()

    (request,) = an_endpoint_here.requests
    assert b"about it" in request.body
    assert b"Zoltan" not in request.raw


def test_a_meeting_for_the_model_on_this_machine_stays_on_it(
    recording_started, an_endpoint_here, fake_llama_server, stop
):
    """Its server and model are named where the recording starts, and nowhere else."""
    own = {"llm_local_server": str(fake_llama_server.binary)}
    own["llm_local_model"] = str(fake_llama_server.model)
    recording_started(SESSION, llm_provider="local", **own)

    said = stop()

    assert an_endpoint_here.requests == []
    assert "about it" in str(fake_llama_server.requests())
    told = "As told where the recording started: a summary made on this machine."
    assert told in said.splitlines()
    (run,) = (Path(os.environ["XDG_DATA_HOME"]) / "tapeback" / "runs").iterdir()
    assert told in json.loads(run.read_text())["events"]


@pytest.mark.parametrize(
    ("told", "settings"),
    [({}, ""), ({"mask_pii": True}, ", with the settings the recording started with")],
    ids=["nothing", "masking"],
)
def test_the_command_in_the_note_makes_no_summary_by_other_settings(  # noqa: PLR0913 -- fixtures
    recording_started, an_endpoint_here, stop, vault_env, monkeypatch, told, settings
):
    """Run with the stop's, it would send what the start held back."""
    monkeypatch.setenv("TAPEBACK_DIARIZE", "true")
    monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "pyannote")  # which lacks its token here
    recording_started(SESSION, **told)

    stop()

    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert (
        f"{SESSION}.wav --model large-v3-turbo --no-summarize` in the vault{settings}. Its summary "
        "is for `tapeback summarize`, where your settings for that hold.\n\n---\n"
    ) in note
    (request,) = an_endpoint_here.requests
    assert b"To try again" not in request.body


@pytest.mark.parametrize(
    ("here", "there", "holds"),
    [
        ("", {}, True),
        ("TAPEBACK_LLM_TIMEOUT=60\n", {}, True),
        ("TAPEBACK_MASK_TERMS=offer\n", {}, False),
        ("TAPEBACK_LLM_BASE_URL={url}\n", {}, False),
        ("", {"mask_terms": "offer"}, False),
        ("TAPEBACK_YOUR_NAME=Zoltan\n", {}, False),
    ],
    ids=[
        "nothing",
        "what matters to nobody",
        "a word to mask",
        "the address",
        "a word there",
        "my name, which is masked",
    ],
)
def test_the_command_in_the_note_counts_on_the_user_s_own_file_alone(  # noqa: PLR0913 -- fixtures
    runner,
    vault_env,
    real_env_files,
    recording_started,
    monkeypatch,
    llm_endpoint,
    here,
    there,
    holds,
):
    """It is run in the vault, where the .env of this folder is not read, nor that of the folder
    the recording started in."""
    user_config, this_folder = real_env_files
    address = "https://another.example/v1" if "{url}" in here else llm_endpoint.url
    user_config.write_text(
        "TAPEBACK_LLM_PROVIDER=openai_compatible\nTAPEBACK_LLM_MODEL=qwen\n"
        f"TAPEBACK_LLM_BASE_URL={address}\nTAPEBACK_MASK_PII=true\n"
    )
    (this_folder / ".env").write_text(here.format(url=llm_endpoint.url))
    monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "pyannote")  # which lacks its token here
    recording_started(SESSION, **there)
    heard = mock_whisper_by_channel([(0.0, 2.0, SAID)], [(2.0, 4.0, "The offer is ready.")])

    with patch("tapeback._whisper.WhisperModel", return_value=heard):
        result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert len(llm_endpoint.requests) == 1
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    command = f"{SESSION}.wav --model large-v3-turbo"
    whole, without = f"{command}` in the vault", f"{command} --no-summarize` in the vault"
    assert (whole in note, without in note) == (holds, not holds)


def test_a_stop_set_to_a_server_on_this_machine_keeps_the_meeting_on_it(
    recording_started, an_endpoint_here, stop
):
    far = {"llm_provider": "openai_compatible", "llm_base_url": "https://mine.example/v1"}
    recording_started(SESSION, llm_model="bigger", **far)

    stop()

    (request,) = an_endpoint_here.requests
    assert b"about it" in request.body


def test_a_meeting_for_your_own_server_goes_to_it_without_a_company_s_key(
    recording_started, llm_endpoint, stop, monkeypatch
):
    """The key set where the recording is stopped is for the company that terminal would use."""
    monkeypatch.setenv("TAPEBACK_LLM_API_KEY", "a-company-s-key")
    own = {"llm_provider": "openai_compatible", "llm_base_url": llm_endpoint.url}
    recording_started(SESSION, llm_model="qwen3.5-4b", **own)

    with patch("anthropic.Anthropic") as company:
        stop()

    company.assert_not_called()
    (request,) = llm_endpoint.requests
    assert b"about it" in request.body
    assert b"a-company-s-key" not in request.raw


@pytest.mark.parametrize("stopped", ["in the same terminal", "elsewhere"])
@pytest.mark.parametrize(
    "refused",
    [
        ("http://ann:a-key@{}", "carries credentials; put the key in TAPEBACK_LLM_API_KEY."),
        (
            "http://{}?token=a-key",
            "has a query, so no request would reach the API; put a key in TAPEBACK_LLM_API_KEY.",
        ),
    ],
    ids=["a login", "a query"],
)
def test_a_key_in_the_address_of_your_api_is_not_written_into_the_session(
    recording_started, llm_endpoint, stop, monkeypatch, stopped, refused
):
    """It is no place for one, and the summary is refused wherever the recording is stopped."""
    with_a_key, why = refused
    address = with_a_key.format(llm_endpoint.url.removeprefix("http://"))
    own = {"llm_provider": "openai_compatible", "llm_base_url": address, "llm_model": "qwen3.5-4b"}
    recording_started(SESSION, **own)
    session = Recorder().session_file.read_text()
    if stopped == "in the same terminal":
        for name, value in own.items():
            monkeypatch.setenv(f"TAPEBACK_{name.upper()}", value)

    said = stop()

    assert llm_endpoint.url.removeprefix("http://") in session
    assert "a-key" not in session
    assert llm_endpoint.requests == []
    said_why = f"Warning: Summarization failed: TAPEBACK_LLM_BASE_URL for 127.0.0.1 {why}"
    assert said_why in said.splitlines()


def test_the_sound_of_a_meeting_transcribed_here_is_not_uploaded(
    recording_started, stop, monkeypatch
):
    with stt_endpoint(monkeypatch, []) as uploads:
        recording_started(SESSION, stt_backend="local", stt_model="tiny", summarize=False)

        said = stop()

    assert uploads == []
    assert "Remote STT enabled" not in said


@pytest.mark.parametrize("later", [False, True], ids=["the stop", "a later command"])
def test_speech_for_openai_still_finds_the_key_the_stop_gives_as_the_llm_s(
    recording_started, runner, vault_env, monkeypatch, later
):
    """TAPEBACK_LLM_API_KEY serves for both. Here the summary was to be made on this machine."""
    monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    with stt_endpoint(monkeypatch, [reply("The offer."), reply("About it.")]) as uploads:
        monkeypatch.delenv("TAPEBACK_STT_API_KEY")
        here = {"llm_provider": "local", "llm_local_server": "/nowhere/llama-server"}
        recording_started(SESSION, stt_backend="openai", **here)
        monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai")
        monkeypatch.setenv("TAPEBACK_LLM_API_KEY", "sk-of-the-stop")
        kept = str(_session.directory(Recorder().stop())) if later else None
        result = runner.invoke(cli, ["process", kept] if kept else ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    notice = "Remote STT enabled: meeting audio will be uploaded to openai."
    assert notice in result.output.splitlines()
    assert len(uploads) == 2


def test_status_shows_what_a_stop_in_this_terminal_goes_by(
    recording_started, an_endpoint_here, runner, monkeypatch
):
    another = {"llm_provider": "openai_compatible", "llm_model": "bigger"}
    recording_started(SESSION, llm_base_url="http://127.0.0.2:9/v1", **another)
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")

    lines = runner.invoke(cli, ["status"]).output.splitlines()

    told = "transcription on this machine, a summary by your own API, without its key"
    assert f"As told where the recording started: {told}." in lines
    assert "STT backend: local" in lines
    assert "LLM: openai_compatible at 127.0.0.2:9, model bigger" in lines
