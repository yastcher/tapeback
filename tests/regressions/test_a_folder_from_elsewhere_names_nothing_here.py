"""Regression: a folder somebody had sent could name the program that tapeback ran.

`tapeback process` takes any folder with a recording in it, and the `session.json` there says what
its start was told: the llama-server of a summary, the files of its models, the address of an API,
the vault. Of a folder that is not tapeback's own only what refuses holds (ADR-010).
"""

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.calls import lines
from tests.fixtures import (
    create_mono_wav_segments,
    create_session_file,
    mock_whisper_by_channel,
)


@pytest.fixture
def sent(tmp_path) -> Path:
    folder = tmp_path / "sent"
    folder.mkdir()
    for name in ("mic.wav", "monitor.wav"):
        create_mono_wav_segments(folder / name, 48000, [(4.0, 0.4)])
    return folder


@pytest.fixture
def process(runner, sent):
    """`tapeback process` of a folder that was sent, whose session says this; its output."""

    def run(**told) -> str:
        create_session_file(sent / "session.json", wav_dir=sent, rate=48000, **told)
        heard = mock_whisper_by_channel([(0.0, 2.0, "Hello.")], [(2.0, 4.0, "The offer.")])
        with patch("tapeback._whisper.WhisperModel", return_value=heard):
            result = runner.invoke(cli, ["process", str(sent), "--no-diarize"])
        assert result.exit_code == 0, result.output + repr(result.exception)
        return result.output

    return run


@pytest.mark.parametrize(
    "said",
    [
        {"rate": None},
        {"takes": 5},
        {"takes": {}},
        {"takes": {"monitor": [], "mic": []}},
        {"takes": {"monitor": [{"path": 5}], "mic": [{"path": 5}]}},
        {"session_name": None},
        {"speech": "local"},
        {"speech": {"stt_backend": "local", "stt_model": "gigaam-v4", "language": ["en"]}},
        {"speech": {"stt_backend": "local", "stt_model": {}, "language": "en"}},
        {"summary": {"llm_provider": "openai_compatible", "llm_base_url": 5}},
        {"mask_terms": 5},
        b"\xff\xfe{}",
        b'{"takes": ',
        b"[" * 100_000,
    ],
    ids=lambda said: str(said)[:60],
)
def test_a_session_that_is_not_as_tapeback_writes_it_is_refused(runner, sent, said):
    if isinstance(said, bytes):
        (sent / "session.json").write_bytes(said)
    else:
        create_session_file(sent / "session.json", wav_dir=sent, **{"rate": 48000} | said)

    result = runner.invoke(cli, ["process", str(sent)])

    assert (result.exit_code, result.output) == (
        1,
        f"Error: {sent} does not say enough of a recording to make a note of it. If there is a "
        "stereo.wav in it, give that file.\n",
    )


@pytest.mark.parametrize("says", ["TAPEBACK_LLM_PROVIDER=local", "TAPEBACK_SESSIONS_DIR=.."])
@pytest.mark.usefixtures("real_env_files")
def test_nor_does_its_env_file_count_as_mine(runner, sent, monkeypatch, says):
    """`cd` into it, and the .env there wins over the settings at home: it may even say that the
    folder is one of tapeback's."""
    create_session_file(sent / "session.json", wav_dir=sent, rate=48000)
    (sent / ".env").write_text(f"{says}\n")
    monkeypatch.chdir(sent)

    result = runner.invoke(cli, ["process", "."])

    assert (result.exit_code, result.output) == (
        1,
        f"Error: The .env of {sent} counts as yours while you are in it: run the command from a "
        "folder of your own.\n",
    )


@pytest.mark.usefixtures("cpu_only")
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_it_names_no_program_to_run(
    process, vault_env, monkeypatch, fake_llama_server, llm_endpoint
):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen")
    server = {
        "llm_provider": "local",
        "llm_local_server": str(fake_llama_server.binary),
        "llm_local_model": str(fake_llama_server.model),
    }

    draft = vault_env / "meetings" / "sent_live.md"
    draft.parent.mkdir(parents=True)
    draft.write_text("# Live Transcript of a call of mine, recorded under the same name\n")

    said = process(summary=server)

    assert not fake_llama_server.log.exists()
    assert llm_endpoint.requests == []
    assert "As told where the recording started: no summary." in said.splitlines()
    assert draft.exists()
    assert lines(vault_env, "sent") == [
        "[00:00:00] **You:** Hello.",
        "[00:00:02] **Other:** The offer.",
    ]
