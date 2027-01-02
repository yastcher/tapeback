"""A summary, and a transcription in the cloud, need packages that the base one does not bring. Who
lacks one hears of it before a call, by the names of both ways to install it."""

import sys

import pytest

from tapeback.cli import cli
from tests.fixtures import SAMPLE_MD

FOR_SUMMARIES = "summaries need their package: tapeback-llm, or tapeback[llm] with pip or uv"
FOR_THE_CLOUD = (
    "transcription in the cloud needs its package: tapeback-llm, or tapeback[stt] with pip or uv"
)
PROVIDERS = {
    "anthropic": "anthropic",
    "gemini": "openai",
    "openai_compatible": "openai",
    "local": "openai",
}


@pytest.fixture(autouse=True)
def _an_endpoint_that_is_not_asked(vault_env, monkeypatch):
    monkeypatch.setenv("TAPEBACK_LLM_API_KEY", "fake-key")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen")


def not_installed(monkeypatch, package: str) -> None:
    monkeypatch.setitem(sys.modules, package, None)  # as Python itself marks one


@pytest.mark.usefixtures("real_env_files")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("command", ["setup", "status"])
def test_a_missing_package_for_summaries_is_named(runner, monkeypatch, provider, command):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", provider)
    complete = runner.invoke(cli, [command])
    not_installed(monkeypatch, PROVIDERS[provider])

    lacking = runner.invoke(cli, [command])

    assert (complete.exit_code, lacking.exit_code) == (0, 0), lacking.output
    assert FOR_SUMMARIES not in complete.output
    assert FOR_SUMMARIES in lacking.output


@pytest.mark.usefixtures("real_env_files")
def test_without_a_summary_nothing_is_missing(runner, monkeypatch):
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")
    not_installed(monkeypatch, "anthropic")

    result = runner.invoke(cli, ["setup"])

    assert result.exit_code == 0, result.output
    assert "Hint:" not in result.output


@pytest.mark.parametrize("provider", ["anthropic", "gemini", "openai_compatible"])
def test_a_summary_that_cannot_be_made_names_it_too(runner, tmp_path, monkeypatch, provider):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", provider)
    not_installed(monkeypatch, PROVIDERS[provider])
    note = tmp_path / "note.md"
    note.write_text(SAMPLE_MD)

    result = runner.invoke(cli, ["summarize", str(note)])

    assert result.exit_code == 1
    assert FOR_SUMMARIES in result.output.splitlines()[-1]


def test_a_transcription_in_the_cloud_is_refused_before_it_begins(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
    monkeypatch.setenv("TAPEBACK_STT_API_KEY", "fake-key")
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF")
    not_installed(monkeypatch, "openai")

    result = runner.invoke(cli, ["process", str(audio)])

    assert (result.exit_code, result.output) == (1, f"Error: {FOR_THE_CLOUD}\n")
    assert list(vault_env.iterdir()) == []
