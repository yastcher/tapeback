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
@pytest.mark.parametrize("command", ["setup", "status"])
def test_without_a_summary_nothing_is_missing(runner, monkeypatch, command):
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")
    not_installed(monkeypatch, "anthropic")

    result = runner.invoke(cli, [command])

    assert result.exit_code == 0, result.output
    assert "Hint:" not in result.output
    assert FOR_SUMMARIES not in result.output


@pytest.mark.usefixtures("real_env_files")
@pytest.mark.parametrize("command", ["setup", "status"])
@pytest.mark.parametrize("lacks", ["anthropic", "openai"])
def test_nor_where_another_provider_can_be_asked(runner, monkeypatch, command, lacks):
    """A key for Gemini alone: with `tapeback[stt]` its package is there, and Anthropic's is not."""
    monkeypatch.delenv("TAPEBACK_LLM_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    not_installed(monkeypatch, lacks)

    result = runner.invoke(cli, [command])

    assert result.exit_code == 0, result.output
    assert (FOR_SUMMARIES in result.output) is (lacks == "openai")


def test_the_second_provider_with_a_key_needs_its_package_too(runner, monkeypatch):
    """The first has a key and no package, and nobody can be asked."""
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    not_installed(monkeypatch, "anthropic")
    not_installed(monkeypatch, "openai")

    assert FOR_SUMMARIES in runner.invoke(cli, ["status"]).output


def test_setup_asks_its_questions_where_the_package_of_a_cloud_is_missing(
    runner, real_env_files, monkeypatch
):
    """No answer about a speech model would bring it."""
    monkeypatch.setattr("tapeback.cli_setup._stdin_is_terminal", lambda: True)
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
    monkeypatch.setenv("TAPEBACK_STT_API_KEY", "fake-key")
    not_installed(monkeypatch, "openai")

    result = runner.invoke(cli, ["setup"], input="n\n")

    assert result.exit_code == 0, result.output
    assert real_env_files[0].read_text() == "TAPEBACK_SUMMARIZE=false\n"
    assert f"Hint: {FOR_THE_CLOUD}.\n" in result.output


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
