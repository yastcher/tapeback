"""`tapeback setup` does as it was told, whatever the environment says and wherever it is run. The
questions and the file it writes: tests/test_setup.py."""

import pytest

from tapeback.cli import cli
from tests.fake_hub import hub


@pytest.fixture
def downloads(nemotron, tmp_path, monkeypatch):
    """A first run, with nothing in the cache. Gives the files that came from the Hub."""
    calls = hub(monkeypatch, tmp_path / "hub" / "model.gguf", cached=False)
    return lambda: [file for _, file, _, cache_only in calls if not cache_only]


@pytest.mark.parametrize("at_the_prompt", [True, False], ids=["asked", "an option"])
@pytest.mark.parametrize("folder", ["./my-whisper", "models/ct2"])
def test_a_folder_is_written_by_its_full_path(
    runner, real_env_files, downloads, monkeypatch, at_the_prompt, folder
):
    """A tray started at login runs in another directory, and refused to start."""
    user_config, here = real_env_files
    (here / folder).mkdir(parents=True)
    (here / folder / "model.bin").touch()
    monkeypatch.setattr("tapeback.cli_setup._stdin_is_terminal", lambda: at_the_prompt)

    options = [] if at_the_prompt else ["--model", folder]
    result = runner.invoke(cli, ["setup", *options], input=f"{folder}\n\n\n")

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == f"TAPEBACK_STT_MODEL={here / folder}\n"
    (here / "elsewhere").mkdir()
    monkeypatch.chdir(here / "elsewhere")
    assert f"STT model: {here / folder}" in runner.invoke(cli, ["status"]).output
    assert downloads() == []


def test_a_models_name_is_no_folder(runner, real_env_files, downloads):
    user_config, here = real_env_files
    (here / "gigaam-v4").mkdir()

    result = runner.invoke(cli, ["setup", "--model", "gigaam-v4"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_STT_MODEL=gigaam-v4\n"


def test_the_model_asked_for_is_the_one_downloaded(runner, real_env_files, downloads, monkeypatch):
    """The environment names another for now, which would be 1.6 GB nobody asked for."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "large-v3-turbo")

    result = runner.invoke(cli, ["setup", "--model", "parakeet-ultra"])

    assert result.exit_code == 0, result.output
    assert downloads() == ["parakeet-ultra-Q8_0.gguf"]
