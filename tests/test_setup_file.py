"""The file `tapeback setup` writes: which one it is, who can read it, and what to do when it cannot
be written."""

import os
import stat

import pytest

from tapeback.cli import cli
from tapeback.settings import Settings


def _lines(result) -> list[str]:
    return result.output.splitlines()


def test_a_single_env_file_is_the_user_file(runner, real_env_files, monkeypatch):
    """Settings may name one file rather than a tuple of them."""
    user_config, _ = real_env_files
    monkeypatch.setitem(Settings.model_config, "env_file", user_config)

    result = runner.invoke(cli, ["setup", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_DIARIZE=false\n"


def test_run_from_the_config_directory_names_the_file_once(runner, real_env_files, monkeypatch):
    """There ./.env is the user file itself, not a second file overriding it."""
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_DIARIZE=false\n")
    monkeypatch.chdir(user_config.parent)

    result = runner.invoke(cli, ["setup"])

    assert result.exit_code == 0, result.output
    assert _lines(result)[0] == "Diarization: off (./.env)"


def test_a_new_user_file_is_private(runner, real_env_files):
    """Even where no ~/.config exists yet."""
    user_config, _ = real_env_files
    user_config.unlink()
    user_config.parent.rmdir()
    user_config.parent.parent.rmdir()

    result = runner.invoke(cli, ["setup", "--no-summarize"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_SUMMARIZE=false\n"
    assert stat.S_IMODE(user_config.stat().st_mode) == 0o600
    assert stat.S_IMODE(user_config.parent.stat().st_mode) == 0o700


def test_a_symlinked_user_file_stays_a_symlink(runner, real_env_files, tmp_path):
    """Dotfile managers link the file; setup writes where the link points."""
    user_config, _ = real_env_files
    kept = tmp_path / "dotfiles" / "tapeback.env"
    kept.parent.mkdir()
    kept.write_text("TAPEBACK_DIARIZE=true\n")
    user_config.unlink()
    user_config.symlink_to(kept)

    result = runner.invoke(cli, ["setup", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert user_config.is_symlink()
    assert kept.read_text() == "TAPEBACK_DIARIZE=false\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_file_setup_cannot_write_gets_the_lines_to_add_by_hand(runner, real_env_files):
    user_config, _ = real_env_files
    user_config.parent.chmod(0o500)
    try:
        result = runner.invoke(cli, ["setup", "--no-diarize", "--no-summarize"])
    finally:
        user_config.parent.chmod(0o700)

    assert result.exit_code == 1
    assert user_config.read_text() == ""
    assert _lines(result)[-2:] == ["TAPEBACK_DIARIZE=false", "TAPEBACK_SUMMARIZE=false"]
