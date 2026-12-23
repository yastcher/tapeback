"""A read or an edit in setup must not wait on a settings FIFO."""

import builtins
import os

import pytest

from tapeback import _user_env
from tapeback.cli import cli


def _replace_with_fifo(pipe, monkeypatch):
    pipe.unlink(missing_ok=True)
    os.mkfifo(pipe)
    open_file = builtins.open

    def open_regular(path, *args, **kwargs):
        # A blocking open would hang the test as well as the CLI.
        if isinstance(path, str | os.PathLike):
            assert os.path.abspath(path) != str(pipe), "setup opened the FIFO"
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_regular)


@pytest.mark.parametrize("options", [[], ["--no-diarize"]], ids=["report", "edit"])
@pytest.mark.parametrize("location", ["user", "working directory"])
def test_setup_rejects_a_named_pipe_before_opening_it(
    runner, real_env_files, monkeypatch, options, location
):
    user_config, cwd = real_env_files
    pipe = user_config if location == "user" else cwd / ".env"
    _replace_with_fifo(pipe, monkeypatch)
    result = runner.invoke(cli, ["setup", *options])

    assert result.exit_code == 1
    shown = str(user_config) if location == "user" else "./.env"
    assert result.output == f"Error: Settings must be a regular file: {shown}\n"
    assert pipe.is_fifo()


def test_write_rechecks_a_target_replaced_since_setup_started(real_env_files, monkeypatch):
    user_config, _ = real_env_files
    _replace_with_fifo(user_config, monkeypatch)

    with pytest.raises(OSError) as error:
        _user_env.write({"TAPEBACK_DIARIZE": "false"})

    assert str(error.value) == f"Settings must be a regular file: {user_config}"
    assert user_config.is_fifo()
