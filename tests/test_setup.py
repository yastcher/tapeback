"""`tapeback setup`: diarization and the summary switched on and off in the user's file.

The file is real (`real_env_files`): what setup writes, keeps and reports is read back
from disk. Only the terminal is faked, where a test needs a person to answer.
"""

import stat
from unittest.mock import call, patch

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from tapeback import cli_setup
from tapeback.cli import cli
from tests import fake_pyannote
from tests.fake_hub import hub, no_such_file, whisper_in_cache


def _lines(result) -> list[str]:
    return result.output.splitlines()


@pytest.fixture
def at_a_terminal(monkeypatch):
    monkeypatch.setattr(cli_setup, "_stdin_is_terminal", lambda: True)


def test_a_flag_writes_the_user_file_and_keeps_the_rest_of_it(runner, real_env_files):
    user_config, _ = real_env_files
    original = '# mine\nTAPEBACK_HF_TOKEN="hf_fake"\n\nexport TAPEBACK_LANGUAGE=ru\n'
    user_config.write_text(original)
    user_config.chmod(0o640)

    result = runner.invoke(cli, ["setup", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == original + "TAPEBACK_DIARIZE=false\n"
    assert stat.S_IMODE(user_config.stat().st_mode) == 0o640
    assert _lines(result)[:4] == [
        f"Wrote TAPEBACK_DIARIZE=false to {user_config}",
        "Speech model: Whisper large-v3-turbo (default)",
        f"Diarization: off ({user_config})",
        "Summary: on (default)",
    ]


def test_a_value_the_file_already_holds_is_not_written_again(runner, real_env_files):
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_DIARIZE=false\n")
    inode = user_config.stat().st_ino

    result = runner.invoke(cli, ["setup", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert user_config.stat().st_ino == inode
    assert _lines(result)[1] == f"Diarization: off ({user_config})"


@pytest.mark.parametrize("where", ["environment", "./.env"])
def test_the_report_names_what_overrides_the_user_file(runner, real_env_files, monkeypatch, where):
    user_config, working_dir = real_env_files
    if where == "environment":
        monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")
    else:
        (working_dir / ".env").write_text("TAPEBACK_SUMMARIZE=false\n")

    result = runner.invoke(cli, ["setup", "--summarize"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_SUMMARIZE=true\n"
    assert f"Summary: off ({where}, overriding {user_config})" in _lines(result)


def test_without_a_terminal_setup_only_reports(runner, real_env_files):
    user_config, _ = real_env_files

    result = runner.invoke(cli, ["setup"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == ""
    assert _lines(result)[:3] == [
        "Speech model: Whisper large-v3-turbo (default)",
        "Diarization: on (default)",
        "Summary: on (default)",
    ]


@pytest.mark.usefixtures("at_a_terminal", "nemotron")
@pytest.mark.default_model
def test_in_a_terminal_setup_asks_and_writes_only_a_changed_answer(runner, real_env_files):
    user_config, _ = real_env_files

    # Diarization off; the other questions answered with their defaults.
    result = runner.invoke(cli, ["setup"], input="\nn\n\n")

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_DIARIZE=false\n"
    assert _lines(result)[:8] == [
        "Speech model. Minutes to transcribe an hour of a call on a laptop,",
        "with a graphics card / on the processor alone:",
        "  1  GigaAM v4       Russian and English                2 /  5",
        "  2  Parakeet Ultra  23 more European languages         2 /  7",
        "  3  Whisper turbo   100 languages, takes a glossary    5 / 40",
        "Which one? [1]: ",
        "Diarize speakers? [Y/n]: n",
        "Summarize meetings with an LLM? [Y/n]: ",
    ]


@pytest.mark.usefixtures("at_a_terminal")
def test_nothing_is_asked_of_what_the_cloud_model_decides(runner, real_env_files):
    user_config, _ = real_env_files
    user_config.write_text(
        "TAPEBACK_STT_BACKEND=openai\nTAPEBACK_STT_MODEL=gpt-4o-transcribe-diarize\n"
    )

    result = runner.invoke(cli, ["setup"], input="\n")

    assert result.exit_code == 0, result.output
    assert _lines(result)[:3] == [
        "Summarize meetings with an LLM? [Y/n]: ",
        f"Speech model: gpt-4o-transcribe-diarize ({user_config})",
        "Diarization: speakers come from the STT model gpt-4o-transcribe-diarize",
    ]


GIGAAM_FILE = "gigaam-v4-e2e-rnnt-Q8_0.gguf"
PARAKEET_FILE = "parakeet-ultra-Q8_0.gguf"
GIGAAM = "TAPEBACK_STT_MODEL=gigaam-v4\n"
PARAKEET = "TAPEBACK_STT_MODEL=parakeet-ultra\n"
WHISPER = "TAPEBACK_STT_MODEL=large-v3-turbo\n"
WRONG_NAME = "TAPEBACK_STT_MODEL=gigaam\n"
GERMAN = "TAPEBACK_LANGUAGE=de\n"
NO_GERMAN = "GigaAM v4 knows Russian and English, not TAPEBACK_LANGUAGE=de; "


@pytest.fixture
def downloads(nemotron, tmp_path, monkeypatch):
    """A first run, with nothing in the cache. Gives the files that came from the Hub."""
    calls = hub(monkeypatch, tmp_path / "hub" / "model.gguf", cached=False)
    return lambda: [file for _, file, _, cache_only in calls if not cache_only]


@pytest.mark.default_model
@pytest.mark.usefixtures("at_a_terminal")
@pytest.mark.parametrize(
    ("before", "dialog", "after"),
    [
        ("", "Which one? [1]: ", ("", GIGAAM_FILE)),
        ("", "Which one? [1]: 2", (PARAKEET, PARAKEET_FILE)),
        ("", "Which one? [1]: parakeet-ultra", (PARAKEET, PARAKEET_FILE)),
        (GERMAN, "Which one? [2]: ", ("", PARAKEET_FILE)),
    ],
    ids=["Enter", "a number", "a name", "Enter, German"],
)
def test_the_model_is_downloaded_while_somebody_is_there(
    runner, real_env_files, downloads, before, dialog, after
):
    user_config, _ = real_env_files
    user_config.write_text(before)

    result = runner.invoke(cli, ["setup"], input=f"{dialog.split(': ')[1]}\n\n\n")

    assert result.exit_code == 0, result.output
    assert dialog in _lines(result)
    written, file = after
    assert user_config.read_text() == before + written
    assert downloads() == [file]


@pytest.mark.default_model
@pytest.mark.usefixtures("at_a_terminal")
def test_an_answer_that_is_no_model_for_this_language_is_asked_again(
    runner, real_env_files, downloads
):
    user_config, _ = real_env_files
    user_config.write_text(GERMAN)

    result = runner.invoke(cli, ["setup"], input="1\n~/no-whisper\n4\n2\n\n\n")

    assert result.exit_code == 0, result.output
    said = _lines(result)
    assert said[5:10] == [
        "Which one? [2]: 1",
        "Error: GigaAM v4 knows Russian and English, not TAPEBACK_LANGUAGE=de; take "
        "parakeet-ultra or large-v3-turbo in `tapeback setup`",
        "Which one? [2]: ~/no-whisper",
        "Error: TAPEBACK_STT_MODEL names a folder that is not there: ~/no-whisper",
        "Which one? [2]: 4",
    ]
    assert said[10].startswith(
        "Error: 4 is no speech model tapeback knows; TAPEBACK_STT_MODEL takes "
    )
    assert said[11] == "Which one? [2]: 2"
    assert user_config.read_text() == GERMAN


@pytest.mark.default_model
@pytest.mark.usefixtures("at_a_terminal", "downloads")
@pytest.mark.parametrize(
    ("before", "why", "dialog", "after"),
    [
        (GIGAAM + GERMAN, NO_GERMAN, "Which one? [2]: ", PARAKEET + GERMAN),
        (GIGAAM + GERMAN, NO_GERMAN, "Which one? [2]: 3", WHISPER + GERMAN),
        (WRONG_NAME, "gigaam is no speech model tapeback knows; ", "Which one? [1]: ", GIGAAM),
    ],
    ids=["Enter", "Whisper", "no model"],
)
def test_a_model_the_settings_refuse_is_mended_here(  # noqa: PLR0913 -- a table of dialogs
    runner, real_env_files, tmp_path, before, why, dialog, after
):
    """Every other command refuses to run and sends the person here."""
    user_config, _ = real_env_files
    user_config.write_text(before)

    refused = runner.invoke(cli, ["status"])
    with patch("tapeback._whisper.download_model", return_value=str(tmp_path)):
        result = runner.invoke(cli, ["setup"], input=f"{dialog.split(': ')[1]}\n\n\n")

    assert refused.exit_code == 1
    assert refused.output.startswith(f"Error: {why}")
    assert result.exit_code == 0, result.output
    assert _lines(result)[0].startswith(why)
    assert dialog in _lines(result)
    assert user_config.read_text() == after


@pytest.mark.usefixtures("at_a_terminal")
def test_another_refusal_is_not_for_setup_to_mend(runner, real_env_files, downloads):
    user_config, _ = real_env_files
    user_config.write_text(f"TAPEBACK_STT_MODEL=gigaam-v4\n{GERMAN}TAPEBACK_TIMEZONE=Moon\n")

    result = runner.invoke(cli, ["setup"], input="\n\n\n")

    assert result.exit_code == 1
    assert "unknown time zone 'Moon'" in result.output
    assert "Which one?" not in result.output


@pytest.mark.usefixtures("at_a_terminal")
def test_a_whisper_of_another_size_stays_with_enter(
    runner, real_env_files, tmp_path, monkeypatch, downloads
):
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_STT_MODEL=tiny\n")
    whisper_in_cache(monkeypatch, tmp_path / "cache", "model.bin")

    result = runner.invoke(cli, ["setup"], input="\n\n\n")

    assert result.exit_code == 0, result.output
    assert "Which one? [tiny]: " in _lines(result)
    assert f"Speech model: Whisper tiny ({user_config})" in _lines(result)
    assert user_config.read_text() == "TAPEBACK_STT_MODEL=tiny\n"
    assert "Downloading" not in result.output


@pytest.mark.default_model
@pytest.mark.usefixtures("at_a_terminal")
def test_whisper_is_downloaded_too(runner, real_env_files, downloads):
    user_config, _ = real_env_files
    answers = [LocalEntryNotFoundError("not in the cache"), "the folder"]

    with patch("tapeback._whisper.download_model", side_effect=answers) as whisper:
        result = runner.invoke(cli, ["setup"], input="3\n\n\n")

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_STT_MODEL=large-v3-turbo\n"
    assert _lines(result)[-1] == "Downloading the speech model large-v3-turbo, once..."
    assert whisper.call_args == call("large-v3-turbo")
    assert downloads() == []


def test_a_script_names_the_model(runner, real_env_files, downloads):
    """The pair in the file is refused by itself, and the option mends it."""
    user_config, _ = real_env_files
    user_config.write_text(f"{GERMAN}TAPEBACK_STT_MODEL=gigaam-v4\n")

    result = runner.invoke(cli, ["setup", "--model", "parakeet-ultra"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == GERMAN + PARAKEET
    assert _lines(result)[:2] == [
        f"Wrote TAPEBACK_STT_MODEL=parakeet-ultra to {user_config}",
        f"Speech model: Parakeet Ultra, for 25 European languages ({user_config})",
    ]
    assert downloads() == [PARAKEET_FILE]


def test_a_folder_in_the_home_directory_is_a_model_already_here(
    runner, real_env_files, tmp_path, monkeypatch, downloads
):
    user_config, _ = real_env_files
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "my-whisper").mkdir()
    (tmp_path / "my-whisper" / "model.bin").touch()

    result = runner.invoke(cli, ["setup", "--model", "~/my-whisper"])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == "TAPEBACK_STT_MODEL=~/my-whisper\n"
    assert f"Speech model: {tmp_path}/my-whisper ({user_config})" in _lines(result)
    assert "Downloading" not in result.output


OF_THE_HUB = pytest.mark.parametrize("at_the_prompt", [True, False], ids=["asked", "an option"])


@OF_THE_HUB
def test_a_repository_without_whispers_weights_is_refused_at_once(
    runner, real_env_files, tmp_path, monkeypatch, at_the_prompt
):
    """OpenAI's own repositories hold Whisper in another format. It used to be found out after the
    call, when nothing could be transcribed."""
    user_config, _ = real_env_files
    monkeypatch.setattr(cli_setup, "_stdin_is_terminal", lambda: at_the_prompt)
    hub(monkeypatch, tmp_path, cached=False, down=no_such_file())
    model = "openai/whisper-large-v3"

    if at_the_prompt:
        result = runner.invoke(cli, ["setup"], input=f"{model}\n")
    else:
        result = runner.invoke(cli, ["setup", "--model", model])

    assert result.exit_code == 1
    assert (
        "Error: huggingface.co has no model.bin in openai/whisper-large-v3: Whisper has to be "
        "converted to CTranslate2, as Systran/faster-whisper-large-v3 is"
    ) in _lines(result)
    assert user_config.read_text() == ""


@OF_THE_HUB
def test_a_repository_with_whispers_weights_is_taken(
    runner, real_env_files, tmp_path, monkeypatch, at_the_prompt
):
    user_config, _ = real_env_files
    monkeypatch.setattr(cli_setup, "_stdin_is_terminal", lambda: at_the_prompt)
    hub(monkeypatch, tmp_path, cached=False)
    model = "Systran/faster-whisper-large-v3"

    with patch("tapeback._whisper.download_model", return_value=str(tmp_path)):
        if at_the_prompt:
            result = runner.invoke(cli, ["setup"], input=f"{model}\n\n\n")
        else:
            result = runner.invoke(cli, ["setup", "--model", model])

    assert result.exit_code == 0, result.output
    assert user_config.read_text() == f"TAPEBACK_STT_MODEL={model}\n"


def test_a_model_that_is_none_is_not_written(runner, real_env_files, downloads):
    user_config, _ = real_env_files

    result = runner.invoke(cli, ["setup", "--model", "gigaam"])

    assert result.exit_code == 1
    assert result.output.startswith("Error: gigaam is no speech model tapeback knows; ")
    assert user_config.read_text() == ""
    assert downloads() == []


def test_the_old_name_of_the_setting_is_where_the_model_comes_from(runner, real_env_files):
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_WHISPER_MODEL=medium\n")

    with pytest.warns(FutureWarning, match="TAPEBACK_WHISPER_MODEL is deprecated"):
        result = runner.invoke(cli, ["setup"])

    assert _lines(result)[0] == f"Speech model: Whisper medium ({user_config})"


def test_the_other_switches_download_nothing(runner, real_env_files, downloads):
    result = runner.invoke(cli, ["setup", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert downloads() == []


@pytest.mark.parametrize(
    ("model", "what"),
    [
        ("gigaam-v4", "the speech model"),
        ("tiny", "the speech model tiny"),
        ("Systran/faster-whisper-tiny", "the speech model Systran/faster-whisper-tiny"),
    ],
)
def test_without_a_network_the_choice_stays_and_the_model_comes_later(
    runner, real_env_files, tmp_path, monkeypatch, model, what
):
    """A Hub that does not answer has not said that a repository holds no Whisper."""
    user_config, _ = real_env_files
    hub(monkeypatch, tmp_path, cached=False, down=ConnectionError("no route"))

    result = runner.invoke(cli, ["setup", "--model", model])

    assert result.exit_code == 1
    assert user_config.read_text() == f"TAPEBACK_STT_MODEL={model}\n"
    why = "ConnectionError" if model == "gigaam-v4" else "LocalEntryNotFoundError"
    assert _lines(result)[-1] == (
        f"Error: {what} could not be downloaded from huggingface.co ({why}); "
        "the next recording will try again"
    )


def test_hints_name_what_is_missing(runner, real_env_files):
    user_config, _ = real_env_files
    user_config.write_text("TAPEBACK_DIARIZE_ENGINE=pyannote\n")

    result = runner.invoke(cli, ["setup", "--diarize", "--summarize"])

    assert result.exit_code == 0, result.output
    assert _lines(result)[-3:] == [
        "Hint: pyannote needs a Hugging Face token in TAPEBACK_HF_TOKEN; "
        "see Speaker diarization in the README.",
        "Hint: summaries need an LLM key in TAPEBACK_LLM_API_KEY; "
        "see LLM summarization in the README.",
        "Hint: a running tray keeps its old settings until it is restarted.",
    ]


@pytest.mark.parametrize(
    ("in_effect", "hinted"),
    [
        (PARAKEET, True),
        (PARAKEET + GERMAN, False),
        (PARAKEET + "TAPEBACK_SUMMARIZE=false\n", False),
        (GIGAAM, False),
    ],
    ids=["nobody named it", "German", "no summary", "GigaAM tells it"],
)
def test_the_language_of_a_summary_is_asked_for_where_the_model_does_not_tell_it(
    runner, real_env_files, in_effect, hinted
):
    """A small local model wrote it in English then."""
    user_config, _ = real_env_files
    user_config.write_text(in_effect + "TAPEBACK_LLM_API_KEY=sk-fake\n")

    result = runner.invoke(cli, ["setup"])

    hint = (
        "Hint: Parakeet Ultra does not say which language a call was in; name it in "
        "TAPEBACK_LANGUAGE, and the summary will be in it."
    )
    assert result.exit_code == 0, result.output
    assert _lines(result)[3:] == ([hint] if hinted else [])


PYANNOTE = "TAPEBACK_DIARIZE_ENGINE=pyannote\nTAPEBACK_HF_TOKEN=hf_fake\n"


@pytest.mark.parametrize("engine", ["", PYANNOTE])
def test_no_hints_when_nothing_is_missing_or_written(
    runner, real_env_files, tmp_path, monkeypatch, engine
):
    """The engine that comes with tapeback needs no token."""
    user_config, _ = real_env_files
    user_config.write_text(f"{engine}TAPEBACK_LLM_API_KEY=fake-llm-key\n")
    fake_pyannote.package(tmp_path, monkeypatch, installed=True)

    result = runner.invoke(cli, ["setup"])

    assert result.exit_code == 0, result.output
    assert not any(line.startswith("Hint:") for line in _lines(result))


def test_a_missing_pyannote_package_is_named(runner, real_env_files, tmp_path, monkeypatch):
    user_config, _ = real_env_files
    user_config.write_text(f"{PYANNOTE}TAPEBACK_LLM_API_KEY=fake-llm-key\n")
    fake_pyannote.package(tmp_path, monkeypatch, installed=False)

    result = runner.invoke(cli, ["setup"])

    assert result.exit_code == 0, result.output
    assert (
        "Hint: pyannote needs its package: tapeback-diarize, or tapeback[diarize] with pip or uv; "
        "see Speaker diarization in the README."
    ) in _lines(result)
