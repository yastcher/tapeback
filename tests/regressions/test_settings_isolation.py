"""Regression tests for test-suite isolation from the developer's configuration."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from huggingface_hub import constants, hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from tapeback._llm import provider_chain
from tapeback._resume import default_resume_dir
from tapeback._runlog import default_run_log_dir
from tapeback.recorder import Recorder
from tapeback.settings import Settings, get_settings
from tapeback.voice_profiles import profiles_path


def test_settings_ignore_user_env_file():
    """Settings must not read the developer's ~/.config/tapeback/.env during tests.

    Bug: Settings declares env_file=(~/.config/tapeback/.env, .env), so every test
    constructing Settings() inherited the ambient machine configuration. A developer
    with TAPEBACK_CHUNK_LENGTH=2 in their user config got 2 where CI got the default
    7, which silently made assertions on default values machine-dependent.
    The autouse isolate_settings_sources fixture cuts both sources off.
    """
    assert Settings.model_config["env_file"] == ()
    assert Settings().chunk_length == 30
    assert get_settings().stt_model == "large-v3-turbo"


def test_ambient_tapeback_env_vars_are_cleared():
    """Ambient TAPEBACK_* variables must not leak into tests either.

    Two are pinned on purpose so no test touches real hardware: the thermal clamp check
    (which would poll the GPU) and process isolation (which would spawn a worker that
    loads a real model, ignoring the mocks). Everything else must be gone.
    """
    pinned = {"TAPEBACK_THERMAL_CLAMP_CHECK", "TAPEBACK_ISOLATE_TRANSCRIPTION"}
    leaked = {k for k in os.environ if k.startswith("TAPEBACK_")} - pinned
    assert leaked == set()
    assert os.environ["TAPEBACK_THERMAL_CLAMP_CHECK"] == "false"
    assert os.environ["TAPEBACK_ISOLATE_TRANSCRIPTION"] == "false"


def test_provider_api_keys_cannot_reach_a_test():
    """A developer's real ANTHROPIC_API_KEY must not survive into the suite.

    Bug: isolation swept TAPEBACK_* only, but provider keys are read straight from
    their own names (ANTHROPIC_API_KEY, GROQ_API_KEY, ...) in _llm.api_key.
    On a machine with any of them exported, provider_chain returned a live key,
    so one summarizer test with a forgotten mock would have billed the real vendor.
    """
    for env_var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        assert env_var not in os.environ


def test_no_provider_chain_can_be_built_without_an_explicit_key(tmp_path):
    """The end state that matters: nothing to call, so a forgotten mock fails loudly."""
    assert provider_chain(Settings(vault_path=tmp_path)) == []


def test_env_var_set_inside_a_test_still_applies(monkeypatch):
    """Isolation must not break a test that deliberately sets a variable."""
    monkeypatch.setenv("TAPEBACK_BEAM_SIZE", "1")
    assert Settings().beam_size == 1


def test_nothing_the_suite_writes_lands_in_the_developers_home(tmp_path_factory):
    """Run records, the resume cache and session state default to the developer's real
    XDG directories, so every one of them has to resolve inside the suite's tmp dir.

    Bug: only XDG_STATE_HOME was redirected. Every test run wrote run records and
    resume-cache entries into the real ~/.local/share/tapeback, and both keep a bounded
    number of entries (200), so the suite's records evicted the developer's real ones —
    174 of 200 run records on one machine were test sessions, and the whole resume cache
    had been replaced.
    """
    base = tmp_path_factory.getbasetemp()

    assert default_run_log_dir().is_relative_to(base)
    assert default_resume_dir().is_relative_to(base)
    assert Recorder().session_file.is_relative_to(base)


def test_code_that_stops_reading_xdg_still_writes_inside_the_suite(monkeypatch):
    """Bug: mutants that stopped reading XDG wrote the suite's voice profile and resume
    cache into the developer's home."""
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.delenv("XDG_STATE_HOME")
    suite = Path(tempfile.gettempdir())

    assert profiles_path().is_relative_to(suite)
    assert default_resume_dir().is_relative_to(suite)
    assert default_run_log_dir().is_relative_to(suite)
    assert Recorder().session_file.is_relative_to(suite)
    assert Settings().vault_path.is_relative_to(suite)


@pytest.mark.parametrize("cache_only", [True, False], ids=["from the cache", "from the network"])
def test_a_model_nobody_faked_is_not_loaded(tmp_path_factory, cache_only):
    """A forgotten fake must fail, not read the developer's cache or fetch gigabytes: the
    diarizer needs no token, so nothing else stops a flow that reaches it."""
    assert Path(constants.HF_HUB_CACHE).is_relative_to(tmp_path_factory.getbasetemp())
    with pytest.raises(LocalEntryNotFoundError):
        hf_hub_download("org/model", "model.gguf", revision="0" * 40, local_files_only=cache_only)


@pytest.mark.parametrize("program", ["parecord", "pactl"])
def test_no_test_reaches_the_developers_sound_server(program):
    """A failed test of the tray left its worker looking for the devices. By then the test's own
    `parecord` was off PATH, and the real one went on listening for half an hour."""
    found = shutil.which(program)

    assert found == str(Path(__file__).parents[1] / "no_sound_server" / program)
    assert subprocess.run([found], capture_output=True, check=False).returncode == 1
