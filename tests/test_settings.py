from pathlib import Path

import pytest
from pydantic import ValidationError

from tapeback.settings import Settings, SettingsRefused, get_settings


def test_settings_from_env(monkeypatch, vault_env):
    """Settings should parse values from environment variables."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "tiny")
    monkeypatch.setenv("TAPEBACK_LANGUAGE", "ru")

    s = Settings()
    assert s.vault_path == vault_env
    assert s.stt_model == "tiny"
    assert s.language == "ru"


def test_settings_whisper_model_env_deprecated(monkeypatch, vault_env):
    """TAPEBACK_WHISPER_MODEL still works but feeds stt_model."""
    monkeypatch.delenv("TAPEBACK_STT_MODEL", raising=False)
    monkeypatch.setenv("TAPEBACK_WHISPER_MODEL", "tiny")
    with pytest.warns(FutureWarning, match="TAPEBACK_WHISPER_MODEL"):
        s = Settings()
    assert s.stt_model == "tiny"
    assert s.whisper_model == "tiny"


def test_settings_vault_path_default(monkeypatch, tmp_path):
    """vault_path should default to ~/tapeback when not set."""
    monkeypatch.delenv("TAPEBACK_VAULT_PATH", raising=False)
    # Use empty dir so no .env is found
    monkeypatch.chdir(tmp_path)

    s = Settings(_env_file=str(tmp_path / "nonexistent.env"))  # type: ignore
    assert s.vault_path == Path.home() / "tapeback"


def test_settings_defaults(tmp_vault):
    """Default settings should match expected values."""
    s = Settings(vault_path=tmp_vault)
    assert s.stt_backend == "local"
    assert s.stt_model == "large-v3-turbo"
    assert s.stt_concurrency == 4
    assert s.stt_timeout == 900.0
    assert s.stt_max_retries == 5
    assert s.stt_retry_base_delay == 5.0
    assert s.stt_heartbeat_seconds == 15.0
    assert s.stt_ffmpeg_timeout == 120.0
    assert s.language == "auto"
    assert s.device == "cuda"
    assert s.compute_type == "auto"
    assert s.beam_size == 4
    assert s.temperature == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert s.vad_filter is True
    assert s.monitor_source == "auto"
    assert s.mic_source == "auto"
    assert s.sample_rate == 48000
    assert s.meetings_dir == "meetings"
    assert s.attachments_dir == "attachments/audio"
    assert s.diarize is True
    assert s.max_speakers is None


def test_settings_stt_backend_openai_default_model(tmp_vault):
    s = Settings(vault_path=tmp_vault, stt_backend="openai")
    assert s.stt_model == "gpt-transcribe"


def test_settings_stt_backend_from_env(monkeypatch, vault_env):
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gpt-transcribe")
    monkeypatch.setenv("TAPEBACK_STT_CONCURRENCY", "8")
    s = Settings()
    assert s.stt_backend == "openai"
    assert s.stt_model == "gpt-transcribe"
    assert s.stt_concurrency == 8


def test_settings_rejects_unknown_openai_model(tmp_vault):
    with pytest.raises(ValidationError, match="whisper1"):
        Settings(vault_path=tmp_vault, stt_backend="openai", stt_model="whisper1")


def test_settings_hf_token_from_env(monkeypatch, vault_env):
    """HF token should be parsed from environment variable."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_test_token_123")

    s = Settings()
    assert s.hf_token.get_secret_value() == "hf_test_token_123"


def test_secrets_not_leaked_in_repr_or_dump(monkeypatch, vault_env):
    """HF token and LLM API key must not appear in repr/str/model_dump output."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_supersecret_abc")
    monkeypatch.setenv("TAPEBACK_LLM_API_KEY", "sk-ant-supersecret-xyz")

    s = Settings()

    assert "hf_supersecret_abc" not in repr(s)
    assert "hf_supersecret_abc" not in str(s)
    assert "hf_supersecret_abc" not in s.model_dump_json()
    assert "sk-ant-supersecret-xyz" not in repr(s)
    assert "sk-ant-supersecret-xyz" not in str(s)
    assert "sk-ant-supersecret-xyz" not in s.model_dump_json()

    assert s.hf_token.get_secret_value() == "hf_supersecret_abc"
    assert s.llm_api_key.get_secret_value() == "sk-ant-supersecret-xyz"


def test_settings_live_defaults(tmp_vault):
    """Live transcription is opt-in: default off, can be enabled via env."""
    s = Settings(vault_path=tmp_vault)
    assert s.live is False
    assert s.live_interval == 60
    assert s.live_overlap == 2.0
    assert s.live_min_chunk == 5.0


def test_settings_live_from_env(monkeypatch, vault_env):
    """Live settings should be configurable via environment variables."""
    monkeypatch.setenv("TAPEBACK_LIVE", "true")
    monkeypatch.setenv("TAPEBACK_LIVE_INTERVAL", "30")
    monkeypatch.setenv("TAPEBACK_LIVE_OVERLAP", "3.0")
    monkeypatch.setenv("TAPEBACK_LIVE_MIN_CHUNK", "10.0")

    s = Settings()
    assert s.live is True
    assert s.live_interval == 30
    assert s.live_overlap == 3.0
    assert s.live_min_chunk == 10.0


# --- Validation ---


def test_clustering_threshold_out_of_range_rejected(tmp_vault):
    with pytest.raises(ValidationError):
        Settings(vault_path=tmp_vault, clustering_threshold=1.5)
    with pytest.raises(ValidationError):
        Settings(vault_path=tmp_vault, clustering_threshold=-0.1)


def test_negative_pause_threshold_rejected(tmp_vault):
    with pytest.raises(ValidationError):
        Settings(vault_path=tmp_vault, pause_threshold=-1.0)


def test_live_min_chunk_gt_interval_rejected(tmp_vault):
    """live_min_chunk > live_interval would starve the live transcription loop."""
    with pytest.raises(ValidationError, match="live_min_chunk"):
        Settings(vault_path=tmp_vault, live=True, live_interval=10, live_min_chunk=30.0)


def test_live_min_chunk_gt_interval_allowed_when_live_disabled(tmp_vault):
    """The chunk/interval check only applies when live transcription is enabled."""
    s = Settings(vault_path=tmp_vault, live=False, live_interval=10, live_min_chunk=30.0)
    assert s.live is False


def test_a_refused_value_is_not_quoted(monkeypatch):
    """A line of somebody else's .env once put its token on the screen so. Whisper's process prints
    the error as it is."""
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "sk-not-to-be-shown")

    with pytest.raises(ValidationError) as refused:
        Settings()

    assert "llm_provider" in str(refused.value)
    assert "sk-not-to-be-shown" not in str(refused.value)


@pytest.mark.parametrize(
    ("word", "device"),
    [
        *((word, "cuda") for word in ("cuda", "CUDA", "vulkan", "gpu", "auto", "")),
        *((word, "cpu") for word in ("cpu", " CPU ")),
    ],
)
def test_the_card_goes_by_the_names_people_give_it(monkeypatch, word, device):
    """The output says "on vulkan", and files of earlier versions have "auto"."""
    monkeypatch.setenv("TAPEBACK_DEVICE", word)

    assert get_settings().device == device


def test_a_device_there_is_none_of_is_refused(monkeypatch):
    """It used to mean the processor, and nothing said so."""
    monkeypatch.setenv("TAPEBACK_DEVICE", "cuda:1")

    with pytest.raises(SettingsRefused) as refused:
        get_settings()

    assert str(refused.value) == "TAPEBACK_DEVICE: Input should be 'cuda' or 'cpu'"


def test_you_go_by_you_unless_you_set_a_name():
    assert Settings().your_name == "You"


def test_a_name_is_kept_one_way_however_its_letters_came():
    """An accent on its own, as in a file's name on a Mac, and a space that does not break."""
    settings = Settings(your_name="Andre\u0301", other_name="Jose\u0301\u00a0Pe\u0301rez")

    assert (settings.your_name, settings.other_name) == ("Andr\u00e9", "Jos\u00e9 P\u00e9rez")


@pytest.mark.parametrize(
    ("typed", "kept"),
    [
        ("\u200bAnn\u00ad", "Ann"),
        ("\u2068Ann\u2069 Smith", "Ann Smith"),
        ("\u0915\u094d\u200d\u0937", "\u0915\u094d\u200d\u0937"),
        ("\u0646\u06cc\u200c\u06a9\u0627", "\u0646\u06cc\u200c\u06a9\u0627"),
    ],
    ids=["nobody sees them", "from a chat", "a joiner in Hindi", "a joiner in Persian"],
)
def test_a_letter_nobody_sees_makes_no_other_name(typed, kept):
    assert Settings(other_name=typed).other_name == kept


@pytest.mark.parametrize("name", ["Other", "Speaker 2", "Mira:", "Mi*ra", "", " Mira"])
def test_your_name_cannot_read_as_a_label_tapeback_uses(name):
    with pytest.raises(ValidationError, match="cannot stand for you in a note"):
        Settings(your_name=name)
