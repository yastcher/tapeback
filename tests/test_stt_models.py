"""Which speech model a language gets, and what is refused before a recording (ADR-024)."""

import pytest
from faster_whisper import available_models
from faster_whisper.tokenizer import _LANGUAGE_CODES

from tapeback._stt_models import ENGINE_MODELS, WHISPER_LANGUAGES, WHISPER_SIZES, model_for, why_not
from tapeback.cli import cli
from tapeback.settings import Settings, SettingsRefused, get_settings


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("language", "model"),
    [
        ("", "gigaam-v4"),
        ("auto", "gigaam-v4"),
        ("ru", "gigaam-v4"),
        ("EN ", "gigaam-v4"),
        ("de", "parakeet-ultra"),
        ("uk", "parakeet-ultra"),
        ("ja", "large-v3-turbo"),
        ("be", "large-v3-turbo"),
    ],
)
def test_the_language_picks_the_model_nobody_chose(monkeypatch, language, model):
    monkeypatch.setenv("TAPEBACK_LANGUAGE", language)

    assert get_settings().stt_model == model


@pytest.mark.parametrize(
    ("model", "language"),
    [
        ("large-v3-turbo", "ru"),
        ("tiny.en", "auto"),
        ("gigaam-v4", "en"),
        ("parakeet-ultra", "ru"),
        ("parakeet-ultra", "auto"),
        ("distil-large-v3.5", "en"),
        ("Systran/faster-whisper-small", "ja"),
    ],
)
def test_a_model_the_person_chose_stays(monkeypatch, model, language):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", model)
    monkeypatch.setenv("TAPEBACK_LANGUAGE", language)

    assert get_settings().stt_model == model


def test_a_folder_with_a_whisper_in_it_is_a_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "our-whisper").mkdir()
    (tmp_path / "our-whisper" / "model.bin").touch()

    assert Settings(stt_model="our-whisper").stt_model == "our-whisper"


def test_a_folder_without_a_whisper_in_it_is_not(tmp_path):
    """A download that was cut off, or OpenAI's own format."""
    with pytest.raises(ValueError, match=r"names a folder with no Whisper in it, no model\.bin: /"):
        Settings(stt_model=str(tmp_path))


@pytest.mark.usefixtures("vault_env", "ctrl_c_while_recording")
@pytest.mark.parametrize(
    ("model", "language", "why"),
    [
        (
            "gigaam",
            "auto",
            "gigaam is no speech model tapeback knows; TAPEBACK_STT_MODEL takes gigaam-v4 (Russian "
            "and English), parakeet-ultra (25 European languages) or one of Whisper's (100 "
            "languages): large-v3-turbo, turbo, large, large-v3, large-v2, large-v1, "
            "distil-large-v3.5, distil-large-v3, distil-large-v2, medium, medium.en, "
            "distil-medium.en, small, small.en, distil-small.en, base, base.en, tiny, tiny.en",
        ),
        (
            "gigaam-v4",
            "de",
            "GigaAM v4 knows Russian and English, not TAPEBACK_LANGUAGE=de; take parakeet-ultra "
            "or large-v3-turbo in `tapeback setup`",
        ),
        (
            "parakeet-ultra",
            "ja",
            "Parakeet Ultra knows 25 European languages, not TAPEBACK_LANGUAGE=ja; take "
            "large-v3-turbo in `tapeback setup`",
        ),
        (
            "small.en",
            "de",
            "Whisper small.en knows English, not TAPEBACK_LANGUAGE=de; take parakeet-ultra or "
            "large-v3-turbo in `tapeback setup`",
        ),
        (
            "distil-large-v3",
            "ja",
            "Whisper distil-large-v3 knows English, not TAPEBACK_LANGUAGE=ja; take large-v3-turbo "
            "in `tapeback setup`",
        ),
        (
            "/no/such/whisper",
            "auto",
            "TAPEBACK_STT_MODEL names a folder that is not there: /no/such/whisper",
        ),
        (
            "large-v3-turbo",
            "german",
            "TAPEBACK_LANGUAGE=german is no language Whisper has a code for; take a code such as "
            "de or ja, or auto",
        ),
    ],
    ids=[
        "no such name",
        "GigaAM, German",
        "Parakeet, Japanese",
        "a Whisper for English",
        "a distilled Whisper",
        "no such folder",
        "no language",
    ],
)
def test_what_cannot_be_transcribed_is_refused_before_anything_is_recorded(
    runner, monkeypatch, fake_parecord, model, language, why
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", model)
    monkeypatch.setenv("TAPEBACK_LANGUAGE", language)

    result = runner.invoke(cli, ["start"])

    assert (result.exit_code, result.output) == (1, f"Error: {why}\n")
    assert fake_parecord() == []


def test_the_cloud_has_languages_of_its_own(monkeypatch):
    """The lists here are the local models'."""
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
    monkeypatch.setenv("TAPEBACK_LANGUAGE", "fil")

    assert get_settings().language == "fil"


def test_whispers_lists_are_the_packages():
    assert sorted(WHISPER_SIZES) == sorted(available_models())
    assert sorted(WHISPER_LANGUAGES) == sorted(_LANGUAGE_CODES)


def test_every_model_knows_languages_whisper_knows_too():
    """Whisper is what remains for whoever the others do not know."""
    for model in ENGINE_MODELS.values():
        assert model.languages < WHISPER_LANGUAGES
    assert [len(model.languages) for model in ENGINE_MODELS.values()] == [2, 25]
    assert {model_for(language) for language in WHISPER_LANGUAGES} == {
        "gigaam-v4",
        "parakeet-ultra",
        "large-v3-turbo",
    }
    assert all(why_not(model_for(code), code) is None for code in WHISPER_LANGUAGES)


def test_a_refusal_reaches_whoever_loads_the_settings(monkeypatch):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "parakeet")

    with pytest.raises(SettingsRefused, match="parakeet is no speech model tapeback knows"):
        get_settings()
