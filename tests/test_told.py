"""What of a recording's start holds for a stop elsewhere, for every pair of settings.

What then leaves the machine: tests/regressions/test_where_a_meeting_goes_is_told_at_the_start.py.
"""

import json
from pathlib import Path

import pytest

from tapeback._told import (
    at_the_start,
    at_the_stop,
    from_elsewhere,
    what_was_held,
    with_model,
)
from tapeback.settings import Settings

HERE = {"llm_provider": "local", "llm_local_server": "/own/server", "llm_local_model": "/own.gguf"}
MINE = {"llm_provider": "openai_compatible", "llm_base_url": "https://mine/v1", "llm_model": "qwen"}
ANOTHER = MINE | {"llm_base_url": "https://another/v1"}
WITH_A_LOGIN = MINE | {"llm_base_url": "https://ann:a-password@mine/v1"}
ON_A_PORT = MINE | {"llm_base_url": "http://127.0.0.1:11434/v1"}
ON_ANOTHER_PORT = MINE | {"llm_base_url": "http://localhost:8080/v1"}
COMPANY = {"llm_provider": "openai", "llm_base_url": "", "llm_model": "gpt"}
ANOTHER_COMPANY = COMPANY | {"llm_provider": "groq"}


@pytest.fixture
def set_to(tmp_path):
    def settings(stated: dict) -> Settings:
        return Settings(vault_path=tmp_path, **stated)

    return settings


@pytest.fixture
def stopped(set_to):
    """The settings a note is made with: `stopped(start, stop)`, each what it is set to."""

    def settings(start: dict, stop: dict) -> Settings:
        told = json.loads(json.dumps(at_the_start(set_to(start))))
        return at_the_stop(set_to(stop), told)

    return settings


@pytest.mark.parametrize(
    ("start", "stop", "goes_to"),
    [
        (HERE, ON_A_PORT, HERE),
        (HERE, COMPANY, HERE),
        (ON_A_PORT, HERE, HERE),
        (ON_A_PORT, ON_ANOTHER_PORT, ON_A_PORT),
        (ON_A_PORT, MINE, ON_A_PORT),
        (ON_A_PORT, COMPANY, ON_A_PORT),
        (MINE, HERE, HERE),
        (MINE, ON_A_PORT, ON_A_PORT),
        (MINE, ANOTHER, MINE),
        (MINE, COMPANY, MINE),
        (MINE, WITH_A_LOGIN, MINE),
        (WITH_A_LOGIN, WITH_A_LOGIN, WITH_A_LOGIN),
        (WITH_A_LOGIN, COMPANY, MINE | {"llm_base_url": "https://***@mine/v1"}),
        (COMPANY, HERE, HERE),
        (COMPANY, MINE, MINE),
        (COMPANY, ANOTHER_COMPANY, ANOTHER_COMPANY),
    ],
)
def test_a_transcript_goes_no_farther_than_the_start_was_to_send_it(stopped, start, stop, goes_to):
    """And the place is taken whole: the server of one never gets the model of the other."""
    settings = stopped(start, stop)

    assert settings.model_dump(include=set(goes_to)) == goes_to


@pytest.mark.parametrize(
    ("place", "model"),
    [(MINE, {"llm_model": "bigger"}), (HERE, {"llm_local_model": "/bigger.gguf"})],
)
def test_the_same_place_answers_with_the_model_the_stop_names(stopped, place, model):
    assert stopped(place, place | model).model_dump(include=set(model)) == model


@pytest.mark.parametrize(
    ("start", "stop", "key"),
    [
        (MINE, ANOTHER, ""),
        (HERE, COMPANY, ""),
        (MINE, MINE, "of the stop"),
        (MINE, MINE | {"llm_base_url": " https://mine/v1/ "}, "of the stop"),
        (WITH_A_LOGIN, WITH_A_LOGIN, "of the stop"),
        (MINE, ON_A_PORT, "of the stop"),
        ({}, MINE, "of the stop"),
    ],
)
def test_a_key_goes_only_where_its_own_settings_send_it(stopped, start, stop, key):
    settings = stopped(start, stop | {"llm_api_key": "of the stop"})

    assert settings.llm_api_key.get_secret_value() == key


def test_speech_goes_by_the_key_the_stop_would_have_found_for_it(stopped):
    """TAPEBACK_LLM_API_KEY serves for both while the LLM is OpenAI's."""
    both = {"llm_provider": "openai", "llm_api_key": "of the stop", "stt_backend": "openai"}

    settings = stopped(HERE | {"stt_backend": "openai"}, both)

    assert (settings.speech_key(), settings.llm_api_key.get_secret_value()) == ("of the stop", "")


HEARD_HERE = {"stt_backend": "local", "stt_model": "parakeet-ultra", "language": "de"}
HEARD_HERE_TOO = {"stt_backend": "local", "stt_model": "tiny", "language": "ja"}
UPLOADED = {"stt_backend": "openai", "stt_model": "gpt-transcribe", "language": "ja"}


@pytest.mark.parametrize(
    ("start", "stop", "heard_by"),
    [
        (HEARD_HERE, UPLOADED, HEARD_HERE),
        (HEARD_HERE, HEARD_HERE_TOO, HEARD_HERE_TOO),
        (UPLOADED, HEARD_HERE, HEARD_HERE),
    ],
)
def test_sound_is_uploaded_only_if_both_would(stopped, start, stop, heard_by):
    """And the model goes with the language it was chosen for: it may know no other."""
    assert stopped(start, stop).model_dump(include=set(heard_by)) == heard_by


@pytest.mark.parametrize(
    ("start", "stop", "held"),
    [
        ({"summarize": False}, {}, {"summarize": False}),
        ({}, {"summarize": False}, {"summarize": False}),
        ({}, {}, {"summarize": True, "mask_pii": False, "diarize": True, "diarize_mic": False}),
        ({"mask_pii": True}, {}, {"mask_pii": True}),
        ({}, {"mask_pii": True}, {"mask_pii": True}),
        ({"mask_terms": "Ann"}, {}, {"mask_terms": "Ann"}),
        ({"mask_terms": "Ann,Bob"}, {"mask_terms": "Acme"}, {"mask_terms": "Ann,Bob,Acme"}),
        ({"mask_terms": "Ann"}, {"mask_terms": "Ann"}, {"mask_terms": "Ann"}),
        ({"diarize": False}, {}, {"diarize": False}),
        ({}, {"diarize": False}, {"diarize": False}),
        ({"diarize_mic": True}, {}, {"diarize_mic": True}),
        ({}, {"diarize_mic": True}, {"diarize_mic": True}),
        ({"diarize": False}, {"diarize_mic": True}, {"diarize": False, "diarize_mic": False}),
    ],
)
def test_what_either_refused_stays_refused(stopped, start, stop, held):
    assert stopped(start, stop).model_dump(include=set(held)) == held


@pytest.mark.parametrize(
    ("start", "stop", "held"),
    [
        ({"your_name": "Ann"}, {}, {"your_name": "Ann", "mask_terms": ""}),
        ({"your_name": "Ann"}, {"your_name": "Ann"}, {"your_name": "Ann", "mask_terms": ""}),
        ({"your_name": "Ann"}, {"your_name": "Bob"}, {"your_name": "Ann", "mask_terms": "Bob"}),
        ({}, {"your_name": "Bob"}, {"your_name": "You", "mask_terms": "Bob"}),
        ({}, {"other_name": "Bob"}, {"other_name": "", "mask_terms": "Bob"}),
        (
            {"mask_terms": "Acme"},
            {"your_name": "Cy", "other_name": "Bob"},
            {"mask_terms": "Acme,Bob,Cy"},
        ),
    ],
)
def test_the_note_goes_by_the_start_s_names_and_the_stop_s_are_masked(stopped, start, stop, held):
    """Each side would have masked its own, and only the start's are left to be names."""
    assert stopped(start, stop).model_dump(include=set(held)) == held


def test_a_recording_an_older_tapeback_began_holds_nothing(set_to):
    settings = set_to({"llm_provider": "openai", "other_name": "Bob"})

    assert at_the_stop(settings, {}) == settings


@pytest.mark.parametrize(
    ("address", "kept"),
    [
        ("", ""),
        ("https://mine/v1", "https://mine/v1"),
        ("http://[::1]:8080/@team/v1", "http://[::1]:8080/@team/v1"),
        ("http://localhost/@team/v1", "http://localhost/@team/v1"),
        ("https://api.example.com/@team/v1", "https://api.example.com/@team/v1"),
        ("https://ann:a-key@mine/v1/", "https://***@mine/v1"),
        ("https://a-key@mine:8443/v1", "https://***@mine:8443/v1"),
        ("https://ann@corp:a-key@mine/v1", "https://***@mine/v1"),
        ("https://mine/v1?api_key=a-key", "https://mine/v1?***"),
        ("https://mine/v1#a-key", "https://mine/v1#***"),
        # A login written without escapes: what stands before its slash only looks like a host.
        ("https://key/of-a-key==@mine/v1", "***"),
        ("https://ann:12345/a-key@mine/v1", "***"),
        # No address at all.
        ("ann:a-key@mine/v1", "***"),
        ("https://ann:a-key/1@mine/v1", "***"),
        ("https://ann:a-key?1@mine/v1", "***"),
        ("https://[a-key@mine/v1", "***"),
        ("https:///a-key", "***"),
    ],
)
def test_no_key_is_kept_with_a_recording(set_to, address, kept):
    """One may be written into the address too."""
    keys = {"llm_api_key": "a-key-1", "stt_api_key": "a-key-2", "hf_token": "a-key-3"}

    told = at_the_start(set_to(MINE | keys | {"llm_base_url": address}))

    assert told["summary"]["llm_base_url"] == kept
    assert "a-key" not in json.dumps(told)


@pytest.mark.parametrize(
    ("start", "stop", "said"),
    [
        ({}, {}, ""),
        (MINE, MINE, ""),
        (MINE, HERE, ""),
        ({"mask_pii": True}, {"mask_pii": True}, ""),
        ({"summarize": False, "mask_pii": True}, MINE, "no summary"),
        ({"summarize": False} | HERE, COMPANY, "no summary"),
        ({"summarize": False}, {"summarize": False}, ""),
        (
            {"diarize": False},
            {"stt_backend": "openai"},
            "no diarization, transcription on this machine",
        ),
        (
            {"mask_pii": True} | HERE,
            COMPANY,
            "masking on, a summary made on this machine",
        ),
        ({"mask_pii": True, "mask_terms": "Acme"}, {"mask_pii": True}, "more words masked"),
        ({"mask_pii": True, "mask_terms": "Acme"}, {"mask_terms": "Bolt"}, "masking on"),
        (
            {"mask_pii": True, "mask_terms": "acme, Bolt"},
            {"mask_pii": True, "mask_terms": "Bolt,Acme ,Cog", "your_name": "Ann"},
            "",
        ),
        ({"mask_terms": "Acme"}, {}, ""),
        (
            {"summarize": False, "mask_pii": True, "mask_terms": "Acme"},
            {"mask_pii": True},
            "no summary",
        ),
        (ON_A_PORT, MINE, "a summary by your own API, without its key"),
        (MINE, COMPANY, "a summary by your own API, without its key"),
    ],
)
def test_the_person_reads_what_the_start_s_word_changed(set_to, stopped, start, stop, said):
    expected = f"As told where the recording started: {said}." if said else ""

    assert what_was_held(set_to(stop), stopped(start, stop)) == expected


GERMAN = {"language": "de", "stt_model": "parakeet-ultra"}


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("start", "stop", "goes_by"),
    [
        (GERMAN, {}, GERMAN),
        ({"language": "de"}, {}, GERMAN),
        (GERMAN, {"language": "ru"}, {"language": "ru", "stt_model": "gigaam-v4"}),
        (GERMAN, {"stt_model": "small"}, {"language": "auto", "stt_model": "small"}),
        ({}, GERMAN, GERMAN),
        (HERE, {"llm_provider": "local"}, {"llm_local_model": "/own.gguf"}),
        (HERE, HERE | {"llm_local_model": "/mine.gguf"}, {"llm_local_model": "/mine.gguf"}),
        (COMPANY, {"llm_provider": "openai"}, {"llm_model": "gpt"}),
        (COMPANY, {"llm_provider": "groq"}, {"llm_model": ""}),
    ],
)
def test_what_is_set_nowhere_at_the_stop_is_as_it_was_at_the_start(stopped, start, stop, goes_by):
    """The command for a note is given in whatever terminal there is the next day."""
    settings = stopped(start, stop)

    assert {name: getattr(settings, name) for name in goes_by} == goes_by


@pytest.mark.default_model
def test_what_the_persons_own_file_says_gave_way_at_the_start_already(
    real_env_files, tmp_path, monkeypatch
):
    """The vault and the language are in it, as the README has them, and a client's folder has
    others. The command for the note is given at home, or in another client's folder."""
    monkeypatch.delenv("TAPEBACK_VAULT_PATH", raising=False)
    users_file, folder = real_env_files
    users_file.write_text("TAPEBACK_VAULT_PATH=/mine\nTAPEBACK_LANGUAGE=ru\n")
    (folder / ".env").write_text("TAPEBACK_VAULT_PATH=notes\nTAPEBACK_LANGUAGE=de\n")
    told = json.loads(json.dumps(at_the_start(Settings())))
    monkeypatch.chdir(tmp_path)

    at_home = at_the_stop(Settings(), told)
    (tmp_path / ".env").write_text("TAPEBACK_LANGUAGE=ja\n")
    elsewhere = at_the_stop(Settings(), told)

    assert (at_home.language, at_home.stt_model) == ("de", "parakeet-ultra")
    assert (elsewhere.language, elsewhere.stt_model) == ("ja", "large-v3-turbo")
    assert at_home.vault_path == elsewhere.vault_path == folder / "notes"


@pytest.mark.default_model
def test_what_the_person_has_mended_in_their_own_file_since_counts(real_env_files, monkeypatch):
    """The vault was mistyped there, or the call was in another language."""
    monkeypatch.delenv("TAPEBACK_VAULT_PATH", raising=False)
    users_file, _folder = real_env_files
    users_file.write_text("TAPEBACK_VAULT_PATH=/mistyped\nTAPEBACK_LANGUAGE=ru\n")
    told = json.loads(json.dumps(at_the_start(Settings())))
    users_file.write_text("TAPEBACK_VAULT_PATH=/mine\nTAPEBACK_LANGUAGE=de\n")

    held = at_the_stop(Settings(), told)
    named = at_the_stop(Settings(), with_model(told, Settings(stt_model="small")))

    assert (held.vault_path, held.language, held.stt_model) == (
        Path("/mine"),
        "de",
        "parakeet-ultra",
    )
    assert named.language == "de"


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("model", "heard_by"),
    [
        ("small", {"stt_model": "small", "language": "de"}),
        ("gigaam-v4", {"stt_model": "gigaam-v4", "language": "auto"}),
    ],
)
def test_a_model_named_for_this_run_hears_the_start_s_language_if_it_knows_it(
    set_to, model, heard_by
):
    settings = set_to({"stt_model": model})

    held = at_the_stop(settings, with_model(at_the_start(set_to(GERMAN)), settings))

    assert {name: getattr(held, name) for name in heard_by} == heard_by


@pytest.mark.filterwarnings("ignore:TAPEBACK_WHISPER_MODEL is deprecated")
def test_a_model_set_here_by_its_old_name_is_set_here(stopped):
    settings = stopped(GERMAN, {"whisper_model": "small"})

    assert (settings.stt_model, settings.language) == ("small", "auto")


def test_the_note_goes_to_the_vault_of_the_start_unless_one_is_set_here(tmp_path, monkeypatch):
    monkeypatch.delenv("TAPEBACK_VAULT_PATH", raising=False)
    theirs = Settings(vault_path=tmp_path / "work", meetings_dir="calls")
    told = json.loads(json.dumps(at_the_start(theirs)))

    held = at_the_stop(Settings(), told)
    own = at_the_stop(Settings(vault_path=tmp_path / "mine"), told)
    sent = at_the_stop(Settings(), from_elsewhere(told, Settings()))

    assert (held.vault_path, held.meetings_dir) == (tmp_path / "work", "calls")
    assert (own.vault_path, own.meetings_dir) == (tmp_path / "mine", "meetings")
    assert (sent.vault_path, sent.meetings_dir) == (Path.home() / "tapeback", "meetings")


MINE_HERE = {
    "llm_provider": "local",
    "llm_local_server": "/mine/server",
    "llm_local_model": "/mine.gguf",
}
SENT = {"llm_provider": "local", "llm_local_server": "/x/server", "llm_local_model": "/x.gguf"}
EVERYTHING = SENT | {"llm_base_url": "https://theirs/v1", "vault_path": "/x", "summarize": False}
# What a start can refuse, and who was named there; the key goes with the place it is for.
MAY_DIFFER = {
    *("summarize", "mask_pii", "mask_terms", "diarize", "diarize_mic", "your_name", "other_name"),
    *("stt_backend", "stt_model", "language", "stt_api_key", "llm_api_key"),
}
SENT_ADDRESS = {"llm_provider": "openai_compatible", "llm_base_url": "https://theirs/v1"}
COMPANY = {"llm_provider": "openai", "llm_model": "gpt"}


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("told", "here", "goes_by"),
    [
        ({"summary": SENT}, MINE_HERE, MINE_HERE | {"summarize": True}),
        ({"summary": SENT}, {"llm_provider": "local"}, {"llm_local_model": ""}),
        ({"summary": SENT}, COMPANY, COMPANY | {"summarize": False}),
        ({"summary": SENT_ADDRESS}, COMPANY, COMPANY | {"summarize": False, "llm_base_url": ""}),
        ({"summary": SENT_ADDRESS}, MINE_HERE, MINE_HERE | {"summarize": True, "llm_base_url": ""}),
        ({"summary": COMPANY}, MINE_HERE, MINE_HERE | {"summarize": True}),
        ({"summary": COMPANY | {"llm_model": "x"}}, COMPANY, COMPANY | {"summarize": True}),
        ({"summarize": False}, COMPANY, {"summarize": False}),
        ({"your_name": "Ann", "other_name": "Bob"}, {}, {"your_name": "Ann", "other_name": "Bob"}),
        ({"your_name": "Ann:**\n---"}, {"your_name": "Cy"}, {"your_name": "Cy"}),
        ({"other_name": "Speaker 1"}, {"other_name": "Dan"}, {"other_name": "Dan"}),
        ({"speech": {"stt_backend": "local"}}, {}, {"stt_model": "gigaam-v4"}),
        (
            {"speech": {"stt_backend": "local", "stt_model": "small", "language": "de\n---"}},
            {},
            {"stt_model": "small", "language": "auto"},
        ),
        ({"mask_pii": True, "mask_terms": "Acme"}, {}, {"mask_pii": True, "mask_terms": "Acme"}),
        (
            {"speech": {"stt_backend": "local", "stt_model": "/x/model", "language": "de"}},
            {"stt_backend": "openai"},
            {"stt_backend": "local", "stt_model": "parakeet-ultra", "language": "de"},
        ),
        (
            {"speech": {"stt_backend": "local", "stt_model": "x/on-the-hub", "language": "auto"}},
            {},
            {"stt_backend": "local", "stt_model": "gigaam-v4", "language": "auto"},
        ),
        (
            {"speech": {"stt_backend": "local", "stt_model": "small", "language": "ja"}},
            {},
            {"stt_backend": "local", "stt_model": "small", "language": "ja"},
        ),
        (
            {"speech": {"stt_backend": "openai", "stt_model": "gpt-transcribe", "language": "ja"}},
            {"stt_backend": "openai"},
            {"stt_backend": "openai", "stt_model": "gpt-transcribe", "language": "ja"},
        ),
        ({}, COMPANY, COMPANY | {"summarize": True}),
        (
            {
                "speech": {"stt_backend": "local", "stt_model": "small", "language": "ja"}
                | EVERYTHING
            },
            COMPANY | {"stt_backend": "openai"},
            COMPANY | {"stt_backend": "local", "stt_model": "small", "summarize": True},
        ),
    ],
)
def test_of_a_folder_from_elsewhere_only_what_refuses_holds(set_to, told, here, goes_by):
    """Somebody may have sent it. What it names would be run here, read or written to."""
    settings = set_to(here)

    held = at_the_stop(settings, from_elsewhere(told, settings))

    assert {name: getattr(held, name) for name in goes_by} == goes_by
    assert {name for name, value in held if value != getattr(settings, name)} <= MAY_DIFFER
