"""What of a recording's start holds for a stop elsewhere, for every pair of settings.

What then leaves the machine: tests/regressions/test_where_a_meeting_goes_is_told_at_the_start.py.
"""

import json

import pytest

from tapeback._told import at_the_start, at_the_stop, what_was_held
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
        (ON_A_PORT, MINE, "a summary by your own API, without its key"),
        (MINE, COMPANY, "a summary by your own API, without its key"),
    ],
)
def test_the_person_reads_what_the_start_s_word_changed(set_to, stopped, start, stop, said):
    expected = f"As told where the recording started: {said}." if said else ""

    assert what_was_held(set_to(stop), stopped(start, stop)) == expected
