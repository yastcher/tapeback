"""Names in a summary request: the one who recorded, and the known voices tapeback wrote in.

Asserted on what crossed the wire (`llm_endpoint`), not on an object a test built. The
names are made up.
"""

import json
import shutil

import pytest

from tapeback.cli import cli
from tapeback.settings import Settings
from tapeback.summarizer import masked_preview, summarize
from tests.calls import LOUD, MINE, said
from tests.fake_engine.tones import record
from tests.fixtures import mock_whisper_by_channel

TRANSCRIPT = (
    "[00:00:00] **Mira:** We ship on Friday.\n"
    "[00:00:03] **Ann:** I will test it on Monday.\n"
    "[00:00:06] **Speaker 1:** Fine.\n"
)
MASKED = (
    "[00:00:00] **[TERM_1]:** We ship on Friday.\n"
    "[00:00:03] **[TERM_2]:** I will test it on Monday.\n"
    "[00:00:06] **Speaker 1:** Fine.\n"
)


def _settings(tmp_vault, url: str, **overrides) -> Settings:
    return Settings(
        vault_path=tmp_vault,
        llm_provider="openai_compatible",
        llm_base_url=url,
        llm_model="qwen3.5-4b",
        **overrides,
    )


def _sent(endpoint) -> tuple[str, str]:
    [request] = endpoint.requests
    system, user = json.loads(request.body)["messages"]
    return system["content"], user["content"]


def test_the_prompt_names_who_recorded_by_their_own_name(tmp_vault, llm_endpoint):
    summarize(TRANSCRIPT, _settings(tmp_vault, llm_endpoint.url, your_name="Mira"))

    prompt, transcript = _sent(llm_endpoint)
    assert '"Mira" is the person who recorded the meeting.' in prompt
    assert transcript == TRANSCRIPT


def test_unless_set_the_one_who_recorded_is_you(tmp_vault, llm_endpoint):
    summarize("[00:00:00] **You:** We ship on Friday.\n", _settings(tmp_vault, llm_endpoint.url))

    prompt, _ = _sent(llm_endpoint)
    assert '"You" is the person who recorded the meeting.' in prompt
    assert "(e.g. 'You', 'Speaker 1')" in prompt
    assert (
        'by name where their voices are known, otherwise "Speaker 1", "Speaker 2" and so on, '
        'or "Other" when their voices were not told apart.'
    ) in prompt
    assert 'Use EXACT speaker labels from the transcript (e.g. "You", "Speaker 1")' in prompt


def test_with_masking_no_name_tapeback_wrote_in_crosses_the_wire(tmp_vault, llm_endpoint):
    summarize(TRANSCRIPT, _settings(tmp_vault, llm_endpoint.url, your_name="Mira", mask_pii=True))

    [request] = llm_endpoint.requests
    assert b"Mira" not in request.raw
    assert b"Ann" not in request.raw
    prompt, transcript = _sent(llm_endpoint)
    assert transcript == MASKED
    assert '"[TERM_1]" is the person who recorded the meeting.' in prompt


def test_the_name_given_for_the_other_side_is_masked_when_no_line_has_it(tmp_vault, llm_endpoint):
    """Beside a second voice nobody goes by it, but the people there call each other by name."""
    summarize(
        "[00:00:01] **Speaker 1:** Hello, this is Ann.\n",
        _settings(tmp_vault, llm_endpoint.url, other_name="Ann", mask_pii=True),
    )

    [request] = llm_endpoint.requests
    assert b"Ann" not in request.raw
    assert _sent(llm_endpoint)[1] == "[00:00:01] **Speaker 1:** Hello, this is [TERM_1].\n"


def test_your_name_is_masked_in_the_prompt_when_you_never_spoke(tmp_vault, llm_endpoint):
    summarize(
        "[00:00:00] **Ann:** Hello.\n",
        _settings(tmp_vault, llm_endpoint.url, your_name="Mira", mask_pii=True),
    )

    [request] = llm_endpoint.requests
    assert b"Mira" not in request.raw
    prompt, transcript = _sent(llm_endpoint)
    assert transcript == "[00:00:00] **[TERM_1]:** Hello.\n"
    assert '"[TERM_2]" is the person who recorded the meeting.' in prompt


def test_the_preview_masks_the_names_as_the_request_would(tmp_vault):
    settings = _settings(tmp_vault, "", your_name="Mira", mask_pii=True)

    assert masked_preview(TRANSCRIPT, settings) == (MASKED, {"TERM": 2})


def test_preview_without_room_metadata_masks_a_profile_named_room_one(tmp_vault):
    settings = _settings(tmp_vault, "", mask_pii=True)
    transcript = "[00:00:00] **Room 1:** Hello.\n"
    assert masked_preview(transcript, settings) == (
        "[00:00:00] **[TERM_1]:** Hello.\n",
        {"TERM": 1},
    )


@pytest.mark.parametrize(
    ("title", "masked"),
    [
        ("Meeting 2026-12-26 10:30", "Meeting 2026-12-26 10:30"),
        ("Meeting Anna-Petrova 00:00", "Meeting"),
        ("Meeting 2026-12-26 Anna", "Meeting"),
        ("Meeting 2026-12-26 10:30, Anna Petrova", "Meeting"),
        ("The budget, with Anna-Petrova", "Meeting"),
    ],
    ids=["tapeback's own", "a name", "a date and a name", "written in by hand", "one's own"],
)
def test_with_masking_the_name_of_a_recording_goes_whole(tmp_vault, llm_endpoint, title, masked):
    """`start "Anna Petrova"` makes Anna-Petrova of it, which is none of the names masked."""
    settings = _settings(tmp_vault, llm_endpoint.url, other_name="Anna Petrova")
    masking = settings.model_copy(update={"mask_pii": True})
    transcript = f"# {title}\n\n[00:00:01] **Anna Petrova:** Hello.\n"

    summarize(transcript, settings)
    summarize(transcript, masking)

    plain, hidden = (json.loads(it.body)["messages"][1]["content"] for it in llm_endpoint.requests)
    assert plain == transcript
    assert hidden == f"# {masked}\n\n[00:00:01] **[TERM_1]:** Hello.\n"
    assert masked_preview(transcript, masking)[0] == hidden


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.usefixtures("cpu_only")
def test_a_file_named_after_a_person_does_not_name_them_to_the_llm(
    runner, vault_env, tmp_path, llm_endpoint, monkeypatch
):
    for name, value in {
        "MASK_PII": "true",
        "LLM_PROVIDER": "openai_compatible",
        "LLM_BASE_URL": llm_endpoint.url,
        "LLM_MODEL": "qwen3.5-4b",
    }.items():
        monkeypatch.setenv(f"TAPEBACK_{name}", value)
    sides = [(0.0, 2.0, "Me", LOUD)], [(2.0, 5.0, "Ann", LOUD)]
    call = record(tmp_path / "Anna Petrova.wav", 5.5, *sides)
    model = mock_whisper_by_channel([MINE], [said((2.0, 5.0, "The report is ready."))])
    monkeypatch.setattr("tapeback._whisper.WhisperModel", lambda *_args, **_options: model)

    result = runner.invoke(cli, ["process", str(call), "--with", "Anna Petrova", "--no-diarize"])

    assert "Summary added." in result.output, result.output
    [request] = llm_endpoint.requests
    assert b"The report is ready." in request.raw
    assert b"Petrova" not in request.raw
