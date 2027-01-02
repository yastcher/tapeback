"""What somebody has written into a note themselves, and the commands that change it (ADR-026)."""

import json
import os
import re
from pathlib import Path

import pytest

from tapeback._learning import rename_speakers
from tapeback.cli import cli
from tapeback.formatter import TranscriptMeta, format_markdown, remember_summary
from tapeback.models import Segment
from tests import fixtures
from tests.fixtures import create_silent_wav

SEGMENTS = [
    Segment(1.0, 2.0, "Ann, shall we start?", speaker="You"),
    Segment(3.0, 9.0, "Boris has the numbers.", speaker="Ann"),
    Segment(9.0, 12.0, "I do.", speaker="Boris"),
]
META = TranscriptMeta("2026-12-26_10-30-00", "attachments/audio/x.wav", 12.0, "en", "gigaam-v4")
FRONT, TITLE, SAID = format_markdown(SEGMENTS, META).partition("# Meeting ")
TRANSCRIPT = TITLE + SAID
BRIEF = "Discussed the project plan and assigned tasks."  # as the endpoint answers
SUMMARY = "\n## Summary\n\nAnn wrote to Boris.\n\n\n---\n"

OWN = {
    "a line": "Ann owes me a call.\n\n",
    "a summary": "## Summary\n\nAnn is late again.\n\n- remember the budget\n\n",
    "a summary and more": "## Summary\n\nAnn is late.\n\n## Notes\n\n- the budget\n\n---\n\n",
    "a summary as tapeback's": "\n## Summary\n\nAnn is late.\n\n\n---\n",
    "a heading like the title": "# Meeting notes\n\n- a good call with Ann\n\n",
    "a heading over a line said": "# Highlights\n\n[00:00:09] **Boris:** I do.\n\n",
    "a template with a length": "# Sync\n\n**Duration:** 1 hour\n\nAnn owes me a call.\n\n",
}


def _without_hash(markdown: str) -> str:
    return re.sub(r'^summary_hash: "[0-9a-f]{8}"\n', "", markdown, count=1, flags=re.MULTILINE)


@pytest.fixture
def note(vault_env) -> Path:
    path = vault_env / "meetings" / "call.md"
    path.parent.mkdir()
    return path


@pytest.fixture(autouse=True)
def _summaries_from_the_endpoint(llm_endpoint, monkeypatch):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen")


@pytest.fixture
def summarize(runner, note, llm_endpoint):
    def invoke() -> str:
        """What the LLM was asked to summarize."""
        result = runner.invoke(cli, ["summarize", str(note)])
        assert result.exit_code == 0, result.output
        return json.loads(llm_endpoint.requests[-1].body)["messages"][1]["content"]

    return invoke


@pytest.mark.parametrize("own", OWN.values(), ids=OWN)
def test_a_summary_written_anew_replaces_the_last_one_alone(note, summarize, own):
    note.write_text(FRONT + own + TRANSCRIPT)

    sent = [summarize(), summarize()]

    assert sent == [TRANSCRIPT, TRANSCRIPT]
    text = _without_hash(note.read_text())
    assert text.count(BRIEF) == 1
    assert text.startswith(FRONT)
    assert text.endswith(f"\n---\n\n{own}{TRANSCRIPT}")


@pytest.mark.parametrize(
    "said",
    [
        {"brief": f"# In short\n\n{BRIEF}\n\n---\n\nAll agreed."},
        {"key_decisions": ["To ship\n# Monday\nAll agreed."]},
        {"action_items": [{"assignee": "You", "action": "Send:\n---\nAll agreed."}]},
    ],
    ids=lambda said: next(iter(said)),
)
def test_a_heading_in_what_the_llm_wrote_is_none_of_the_note(note, summarize, monkeypatch, said):
    """The summary ended there, and the next one left the rest of it below."""
    answer = json.loads(fixtures.VALID_LLM_RESPONSE) | said
    monkeypatch.setattr(fixtures, "VALID_LLM_RESPONSE", json.dumps(answer))
    note.write_text(FRONT + TRANSCRIPT)

    sent = [summarize(), summarize()]

    assert sent == [TRANSCRIPT, TRANSCRIPT]
    assert note.read_text().count("All agreed.") == 1


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("- [ ] **You:** Send", "- [x] **You:** Send"),
        ("- [ ] **You:** Send", "- [ ] **Ann:** Send"),
        ("- [ ] **You:** Send", "- [ ] **You:** Call the bank\n- [ ] **You:** Send"),
        ("instead of MongoDB\n", "instead of MongoDB\n- The budget is 5000\n"),
        ("instead of MongoDB\n", "instead of MongoDB\n\nAnn is against it.\n"),
        ("\n### Key Decisions", "\n### To ask\n\n- the budget\n\n### Key Decisions"),
        (BRIEF, f"{BRIEF} Ann is against it."),
    ],
    ids=["ticked", "another's task", "a task", "a decision", "a line", "a list", "the brief"],
)
def test_a_summary_somebody_has_changed_stays_below_the_new_one(note, summarize, old, new):
    """Also where the change is in the words and not in the form."""
    note.write_text(FRONT + TRANSCRIPT)
    summarize()
    front, rule, below = note.read_text().partition("\n---\n")
    assert old in below
    below = below.replace(old, new, 1)
    note.write_text(front + rule + below)

    summarize()
    summarize()

    assert note.read_text().endswith(rule + below)
    assert note.read_text().count(BRIEF) == 2


@pytest.mark.parametrize("again", ["summarize", "rename"])
def test_empty_lines_and_the_rule_are_nobodys_words(note, summarize, again):
    """An editor moves them about, and somebody has put notes of their own where the rule was."""
    note.write_text(FRONT + TRANSCRIPT)
    summarize()
    mine = "## My notes\n\n- the budget\n\n"
    note.write_text(
        note.read_text()
        .replace("### Key Decisions\n\n", "### Key Decisions\n")
        .replace(f"\n\n---\n\n{TITLE}", f"\n{mine}{TITLE}")
    )
    assert mine in note.read_text()

    if again == "summarize":
        summarize()
        assert note.read_text().count(BRIEF) == 1
    else:
        renamed = rename_speakers(note.read_text(), {"You": "Vera"})
        assert "- [ ] **Vera:** Send the report by Friday\n" in renamed
    assert mine in note.read_text()


@pytest.mark.parametrize("written", ["'{}'", "{}", '"{}" '])
def test_an_editor_may_write_the_property_its_own_way(note, summarize, written):
    note.write_text(FRONT + TRANSCRIPT)
    summarize()
    mark = re.search(r'(?m)^summary_hash: "(\w+)"$', note.read_text())
    assert mark
    note.write_text(note.read_text().replace(mark[0], f"summary_hash: {written.format(mark[1])}"))

    summarize()

    assert (note.read_text().count(BRIEF), note.read_text().count("summary_hash:")) == (1, 1)


@pytest.mark.parametrize("ticked", [True, False], ids=["above a ticked one", "in its place"])
def test_names_stay_in_a_summary_of_ones_own_where_tapebacks_has_changed(ticked):
    """No summary there has the hash any more, and the first of them is not tapeback's for that."""
    mine = "\n## Summary\n\nAnn owes me a call, and Boris the report.\n\n"
    theirs = "\n## Summary\n\nAnn wrote.\n\n### Action Items\n\n- [ ] **Ann:** Write\n\n\n---\n"
    written = remember_summary(FRONT + theirs + TRANSCRIPT, len(FRONT))
    left = theirs.replace("[ ]", "[x]") if ticked else ""
    note = written.replace(theirs, mine + left)

    renamed = rename_speakers(note, {"Ann": "Anya"})

    assert mine in renamed
    assert renamed.count("[x] **Anya:**") == ticked


def test_a_summary_in_the_place_of_the_title_leaves_the_rest_of_the_note(note, summarize):
    """Obsidian shows the name of the file above it anyway."""
    _title, blank, said = TRANSCRIPT.partition("\n\n")
    note.write_text(f"{FRONT}## Summary\n\nWe ship on Monday.{blank}{said}")

    summarize()

    assert note.read_text().endswith(f"## Summary\n\nWe ship on Monday.\n\n{said}")


@pytest.mark.parametrize(
    ("had", "stays"),
    [
        ("\n## Summary\n\nOld.\n\n\n### Key Decisions\n\n- To wait\n\n\n---\n", False),
        ("\n## Summary\n\nOld.\n\n\n### Action Items\n\n- [x] **You:** Wait\n\n\n---\n", True),
        ("\n## Summary\n\nMine, I think.\n\n", True),
    ],
    ids=["as it was written", "ticked", "somebody's own"],
)
def test_in_a_note_of_an_older_version_it_is_told_by_its_form(note, summarize, had, stays):
    """There it was written without a hash, and without a word about the speech model."""
    front = FRONT.replace("stt_model: gigaam-v4\n", "")
    note.write_text(front + had + TRANSCRIPT)

    summarize()

    assert (had in note.read_text()) == stays
    assert note.read_text().count(BRIEF) == 1


@pytest.mark.parametrize("own", OWN.values(), ids=OWN)
def test_names_that_change_places_do_so_in_what_tapeback_wrote(own):
    written = remember_summary(FRONT + SUMMARY + own + TRANSCRIPT, len(FRONT))

    renamed = rename_speakers(written, {"Ann": "Boris", "Boris": "Ann"})

    swapped = TRANSCRIPT.replace("**Ann:**", "**X:**").replace("**Boris:**", "**Ann:**")
    expected = (
        FRONT
        + "\n## Summary\n\nBoris wrote to Ann.\n\n\n---\n"
        + own
        + swapped.replace("**X:**", "**Boris:**")
    )
    assert renamed == remember_summary(expected, len(FRONT))


def test_a_note_without_speakers_is_summarized_whatever_is_under_its_title(note, summarize):
    """One made of a file with a single channel, and `--no-diarize`."""
    alone = [Segment(1.0, 9.0, "The numbers are good."), Segment(9.0, 12.0, "That is all.")]
    front, title, said = format_markdown(alone, META).partition("# Meeting ")
    head, blank, rest = said.partition("\n\n")
    for words in (
        f"{head}{blank}For the board.\n\n{rest}",
        f"{head}{blank}{rest.partition(blank)[2]}",
    ):
        note.write_text(front + title + words)

        assert summarize().endswith("[00:00:01] The numbers are good. That is all.\n")


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes what it likes")
@pytest.mark.parametrize("closed", ["the note", "its folder"])
@pytest.mark.parametrize("command", [["summarize"], ["voices", "learn", "Ann=Anya"]], ids=str)
def test_a_note_that_cannot_be_written_is_refused_before_the_work(
    runner, note, llm_endpoint, command, closed
):
    """The LLM was asked, or the recording diarized, for nothing; and a note made read-only was
    written all the same."""
    audio = note.parents[1] / "attachments" / "audio" / "x.wav"
    audio.parent.mkdir(parents=True)
    create_silent_wav(audio, duration=12.0)
    note.write_text(FRONT + TRANSCRIPT)
    path, mode = (note, 0o444) if closed == "the note" else (note.parent, 0o555)
    path.chmod(mode)

    try:
        result = runner.invoke(cli, [*command[:2], str(note), *command[2:]])
    finally:
        path.chmod(0o755)

    assert (result.exit_code, result.output) == (1, f"Error: Permission denied: {path}\n")
    assert llm_endpoint.requests == []
    assert note.read_text() == FRONT + TRANSCRIPT
