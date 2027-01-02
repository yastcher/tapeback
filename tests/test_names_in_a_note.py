"""A note read back: its recording, who speaks where, and other names put in (ADR-021). What
somebody has written there themselves: tests/test_own_words.py. The names and the notes are
made up."""

from tapeback._learning import (
    note_recording,
    note_speakers,
    rename_speakers,
)
from tapeback.formatter import TranscriptMeta, format_markdown, remember_summary
from tapeback.models import Segment

NOTE = (
    "---\n"
    "date: 2026-01-05\n"
    'audio: "[[attachments/audio/2026-01-05_10-00-00.wav]]"\n'
    "---\n"
    "\n"
    "## Summary\n"
    "\n"
    "Speaker 2 tests the build; Speaker 20 reviews it.\n"
    "\n"
    "- [ ] **Speaker 2:** Test the build\n"
    "\n"
    "---\n"
    "\n"
    "[00:00:00] **You:** Shall we start?\n"
    "\n"
    "[00:00:04] **Speaker 1:** Yes.\n"
    "\n"
    "[00:00:10] **Speaker 2:** I have the build.\n"
    "\n"
    "[00:00:10] **Speaker 1:** Good.\n"
    "\n"
    "[00:01:00] **Speaker 2:** It passes.\n"
)


def _call_with(ann: str, boris: str) -> str:
    """The note of a recording called Ann, which was cut short."""
    segments = [
        Segment(0.0, 2.0, "I am Ann, and this is Boris.", speaker=ann),
        Segment(5.0, 7.0, "Ann Smith, and not Ann.", speaker="Ann Smith"),
        Segment(9.0, 11.0, "Hello, Ann.", speaker=boris),
    ]
    again = "run `tapeback process attachments/audio/Ann.wav --with Ann` in the vault"
    meta = TranscriptMeta(
        session_name="Ann",
        audio_rel_path="attachments/audio/Ann.wav",
        duration_seconds=11.0,
        language="en",
        stt_model="gigaam-v4",
        run_again=(("Interrupted: this transcript covers only a part of the recording", again),),
    )
    return format_markdown(segments, meta)


def test_a_notes_recording_is_its_audio_field():
    assert note_recording(NOTE) == "attachments/audio/2026-01-05_10-00-00.wav"
    assert note_recording("---\ndate: 2026-01-05\n---\n") is None


def test_a_notes_speakers_hold_the_spans_of_their_lines():
    """From a line's timecode to the next one's, the last to the end given; a line at
    the very time of the next spans nothing."""
    assert note_speakers(NOTE, 75.0) == {
        "You": [(0.0, 4.0)],
        "Speaker 1": [(4.0, 10.0), (10.0, 60.0)],
        "Speaker 2": [(60.0, 75.0)],
    }


def test_a_speaker_is_renamed_wherever_their_label_stands_whole():
    renamed = rename_speakers(NOTE, {"Speaker 2": "Ann"})

    assert "Ann tests the build; Speaker 20 reviews it." in renamed
    assert "- [ ] **Ann:** Test the build" in renamed
    assert "[00:00:10] **Ann:** I have the build." in renamed
    assert "Speaker 2:" not in renamed


def test_a_name_goes_in_as_it_is():
    line = "# Meeting\n[00:00:00] **Speaker 1:** hi"

    assert rename_speakers(line, {"Speaker 1": r"Ann\1"}) == line.replace("Speaker 1", r"Ann\1")
    assert rename_speakers("Speaker 1 left", {"Speaker 1": r"Ann\1"}) == r"Ann\1 left"


def test_what_is_called_after_a_person_and_what_was_said_stay():
    """Scenario: the call is named after the person."""
    assert rename_speakers(_call_with("Ann", "Boris"), {"Ann": "Anya"}) == _call_with(
        "Anya", "Boris"
    )


def test_two_names_change_places_in_one_go():
    renamed = rename_speakers(_call_with("Ann", "Boris"), {"Ann": "Boris", "Boris": "Ann"})

    assert renamed == _call_with("Boris", "Ann")


def test_a_longer_name_is_not_the_shorter_one_with_something_after_it():
    summary = "---\n---\n\n## Summary\n\nAnn Smith asked Ann.\n\n---\n\n# Meeting\n"

    renamed = rename_speakers(summary, {"Ann": "Anya", "Ann Smith": "Annie"})

    expected = summary.replace("Ann Smith asked Ann.", "Annie asked Anya.")
    assert renamed == remember_summary(expected, len("---\n---\n"))


def test_names_somebody_wrote_beside_the_summary_are_their_own():
    last_week = "[00:05:00] **Speaker 3:** The budget is mine.\n"
    own = f"I told Boris that Ann is late, and Speaker 3 is not.\n{last_week}"
    summary = "\n## Summary\n\nAnn promised Boris the report.\n\n---\n"

    renamed = rename_speakers(
        f"---\n---\n{own}{summary}{own}\n# Meeting\n\n**Duration:** 1s | **Language:** en\n",
        {"Ann": "Boris", "Boris": "Ann", "Speaker 3": "Vera"},
    )

    kept = own.replace("Speaker 3 is not", "Vera is not")
    swapped = "\n## Summary\n\nBoris promised Ann the report.\n\n---\n"
    expected = (
        f"---\n---\n{kept}{swapped}{kept}\n# Meeting\n\n**Duration:** 1s | **Language:** en\n"
    )
    assert renamed == remember_summary(expected, len(f"---\n---\n{kept}"))


def test_who_has_a_longer_name_keeps_it_in_the_summary():
    """Nobody typed it: it is on a line of the note."""
    length = "**Duration:** 9s | **Language:** en"
    said = "[00:00:01] **Ann:** Yes.\n\n[00:00:02] **Ann Smith:** No.\n"
    summary = "## Summary\n\nAnn Smith asked Ann.\n\n---\n"
    note = f"---\n---\n\n{summary}\n# Meeting\n\n{length}\n\n{said}"

    renamed = rename_speakers(note, {"Ann": "Boris"})

    assert "\nAnn Smith asked Boris.\n" in renamed
    assert "**Boris:** Yes." in renamed
    assert "**Ann Smith:** No." in renamed


def test_of_a_note_of_0_9_the_half_with_the_speakers_is_read():
    """It had the transcript twice, as You and Other first."""
    note = (
        "# Meeting\n\n**Duration:** 30s | **Language:** en\n\n## Transcript\n\n"
        "[00:00:01] **Other:** Yes.\n\n[00:00:20] **You:** No.\n\n---\n\n## Diarized Transcript\n\n"
        "[00:00:01] **Speaker 1:** Yes.\n\n[00:00:20] **You:** No.\n"
    )

    assert note_speakers(note, 30.0) == {"Speaker 1": [(1.0, 20.0)], "You": [(20.0, 30.0)]}


def test_a_note_without_front_matter_is_renamed_as_any_other():
    note = "# Meeting\n\n[00:00:01] **Ann:** Hello.\n"

    assert rename_speakers(note, {"Ann": "Anya"}) == note.replace("Ann", "Anya")


def test_a_note_with_a_title_of_ones_own_is_renamed_as_any_other():
    note = _call_with("Ann", "Boris").replace("# Meeting", "# The budget,")

    assert rename_speakers(note, {"Ann": "Anya"}) == _call_with("Anya", "Boris").replace(
        "# Meeting", "# The budget,"
    )


def test_a_line_past_the_first_hour_starts_where_its_timecode_says():
    note = "[01:02:03] **Ann:** Late.\n\n[02:00:00] **Boris:** Later.\n"

    assert note_speakers(note, 7300.0) == {"Ann": [(3723.0, 7200.0)], "Boris": [(7200.0, 7300.0)]}
