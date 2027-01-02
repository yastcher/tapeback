"""Learning a voice from a note: reading the note back, finding whose voice each name is, and
putting the names in. What the profiles make of it: tests/test_voice_lessons.py. The names and the
notes are made up."""

import numpy as np
import pytest

from tapeback import _learning
from tapeback._learning import (
    note_recording,
    note_speakers,
    rename_speakers,
    voices_of_labels,
    worth_learning,
)
from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Diarization, DiarizationSegment, Segment, VoiceProfile, VoiceSample
from tapeback.voice_profiles import forget

A = (1.0, 0.0, 0.0)
B = (0.0, 1.0, 0.0)


def _profile(name: str, *vectors: tuple[float, ...]) -> VoiceProfile:
    samples = tuple(
        VoiceSample(vector=vector, session="2026-01-05_10-00-00", speaker=f"SPEAKER_0{i}")
        for i, vector in enumerate(vectors)
    )
    return VoiceProfile(id=f"id-{name}", name=name, samples=samples)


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

    assert renamed == summary.replace("Ann Smith asked Ann.", "Annie asked Anya.")


def _speech(*turns: tuple[str, float, float]) -> list[DiarizationSegment]:
    return [DiarizationSegment(speaker=s, start=a, end=b) for s, a, b in turns]


def _voices(spans, *turns, voices=None, unnamed=()):
    """Whose voices the labels are, all but the unnamed ones people's names."""
    there = Diarization(
        _speech(*turns),
        {"SPEAKER_00": A, "SPEAKER_01": B} if voices is None else voices,
        "nemotron",
    )
    names = {label: label for label in spans if label not in unnamed}
    return voices_of_labels(spans, names, there, ours={"You", "Room 1"})


def test_a_name_takes_the_voice_heard_most_in_their_lines():
    found, missed = _voices(
        {"Ann": [(0.0, 10.0)], "Boris": [(10.0, 20.0)]},
        ("SPEAKER_00", 0.0, 8.0),
        ("SPEAKER_01", 8.0, 20.0),
    )

    assert (found, missed) == ({"Ann": "SPEAKER_00", "Boris": "SPEAKER_01"}, {})


@pytest.mark.parametrize(("nudge", "learned"), [(0, True), (1, False)], ids=["at", "above"])
def test_a_name_is_learned_from_the_majority_share(monkeypatch, nudge, learned):
    share = 6.0 / 10.0  # SPEAKER_00's share of the speech heard in Ann's lines
    monkeypatch.setattr(_learning, "LEARN_MAJORITY", np.nextafter(share, 2) if nudge else share)

    found, _ = _voices(
        {"Ann": [(0.0, 10.0)], "Speaker 2": [(10.0, 20.0)]},
        ("SPEAKER_00", 0.0, 6.0),
        ("SPEAKER_01", 6.0, 20.0),
        unnamed=["Speaker 2"],
    )

    assert found == ({"Ann": "SPEAKER_00"} if learned else {})


def test_a_name_whose_lines_hold_no_speech_is_not_learned():
    found, missed = _voices({"Ann": [(30.0, 40.0)]}, ("SPEAKER_00", 0.0, 8.0))

    assert (found, missed) == ({}, {"Ann": "no one voice holds most of their lines"})


def test_a_speaker_without_a_voice_is_not_learned():
    found, missed = _voices({"Ann": [(0.0, 10.0)]}, ("SPEAKER_00", 0.0, 10.0), voices={})

    assert (found, missed) == ({}, {"Ann": "they spoke too little by themselves for a voice"})


def test_two_names_on_one_voice_learn_neither():
    """The note says two people where the diarization heard one: no telling which."""
    found, missed = _voices(
        {"Ann": [(0.0, 10.0)], "Boris": [(10.0, 20.0)], "Cleo": [(20.0, 30.0)]},
        ("SPEAKER_00", 0.0, 20.0),
        ("SPEAKER_01", 20.0, 30.0),
    )

    assert found == {"Cleo": "SPEAKER_01"}
    assert missed == {
        "Ann": "their lines are the same voice as another name's",
        "Boris": "their lines are the same voice as another name's",
    }


def test_one_person_under_two_labels_is_learned_from_both():
    """The note's diarizer heard Ann as two, and today's as one."""
    there = Diarization(_speech(("SPEAKER_00", 0.0, 20.0)), {"SPEAKER_00": A}, "nemotron")

    found, missed = voices_of_labels(
        {"Speaker 1": [(0.0, 10.0)], "Speaker 2": [(10.0, 20.0)]},
        {"Speaker 1": "Ann", "Speaker 2": "Ann"},
        there,
    )

    assert (found, missed) == ({"Speaker 1": "SPEAKER_00", "Speaker 2": "SPEAKER_00"}, {})


@pytest.mark.parametrize(("elsewhere", "learned"), [(9.9, True), (10.0, False), (10.1, False)])
def test_a_voice_belongs_to_the_lines_it_is_heard_longest_in(elsewhere, learned):
    """Speaker 1 has no name yet, and the voice may be theirs."""
    end = 10.0 + elsewhere

    found, missed = _voices(
        {"Ann": [(0.0, 10.0)], "Speaker 1": [(10.0, end)]},
        ("SPEAKER_00", 0.0, end),
        unnamed=["Speaker 1"],
    )

    assert found == ({"Ann": "SPEAKER_00"} if learned else {})
    assert missed == (
        {} if learned else {"Ann": "the voice in their lines is heard longer in Speaker 1's"}
    )


def test_a_line_that_hears_the_voice_in_passing_does_not_take_it():
    """The note's last line lasts to the end of the call, whoever went on talking after it."""
    found, _ = _voices(
        {"Ann": [(0.0, 10.0)], "Speaker 2": [(10.0, 51.0)]},
        ("SPEAKER_00", 0.0, 30.0),
        ("SPEAKER_01", 30.0, 51.0),
        unnamed=["Speaker 2"],
    )

    assert found == {"Ann": "SPEAKER_00"}


SOMEBODY_ELSE = {"Ann": "somebody else speaks in their lines too, and has none of their own"}


@pytest.mark.parametrize(("nudge", "learned"), [(0, False), (1, True)], ids=["at", "above"])
def test_a_second_voice_without_lines_of_its_own_may_be_hers(monkeypatch, nudge, learned):
    share = 2.0 / 20.0
    monkeypatch.setattr(_learning, "MINOR_SPEECH_SHARE", np.nextafter(share, 2) if nudge else share)

    found, missed = _voices(
        {"Ann": [(0.0, 20.0)]}, ("SPEAKER_00", 0.0, 18.0), ("SPEAKER_01", 18.0, 20.0)
    )

    assert found == ({"Ann": "SPEAKER_00"} if learned else {})
    assert missed == ({} if learned else SOMEBODY_ELSE)


def test_several_of_them_count_together():
    found, missed = _voices(
        {"Ann": [(0.0, 100.0)]},
        ("SPEAKER_00", 0.0, 94.0),
        ("SPEAKER_01", 94.0, 97.0),
        ("SPEAKER_02", 97.0, 100.0),
    )

    assert (found, missed) == ({}, SOMEBODY_ELSE)


@pytest.mark.parametrize("label", ["Speaker 2", "You", "Room 1"])
def test_a_voice_heard_longer_in_other_lines_is_not_the_second_one_here(label):
    """Somebody talks on after their line has ended, or it is the user's own echo."""
    found, _ = _voices(
        {"Ann": [(0.0, 20.0)], label: [(20.0, 40.0)]},
        ("SPEAKER_00", 0.0, 15.0),
        ("SPEAKER_01", 15.0, 20.0),
        ("SPEAKER_00", 20.0, 32.0),
        ("SPEAKER_01", 32.0, 40.0),
        unnamed=[label],
    )

    assert found == {"Ann": "SPEAKER_00"}


def test_nor_is_one_whose_lines_these_pass_by():
    """Boris has a line of his own, and goes on through Ann's last one."""
    found, _ = _voices(
        {"Boris": [(0.0, 5.0)], "Ann": [(5.0, 60.0)]},
        ("SPEAKER_01", 0.0, 15.0),
        ("SPEAKER_00", 15.0, 60.0),
    )

    assert found == {"Ann": "SPEAKER_00", "Boris": "SPEAKER_01"}


def test_a_voice_in_my_own_lines_has_none_of_its_own():
    """Boris answers me without a word the model knows, and speaks longer in Ann's lines."""
    found, missed = _voices(
        {"You": [(0.0, 10.0)], "Ann": [(10.0, 50.0)]},
        ("SPEAKER_01", 0.0, 5.0),
        ("SPEAKER_00", 10.0, 40.0),
        ("SPEAKER_01", 40.0, 50.0),
        unnamed=["You"],
    )

    assert (found, missed) == ({}, SOMEBODY_ELSE)


@pytest.mark.parametrize(("nudge", "learned"), [(0, True), (1, False)], ids=["at", "above"])
def test_one_person_may_sound_like_two(monkeypatch, nudge, learned):
    """Ann has taken her headset off, and the diarizer hears another voice."""
    monkeypatch.setattr(_learning, "LIKELY_SIMILARITY", np.nextafter(0.6, 2) if nudge else 0.6)

    found, _ = _voices(
        {"Ann": [(0.0, 20.0)]},
        ("SPEAKER_00", 0.0, 12.0),
        ("SPEAKER_01", 12.0, 20.0),
        voices={"SPEAKER_00": A, "SPEAKER_01": (0.6, 0.8, 0.0)},
    )

    assert found == ({"Ann": "SPEAKER_00"} if learned else {})


def _too_little(seconds: int) -> str:
    return (
        f"their voice is made of {seconds} s of speech with nobody else talking, and a voice to "
        "remember takes 15"
    )


@pytest.mark.parametrize(("alone", "why"), [(14.9, _too_little(14)), (15.0, None), (15.1, None)])
def test_a_voice_to_remember_takes_fifteen_seconds_of_their_own_speech(alone, why):
    """The speech Boris talks over does not count: his voice is in it."""
    turns = _speech(("SPEAKER_00", 0.0, alone + 5.0), ("SPEAKER_01", alone, alone + 5.0))

    learned, scraps = worth_learning({"Ann": "SPEAKER_00"}, turns)

    assert learned == ({} if why else {"Ann": "SPEAKER_00"})
    assert scraps == ({"Ann": why} if why else {})


def test_replies_too_short_for_a_voice_do_not_count():
    """One sentence and five replies of 1.9 s: fifteen seconds of speech, a voice of six."""
    replies = [("SPEAKER_00", 10.0 * i, 10.0 * i + 1.9) for i in range(1, 6)]

    learned, scraps = worth_learning(
        {"Ann": "SPEAKER_00"}, _speech(("SPEAKER_00", 0.0, 6.0), *replies)
    )

    assert (learned, scraps) == ({}, {"Ann": _too_little(6)})


@pytest.mark.parametrize("name", ["Ann", "ann"], ids=["as it is kept", "in other letters"])
def test_forgetting_a_person_takes_every_profile_of_their_name(name):
    ann, boris = _profile("Ann", A), _profile("Boris", B)

    assert forget([ann, boris, ann], name) == ([boris], [ann, ann])


def test_a_line_past_the_first_hour_starts_where_its_timecode_says():
    note = "[01:02:03] **Ann:** Late.\n\n[02:00:00] **Boris:** Later.\n"

    assert note_speakers(note, 7300.0) == {"Ann": [(3723.0, 7200.0)], "Boris": [(7200.0, 7300.0)]}


def test_a_line_that_only_touches_a_turn_holds_none_of_its_speech():
    found, missed = _voices({"Ann": [(8.0, 10.0)]}, ("SPEAKER_00", 0.0, 8.0))

    assert (found, missed) == ({}, {"Ann": "no one voice holds most of their lines"})


def test_half_a_second_of_speech_is_enough_to_tell_whose_it_is():
    found, _ = _voices({"Ann": [(0.0, 0.5)]}, ("SPEAKER_00", 0.0, 0.5))

    assert found == {"Ann": "SPEAKER_00"}


def test_every_turn_of_a_voice_in_a_names_lines_counts():
    """SPEAKER_00 speaks 3 s and 2 s of Ann's lines, SPEAKER_01 4 s in between."""
    found, _ = _voices(
        {"Ann": [(0.0, 9.0)], "Speaker 2": [(9.0, 14.0)]},
        ("SPEAKER_00", 0.0, 3.0),
        ("SPEAKER_01", 3.0, 7.0),
        ("SPEAKER_00", 7.0, 9.0),
        ("SPEAKER_01", 9.0, 14.0),
        unnamed=["Speaker 2"],
    )

    assert found == {"Ann": "SPEAKER_00"}
