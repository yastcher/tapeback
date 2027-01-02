"""Learning a voice from a note: finding whose voice each of its names is. How the note is read and
the names put in: tests/test_names_in_a_note.py. What the profiles make of it:
tests/test_voice_lessons.py. The names and the notes are made up."""

import numpy as np
import pytest

from tapeback import _learning
from tapeback._learning import (
    hear,
    voices_of_labels,
    worth_learning,
)
from tapeback.models import Diarization, DiarizationSegment, VoiceProfile, VoiceSample
from tapeback.voice_profiles import forget

A = (1.0, 0.0, 0.0)
B = (0.0, 1.0, 0.0)


def _profile(name: str, *vectors: tuple[float, ...]) -> VoiceProfile:
    samples = tuple(
        VoiceSample(vector=vector, session="2026-01-05_10-00-00", speaker=f"SPEAKER_0{i}")
        for i, vector in enumerate(vectors)
    )
    return VoiceProfile(id=f"id-{name}", name=name, samples=samples)


def test_a_name_that_is_not_learned_is_in_the_note_all_the_same():
    """Ann speaks there, and somebody beside her without lines. Boris, called so by a slip, would
    be a second Ann."""
    note = "[00:00:00] **Ann:** The numbers.\n\n[00:00:30] **Speaker 1:** The plan.\n"
    there = Diarization(
        _speech(("SPEAKER_00", 0.0, 24.0), ("SPEAKER_02", 24.0, 30.0), ("SPEAKER_01", 30.0, 50.0)),
        {"SPEAKER_00": A, "SPEAKER_01": B},
        "nemotron",
    )
    typed = {"Speaker 1": "Ann"}

    heard = hear(note, {"Ann": "Ann", "Speaker 1": "Ann"}, typed, there, (), ["You"])

    assert heard.missed["Ann"].two_there
    assert heard.held == {}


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


def test_a_line_put_right_by_hand_does_not_say_whose_the_others_are():
    """The whole side was Ann in a note without diarization, and one line is Cyril's now. Boris
    speaks longest in what is left, and begins it."""
    found, missed = _voices(
        {"Ann": [(0.0, 60.0), (80.0, 100.0)], "Cyril": [(60.0, 80.0)]},
        ("SPEAKER_01", 0.0, 40.0),
        ("SPEAKER_00", 40.0, 60.0),
        ("SPEAKER_02", 60.0, 80.0),
        ("SPEAKER_00", 80.0, 100.0),
        voices={"SPEAKER_00": A, "SPEAKER_01": B, "SPEAKER_02": (0.0, 0.0, 1.0)},
    )

    assert (found, missed) == ({"Cyril": "SPEAKER_02"}, SOMEBODY_ELSE)


def test_a_number_may_stand_for_two_people():
    """Another diarizer took them for one, and who has typed a name for it meant one of them."""
    there = Diarization(
        _speech(("SPEAKER_00", 0.0, 50.0), ("SPEAKER_01", 50.0, 80.0)),
        {"SPEAKER_00": A, "SPEAKER_01": B},
        "nemotron",
    )

    found, missed = voices_of_labels({"Speaker 1": [(0.0, 80.0)]}, {"Speaker 1": "Boris"}, there)

    assert (found, missed) == ({}, {"Speaker 1": SOMEBODY_ELSE["Ann"]})


def test_quick_replies_between_her_sentences_are_not_told_by_her_voice():
    """A timecode has whole seconds, so their lines are mostly hers. They are Boris's, who has
    another label later on, and nobody is two people in the note."""
    note = (
        "[00:00:02] **Speaker 1:** The numbers.\n\n[00:00:08] **Speaker 2:** Yes.\n\n"
        "[00:00:09] **Speaker 1:** They are better.\n\n[00:00:30] **Speaker 3:** The plan.\n"
    )
    there = Diarization(
        _speech(
            ("SPEAKER_00", 2.0, 8.6),
            ("SPEAKER_01", 8.6, 8.9),
            ("SPEAKER_00", 9.1, 30.0),
            ("SPEAKER_02", 30.0, 50.0),
        ),
        {"SPEAKER_00": A, "SPEAKER_02": B},
        "nemotron",
    )
    typed = {"Speaker 1": "Ann", "Speaker 2": "Boris", "Speaker 3": "Boris"}

    heard = hear(note, typed, typed, there, (), ["You"])

    assert heard.held == typed
    assert heard.speakers == {"Speaker 1": "SPEAKER_00", "Speaker 3": "SPEAKER_02"}


def test_my_word_in_her_speech_does_not_take_her_voice_from_her_lines():
    """The note has the rest of what she says under me, and so Boris became another Ann."""
    note = (
        "[00:00:02] **Ann:** It is a long story.\n\n[00:00:08] **You:** Yes, I see.\n\n"
        "[00:00:50] **Speaker 2:** And now I.\n"
    )
    there = Diarization(
        _speech(("SPEAKER_00", 2.0, 50.0), ("SPEAKER_01", 50.0, 75.0)),
        {"SPEAKER_00": A, "SPEAKER_01": B},
        "nemotron",
    )
    typed = {"Speaker 2": "Ann"}

    heard = hear(note, {"Ann": "Ann"} | typed, typed, there, (), ["You"])

    assert heard.held == {}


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
