"""Speech nobody is heard in: short matched runs still fold on both sides of an anonymous room word,
and a phrase without times of words is of the nearest speaker on a call alone.
"""

import pytest

from tapeback.diarizer import assign_speakers
from tapeback.models import DiarizationSegment, Segment, Word
from tests.fake_pyannote import by_pyannote


def test_an_unmatched_word_preserves_folding_on_each_side():
    words = [
        Word(start=0, end=1.2, word=" Book the", probability=1),
        Word(start=1.2, end=1.4, word=" big", probability=1),
        Word(start=1.4, end=2.5, word=" room for Friday.", probability=1),
        Word(start=2.5, end=2.7, word=" Okay.", probability=1),
        Word(start=2.7, end=3.9, word=" Send the", probability=1),
        Word(start=3.9, end=4.1, word=" next", probability=1),
        Word(start=4.1, end=5.3, word=" draft.", probability=1),
    ]
    segment = Segment(start=0, end=5.3, text="".join(word.word for word in words), words=words)
    turns = [
        DiarizationSegment(start=0, end=1.2, speaker="A"),
        DiarizationSegment(start=1.2, end=1.4, speaker="B"),
        DiarizationSegment(start=1.4, end=2.5, speaker="A"),
        DiarizationSegment(start=2.7, end=3.9, speaker="B"),
        DiarizationSegment(start=3.9, end=4.1, speaker="A"),
        DiarizationSegment(start=4.1, end=5.3, speaker="B"),
    ]

    result = assign_speakers([segment], by_pyannote(turns), room=True)

    assert [(s.start, s.end, s.speaker, s.text) for s in result] == [
        (0, 2.5, "Room 1", "Book the big room for Friday."),
        (2.5, 2.7, "Room", "Okay."),
        (2.7, 5.3, "Room 2", "Send the next draft."),
    ]


@pytest.mark.parametrize(("room", "label"), [(False, "Speaker 1"), (True, "Room")])
def test_a_phrase_nobody_is_heard_in_is_of_the_nearest_on_a_call_alone(room, label):
    turns = by_pyannote([DiarizationSegment("SPEAKER_00", 3.0, 4.0)])

    (said,) = assign_speakers([Segment(0.0, 2.0, "Right.")], turns, room=room)

    assert said.speaker == label
