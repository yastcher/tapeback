"""An echo is not a person (ADR-023): a label with hardly a word of its own, under which the other
channel is much louder."""

import pytest

from tapeback.diarizer import Louder, assign_speakers, drop_echo, likely_echoes
from tapeback.models import Diarization, DiarizationSegment, Segment, Word
from tests.fake_pyannote import by_pyannote


def _word(start: float, end: float, text: str) -> Word:
    return Word(start=start, end=end, word=f" {text}", probability=0.9)


def _segment(*words: Word) -> Segment:
    text = "".join(word.word for word in words)
    return Segment(start=words[0].start, end=words[-1].end, text=text, words=list(words))


def _talk(start: float, end: float, text: str) -> Segment:
    """Its words one after another, as long as each other."""
    said = text.split()
    share = (end - start) / len(said)
    times = [start + number * share for number in range(len(said) + 1)]
    return _segment(*map(_word, times, times[1:], said))


def _drop(segments, turns, louder: Louder | None):
    """What is left: the lines under their speakers, and what was said about the rest.
    `louder` tells how many times louder the other channel is."""
    said: list[str] = []
    kept, left = drop_echo(segments, Diarization(turns, {}, "nemotron"), louder, said.append)
    return [(s.speaker, s.text.strip()) for s in assign_speakers(kept, left)], said


# A person for ten seconds, a second voice for ten, the person again: a word in two seconds is
# slow, and still a person's.
TURNS = [
    DiarizationSegment("SPEAKER_00", 0.0, 10.0),
    DiarizationSegment("SPEAKER_01", 10.0, 20.0),
    DiarizationSegment("SPEAKER_00", 20.0, 30.0),
]
ONE, THREE = "one two three four five", "six seven eight nine ten"
SPEECH = [_talk(0.0, 9.0, ONE), _talk(20.0, 30.0, THREE)]


@pytest.mark.parametrize(
    ("words", "louder", "echo"),
    [(4, 4.0, True), (5, 4.0, False), (6, 4.0, False), (4, 4.1, True), (4, 3.9, False)],
)
def test_an_echo_has_few_words_and_sounds_under_a_louder_channel(words, louder, echo):
    """SPEAKER_01 says this many words in ten seconds, and the microphone is this much louder."""
    two = " ".join(["two"] * words)
    middle = _talk(10.0, 20.0, two)  # from where the person's turn ends

    lines, said = _drop([SPEECH[0], middle, SPEECH[1]], TURNS, lambda _spans: louder)

    assert lines == [
        ("Speaker 1", ONE),
        *([] if echo else [("Speaker 2", two)]),
        ("Speaker 1", THREE),
    ]
    assert said == (
        [
            "Left out SPEAKER_01 as an echo: 0.40 words a second over 10 s, and the other "
            "channel is 4 times louder meanwhile."
        ]
        if echo
        else []
    )


# The user talks for a minute and their voice echoes; Ann answers over it, then talks herself.
OVER_THE_ECHO = [
    DiarizationSegment("SPEAKER_00", 0.0, 60.0),
    DiarizationSegment("SPEAKER_01", 10.0, 16.0),
    DiarizationSegment("SPEAKER_01", 25.0, 29.0),
    DiarizationSegment("SPEAKER_01", 70.0, 74.0),
]
THANKS = "thank you all for coming and see you on Friday"
MINE = _talk(70.0, 74.0, THANKS)


def test_an_answer_over_the_echo_stays_with_who_gave_it():
    """Her words lie inside the echo's turn too, and it began first. They would do for the fifty
    seconds it sounds alone, and still are not its own."""
    no, never = " ".join(["no"] * 15), " ".join(["never"] * 10)
    segments = [
        _talk(10.0, 16.0, no),
        _talk(25.0, 29.0, never),
        _segment(_word(40.0, 41.0, "scrap")),
        MINE,
    ]

    lines, said = _drop(segments, OVER_THE_ECHO, lambda _spans: 12.0)

    assert lines == [("Speaker 1", no), ("Speaker 1", never), ("Speaker 1", THANKS)]
    assert len(said) == 1


def test_somebody_heard_only_over_the_echo_is_a_person():
    """Nearly all she says lies inside the echo's turn. With the echo set aside it is hers."""
    turns = [
        DiarizationSegment("SPEAKER_00", 0.0, 16.0),
        DiarizationSegment("SPEAKER_01", 10.0, 20.0),
    ]
    over_it = _talk(10.0, 16.0, "no I never said")
    hers = _segment(*(over_it.words or []), _word(18.0, 19.0, "that"))

    lines, said = _drop([hers], turns, lambda _spans: 5.0)

    assert lines == [("Speaker 1", "no I never said that")]
    assert said == [
        "Left out SPEAKER_00 as an echo: 0.00 words a second over 10 s, and the other channel "
        "is 5 times louder meanwhile."
    ]


def test_a_loud_word_the_engine_gave_to_the_echo_stays():
    """The engine missed the answer. Whoever gave it is louder there than the user is here."""

    def louder(spans):
        return 0.7 if spans == [answer] else 12.0

    answer = _word(45.0, 45.5, "no")
    segments = [
        _segment(_word(40.0, 41.0, "scrap")),
        _segment(answer),
        MINE,
    ]

    lines, _said = _drop(segments, OVER_THE_ECHO, louder)

    assert lines == [("Speaker 1", "no"), ("Speaker 1", THANKS)]


@pytest.mark.parametrize(("louder", "stays"), [(1.0, True), (1.1, False)])
def test_a_word_of_the_echo_goes_when_the_other_channel_is_louder(louder, stays):
    scrap = _word(40.0, 41.0, "scrap")
    lines, _said = _drop(
        [_segment(scrap), MINE],
        OVER_THE_ECHO,
        lambda spans: louder if spans == [scrap] else 12.0,
    )

    assert [text for _, text in lines] == ["scrap", THANKS][0 if stays else 1 :]


def test_a_word_without_a_length_is_the_echos_too():
    """Whisper gives one in a hundred none."""
    segments = [_segment(_word(40.0, 40.0, "scrap")), MINE]

    lines, _said = _drop(segments, OVER_THE_ECHO, lambda _spans: 12.0)

    assert lines == [("Speaker 1", THANKS)]


def test_the_echo_of_a_long_talk_goes_though_it_is_heard_most():
    """The user talks for forty minutes and is thanked: an echo's scraps outlast the thanks."""
    turns = [
        DiarizationSegment("SPEAKER_00", 0.0, 2400.0),
        DiarizationSegment("SPEAKER_01", 2401.0, 2401.5),
    ]
    segments = [
        _talk(100.0, 172.0, "scraps " * 40),
        _segment(_word(2401.0, 2401.5, "thanks")),
    ]

    lines, _said = _drop(segments, turns, lambda _spans: 12.0)

    assert lines == [("Speaker 1", "thanks")]


def test_nobody_is_left_when_only_the_echo_is_there():
    """The other side only listened."""
    turns = [DiarizationSegment("SPEAKER_00", 0.0, 100.0)]

    lines, _said = _drop([_segment(_word(50.0, 52.0, "scrap"))], turns, lambda _spans: 12.0)

    assert lines == []


def test_a_label_without_a_word_goes_without_a_line():
    """Nothing of the note changes, and a word between turns must not land on it."""
    between = _segment(_word(10.2, 10.6, "so"))
    turns = [TURNS[0], DiarizationSegment("SPEAKER_01", 11.0, 19.0), TURNS[2]]

    lines, said = _drop([SPEECH[0], between, SPEECH[1]], turns, lambda _spans: 1.0)

    assert lines == [("Speaker 1", ONE), ("Speaker 1", "so"), ("Speaker 1", THREE)]
    assert said == []


@pytest.mark.parametrize(("louder", "unsure"), [(3.9, 0.25), (4.0, 0.0)])
def test_a_person_without_a_word_leaves_a_doubt_whose_speech_it_was(louder, unsure):
    """An echo leaves none: it is nobody."""
    silent = DiarizationSegment("SPEAKER_01", 10.0, 15.0)
    turns = [TURNS[0], silent, DiarizationSegment("SPEAKER_00", 20.0, 25.0)]

    def times(spans):
        return louder if spans == [silent] else 1.0

    _, left = drop_echo([SPEECH[0]], Diarization(turns, {}, "nemotron"), times, print)

    assert (left.segments, left.unsure) == ([turns[0], turns[2]], unsure)


def test_a_mono_recording_has_no_echo():
    """There is no other channel to be louder."""
    middle = _segment(_word(12.0, 12.5, "hm"))

    lines, said = _drop([SPEECH[0], middle, SPEECH[1]], TURNS, None)

    assert lines == [("Speaker 1", ONE), ("Speaker 2", "hm"), ("Speaker 1", THREE)]
    assert said == []


def test_the_words_of_an_echo_leave_the_rest_of_their_segment():
    """Whisper put the person's last word and the echo's in one segment."""
    mixed = _segment(*(SPEECH[0].words or []), _word(12.0, 12.5, "echo"))

    kept, _ = drop_echo(
        [mixed, SPEECH[1]], Diarization(TURNS, {}, "nemotron"), lambda _spans: 12.0, print
    )

    assert [(s.text, [w.word.strip() for w in s.words or []]) for s in kept] == [
        (ONE, ONE.split()),
        (f" {THREE}", THREE.split()),
    ]


def test_segments_without_word_times_count_by_their_text():
    segments = [
        Segment(start=0.0, end=9.0, text=ONE),
        Segment(start=12.0, end=12.5, text="two"),
        Segment(start=20.0, end=30.0, text=THREE),
    ]

    lines, _said = _drop(segments, TURNS, lambda _spans: 12.0)

    assert lines == [("Speaker 1", ONE), ("Speaker 1", THREE)]


@pytest.mark.parametrize(("louder", "echoes"), [(3.9, set()), (4.0, {"SPEAKER_01"})])
def test_without_words_an_echo_is_told_by_the_louder_channel_alone(louder, echoes):
    """`voices learn` has the note's lines and no words."""

    def times(spans):
        return louder if spans == [TURNS[1]] else 1.2

    assert likely_echoes(TURNS, times) == echoes


def test_pyannotes_speakers_pass_as_they_are():
    segments = [SPEECH[0], _segment(_word(12.0, 12.1, "two")), SPEECH[1]]
    found = by_pyannote(TURNS)

    assert drop_echo(segments, found, lambda _spans: 12.0, print) == (segments, found)


@pytest.mark.parametrize(
    ("start", "speaker"), [(4.2, "Speaker 1"), (5.5, "Speaker 1"), (7.0, "Speaker 2")]
)
def test_a_word_between_two_turns_goes_to_the_nearer(start, speaker):
    """Halfway between them, to the first."""
    turns = [
        DiarizationSegment("SPEAKER_00", 0.0, 4.0),
        DiarizationSegment("SPEAKER_01", 8.0, 12.0),
    ]
    words = [_word(0.0, 4.0, "one"), _word(start, start + 1.0, "so"), _word(8.0, 12.0, "two")]

    labeled = assign_speakers([_segment(w) for w in words], Diarization(turns, {}, "nemotron"))

    assert [s.speaker for s in labeled] == ["Speaker 1", speaker, "Speaker 2"]


def test_a_word_said_over_somebody_goes_to_whoever_began_first():
    """Both turns hold the whole word: the first in the list has it."""
    turns = [DiarizationSegment("SPEAKER_01", 0.0, 8.0), DiarizationSegment("SPEAKER_00", 5.0, 9.0)]
    segment = _segment(_word(0.0, 4.0, "first"), _word(6.0, 7.0, "both"), _word(8.1, 8.9, "last"))

    labeled = assign_speakers([segment], Diarization(turns, {}, "nemotron"))

    assert [(s.speaker, s.text) for s in labeled] == [
        ("Speaker 1", "first both"),
        ("Speaker 2", "last"),
    ]
