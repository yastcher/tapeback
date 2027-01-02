"""Where the rule of copied sound begins and ends (ADR-025), on sounds made for it. The calls it is
for are in tests/test_crosstalk.py."""

import numpy as np
import pytest

from tapeback._crosstalk import Channel, _came_over, drop_crosstalk
from tapeback.models import Segment, Word
from tests.fake_engine.tones import voice

RATE = 8000
FOUR = "one two three four"


def _channel(*said: tuple[float, str, str], late: float = 0.0) -> Channel:
    """(from, who, words): a word every half a second, which the model may hear `late`."""
    sound = np.zeros(20 * RATE)
    phrases = []
    for start, who, text in said:
        spoken = text.split()
        begins = [start + late + number / 2 for number in range(len(spoken))]
        words = [
            Word(at, at + 0.4, f" {word}", 0.9) for at, word in zip(begins, spoken, strict=True)
        ]
        phrases.append(Segment(words[0].start, words[-1].end, text, words))
        first, length = int(start * RATE), len(spoken) * RATE // 2
        sound[first : first + length] += 0.3 * voice(who, RATE)[:length]
    return Channel(phrases, (sound * 32767).astype(np.int16))


def _left(mic: Channel, monitor: Channel) -> tuple[list[str], list[str]]:
    """What stays of each side."""
    mine, theirs = drop_crosstalk(mic, monitor, RATE, print)
    return [phrase.text.strip() for phrase in mine], [phrase.text.strip() for phrase in theirs]


@pytest.mark.parametrize(
    ("later", "stays"), [(-0.02, [FOUR]), (0.0, []), (0.02, []), (0.49, []), (0.6, [FOUR])]
)
def test_the_microphone_hears_the_loudspeakers_after_the_call(later, stays):
    """Before it there is only what the call itself gives back of the user at once."""
    mic, monitor = _channel((5 + later, "Ann", FOUR)), _channel((5, "Ann", FOUR))

    assert _left(mic, monitor) == (stays, [FOUR])


@pytest.mark.parametrize(("later", "stays"), [(0.02, [FOUR]), (0.11, []), (2.4, []), (2.6, [FOUR])])
def test_the_call_brings_a_voice_back_over_the_network(later, stays):
    mic, monitor = _channel((5, "Me", FOUR)), _channel((5 + later, "Me", FOUR))

    assert _left(mic, monitor) == ([FOUR], stays)


def test_the_delay_is_the_one_most_of_the_call_names():
    """What Ann says over the first phrase is no copy of it, and is like it at some delay, too."""
    more = "five six seven eight"
    mic = _channel((2, "Me", "a first one"), (7, "Me", FOUR), (12, "Me", more))
    monitor = _channel((2.5, "Ann", "and mine"), (9, "Me", FOUR), (14, "Me", more))

    assert _left(mic, monitor) == (["a first one", FOUR, more], ["and mine"])


@pytest.mark.parametrize(("late", "stays"), [(0.5, []), (0.55, [FOUR])])
def test_a_model_may_place_a_copy_a_little_off(late, stays):
    mic, monitor = _channel((5, "Ann", FOUR), late=late), _channel((5, "Ann", FOUR))

    assert _left(mic, monitor) == (stays, [FOUR])


def test_a_program_that_lets_you_hear_yourself_does_not_take_your_words():
    """The call has your voice right after the microphone does, and the microphone the loudspeakers
    right after the call."""
    hers = [(8.0, "Ann", "five six seven eight"), (12.0, "Ann", "nine ten")]
    mic = _channel((3.0, "Me", FOUR), *((at + 0.02, who, text) for at, who, text in hers))

    mine, _theirs = _left(mic, _channel((3.02, "Me", FOUR), *hers))

    assert mine == [FOUR]


def test_a_sound_that_repeats_itself_is_not_lost_from_both_sides():
    """A line that stutters is later than itself whichever channel is asked."""
    stutter = np.resize(voice("Ann", RATE)[: RATE // 5], 2 * RATE)
    channels = []
    for later in (0.02, 0.0):
        said = _channel((5 + later, "Ann", FOUR))
        sound = np.zeros(20 * RATE)
        sound[int((5 + later) * RATE) :][: 2 * RATE] = stutter
        channels.append(Channel(said.phrases, (0.3 * sound * 32767).astype(np.int16)))

    assert _left(*channels) == ([], [FOUR])


def test_a_word_heard_as_another_goes_with_its_phrase():
    mic = _channel((5, "Ann", "one too three for"))

    assert _left(mic, _channel((5, "Ann", FOUR))) == ([], [FOUR])


def test_in_a_script_without_spaces_an_answer_is_an_answer_too():
    """Whisper gives such a language a word for each character: a repeated day is three of them."""
    mic, monitor = (
        _channel((5, "Me", "\u661f \u671f \u4e94")),
        _channel((7, "Ann", "\u661f \u671f \u4e94")),
    )

    assert _left(mic, monitor) == (["\u661f \u671f \u4e94"], ["\u661f \u671f \u4e94"])


def test_text_without_word_times_is_not_compared():
    """A cloud model's: nothing says where in the upload a word stands."""
    copy = _channel((5, "Ann", FOUR))
    text = Channel([Segment(5.0, 7.0, FOUR)], copy.sound)

    assert _left(text, copy) == ([FOUR], [FOUR])


@pytest.mark.parametrize(
    ("same", "shares", "gone"),
    [
        ([1], [0.3], [1]),
        ([1], [0.299], [0]),
        ([0], [0.5], [1]),
        ([0], [0.499], [0]),
        ([1, 1, 0, 1], [0.3, 0.3, 0.1, 0.0], [1, 1, 0, 1]),
        ([1, 1, 1, 1, 1], [0.3, 0.3, 0.0, 0.0, 0.0], [1, 1, 0, 0, 0]),
        ([1, 1, 1], [0.3, 0.0, 0.0], [0, 0, 0]),
        ([1, 1], [0.3, 0.0], [1, 1]),
    ],
    ids=[
        "a word heard here and there",
        "too little of its sound",
        "a word heard as another",
        "too little of that",
        "half of a phrase takes its other copies along",
        "less than half goes alone",
        "one word of three is chance",
        "one of two is half",
    ],
)
def test_which_words_of_a_phrase_came_over(same, shares, gone):
    assert _came_over([bool(s) for s in same], shares) == [bool(g) for g in gone]
