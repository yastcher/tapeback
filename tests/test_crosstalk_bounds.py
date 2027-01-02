"""Where the rule of copied sound begins and ends (ADR-025), on sounds made for it. The calls it is
for are in tests/test_crosstalk.py."""

import numpy as np
import pytest

from tapeback._crosstalk import Channel, _came_over, drop_crosstalk
from tapeback.models import Segment, Word
from tests.fake_engine.tones import voice

RATE = 8000
FOUR = "one two three four"
HERS = (12.0, "Ann", "five six seven eight")


def _channel(
    *said: tuple[float, str, str], late: float = 0.0, seconds: int = 20, rate: int = RATE
) -> Channel:
    """(from, who, words): a word every half a second, which the model may hear `late`."""
    sound = np.zeros(seconds * rate, dtype=np.float32)
    phrases = []
    for start, who, text in said:
        spoken = text.split()
        begins = [start + late + number / 2 for number in range(len(spoken))]
        words = [
            Word(at, at + 0.4, f" {word}", 0.9) for at, word in zip(begins, spoken, strict=True)
        ]
        phrases.append(Segment(words[0].start, words[-1].end, text, words))
        first, length = round(start * rate), len(spoken) * rate // 2
        sound[first : first + length] += 0.3 * voice(who, rate)[:length]
    return Channel(phrases, (sound * 32767).astype(np.int16))


def _left(mic: Channel, monitor: Channel, rate: int = RATE) -> list[str]:
    """What stays of the microphone's side."""
    return [phrase.text.strip() for phrase in drop_crosstalk(mic, monitor, rate, print)]


def _heard(channel: Channel, sound: np.ndarray, *, noise: float = 0.0) -> Channel:
    """The same words in another sound of them."""
    sound = sound + np.random.default_rng(5).normal(0, 1, len(sound)) * noise
    return Channel(channel.phrases, sound.astype(np.int16))


@pytest.mark.parametrize(
    ("later", "stays"),
    [(-0.0025, []), (0.0, []), (0.02, []), (0.99, []), (1.1, [FOUR])],
)
def test_the_microphone_hears_the_loudspeakers_after_the_call(later, stays):
    """Or within the way between two microphones."""
    mic, monitor = _channel((5 + later, "Ann", FOUR)), _channel((5, "Ann", FOUR), HERS)

    assert _left(mic, monitor) == stays


@pytest.mark.parametrize("early", [0.02, 0.19, 0.21, 0.35, 2.0])
def test_what_the_microphone_has_before_the_call_stays(early):
    """It may be the user, back from somebody's loudspeakers, or somebody beside them who is in the
    call as well, and the sound does not tell which."""
    call = [(1.0, "Me", FOUR), (6.0, "Ann", "nine ten"), HERS]
    mic = _channel(
        (1.0 - early / 2, "Me", FOUR), (6.0 - early, "Ann", "nine ten"), (9.0, "Me", "and")
    )

    assert _left(mic, _channel(*call)) == [FOUR, "nine ten", "and"]


@pytest.mark.parametrize(("early", "stays"), [(0.02, []), (0.19, []), (0.3, [FOUR, HERS[2]])])
def test_all_of_the_call_in_an_early_microphone_is_out_of_the_loudspeakers(early, stays):
    """In a file whose sides stand that far apart: nobody talks there but the other side. Farther
    than the sides of a new recording can stand, nothing is left out."""
    call = ((5, "Ann", FOUR), HERS)
    mic = _channel(*((start - early, who, text) for start, who, text in call))

    assert _left(mic, _channel(*call)) == stays


@pytest.mark.parametrize(("missing", "out"), [(1, True), (2, False)])
def test_how_much_of_the_call_in_an_early_microphone_is_all_of_it(missing, out):
    """Nineteen phrases of twenty: one was said over, or not heard. The user speaks as well, and
    that the call has not."""
    call = [(5.0 * n + 1, "Ann", FOUR) for n in range(20)]
    leaked = [(start - 0.1, who, text) for start, who, text in call[missing:]]
    mine = [(20.0 * n + 3.3, "Me", "this one is mine") for n in range(5)]

    kept = _left(_channel(*leaked, *mine, seconds=104), _channel(*call, seconds=104))

    assert (kept.count(FOUR), kept.count("this one is mine")) == (0 if out else len(leaked), 5)


def test_a_voice_that_comes_back_is_in_the_call_more_than_the_call_is_in_the_microphone():
    """A microphone that stands a little early: two of their phrases in three came out of the
    loudspeakers, and that is as much as there is of them in the microphone."""
    call = [(5, "Ann", FOUR), HERS, (16.5, "Boris", "nine ten")]
    mic = _channel((4.9, "Ann", FOUR), (11.9, *HERS[1:]), (8.0, "Me", "and mine"))

    assert _left(mic, _channel(*call)) == [FOUR, HERS[2], "and mine"]


@pytest.mark.parametrize("pace", [-200e-6, 200e-6], ids=["slower", "faster"])
def test_a_microphone_with_a_clock_of_its_own_runs_away_from_the_call(pace):
    """Scenario: my microphone has a clock of its own. After fifty minutes what it hears of the
    loudspeakers stands six tenths of a second off."""
    rate, seconds, eight = 4000, 3020, f"{FOUR} five six seven eight"
    call = [(100.0 * n + 1, "Ann", eight) for n in range(30)]
    mine = [(100.0 * n + 31, "Me", "and mine") for n in range(0, 30, 3)]
    there = _channel(*call, seconds=seconds, rate=rate)
    leaked = [(at + 0.05, who, text) for at, who, text in call]
    heard = _channel(*mine, *leaked, seconds=seconds, rate=rate)
    at = np.arange(len(heard.sound)) * (1 - pace)
    sound = np.interp(at, np.arange(len(at)), heard.sound).astype(np.int16)

    mic = Channel([_moved(phrase, pace) for phrase in heard.phrases], sound)

    assert _left(mic, there, rate) == ["and mine"] * 10


def _moved(phrase: Segment, pace: float) -> Segment:
    words = [
        Word(word.start * (1 + pace), word.end * (1 + pace), word.word, 0.9)
        for word in phrase.words or ()
    ]
    return Segment(words[0].start, words[-1].end, phrase.text, words)


def _in_a_room(call: Channel, sound: np.ndarray) -> Channel:
    """Nine times more comes off the walls, four metres there and back, than straight from the
    loudspeakers, and a noise stands over both."""
    walls = np.random.default_rng(7).normal(size=RATE // 20)
    walls[: RATE // 80] = 0
    walls *= 3 / np.sqrt((walls**2).sum())
    walls[0] = 1.0
    return _heard(call, np.convolve(sound, walls)[: len(sound)] * 0.3, noise=30)


def test_a_room_goes_on_sounding_after_the_loudspeakers():
    call = _channel((5, "Ann", FOUR), HERS)

    assert _left(_in_a_room(call, call.sound), call) == []


def test_a_word_on_its_own_is_heard_with_what_is_said_around_it():
    """A third of a second shows little of a room: the model made a phrase of one word."""
    call = _channel((3.0, "Ann", "one two three four five six seven"), HERS)
    phrase = call.phrases[0]
    words = phrase.words or []
    mic = _in_a_room(Channel([phrase.cut_to([words[3]])], call.sound), call.sound)

    assert _left(mic, call) == []


def test_a_fan_hums_over_what_the_microphone_hears():
    """Louder than the voice, and lower: what people say is in the highs of it."""
    call = _channel((5, "Ann", FOUR), HERS)
    hum = 20000 * np.sin(2 * np.pi * 50 * np.arange(len(call.sound)) / RATE)

    assert _left(_heard(call, call.sound * 0.3 + hum), call) == []


def test_a_sound_may_come_between_two_samples():
    call = _channel((5, "Ann", FOUR), HERS)
    between = (call.sound[:-1].astype(float) + call.sound[1:]) / 2

    assert _left(_heard(call, np.append(0.0, between)), call) == []


def test_a_word_the_model_gave_no_length_is_looked_at_where_it_stands():
    call = _channel((5, "Ann", FOUR), HERS)
    words = [Word(w.start, w.start, w.word, 0.9) for w in call.phrases[0].words or ()]
    mic = Channel([Segment(5.0, 7.0, FOUR, words)], call.sound)

    assert _left(mic, call) == []


@pytest.mark.parametrize(
    ("said", "mine"),
    [
        ("one moment", False),
        ("one more moment", True),
        ("one two moment", False),
        ("one more moment please now", True),
        ("one two moment please now", False),
    ],
)
def test_what_is_said_over_the_loudspeakers_is_told_by_its_words(said, mine):
    """Hers is the louder voice in the microphone all the while, and any word may be the same by
    chance."""
    leaked, over = _channel((5.02, "Ann", f"{FOUR} five six")), _channel((5.02, "Me", said))
    mic = Channel(over.phrases, leaked.sound + over.sound // 4)

    left = _left(mic, _channel((5, "Ann", f"{FOUR} five six"), HERS))

    assert left == ([said] if mine else [])


@pytest.mark.parametrize("after", [0.3, 0.45, 0.6])
def test_a_word_of_theirs_is_one_word_in_the_microphone(after):
    """I say "yes" right after hers, in one breath to the model: both were taken for hers."""
    hers, mine = _channel((5.02, "Ann", "yes")), _channel((5.02 + after, "Me", "yes"))
    words = [word for channel in (hers, mine) for word in channel.phrases[0].words or ()]
    said = Segment(words[0].start, words[-1].end, "yes yes", words)
    mic = Channel([said], hers.sound + mine.sound)

    [left] = drop_crosstalk(mic, _channel((5.0, "Ann", "yes"), HERS), RATE, print)

    assert left.words == [words[1]]


@pytest.mark.parametrize(("second", "stays"), [("Me", ["yes"]), ("Ann", [])])
def test_a_word_goes_with_its_phrase_only_if_something_of_it_came_over(second, stays):
    """She says it twice, and the second one in the microphone may as well be mine, over hers that
    is not to be heard there."""
    first, then = _channel((5.02, "Ann", "yes")), _channel((5.52, second, "yes"))
    words = [word for channel in (first, then) for word in channel.phrases[0].words or ()]
    sound = first.sound + then.sound if second == "Me" else _channel((5.02, "Ann", "yes yes")).sound
    mic = Channel([Segment(words[0].start, words[-1].end, "yes yes", words)], sound)

    assert _left(mic, _channel((5.0, "Ann", "yes yes"), HERS)) == stays


def test_one_word_is_enough_to_measure_the_way_by():
    mic, monitor = _channel((5.02, "Ann", "yes")), _channel((5, "Ann", "yes"))

    assert _left(mic, monitor) == []


def test_what_a_phrase_says_of_its_own_delay_counts_before_what_one_other_does():
    """In a room that is never silent every phrase names a delay, the true one or any."""
    call = _channel((5, "Ann", FOUR), (12.0, "Boris", HERS[2]))
    only_hers = _channel((5.3, "Ann", FOUR))

    mic = _heard(only_hers, only_hers.sound, noise=20)

    assert _left(mic, call) == []


def test_the_delay_may_change_within_the_call():
    """Loudspeakers over Bluetooth after those of the laptop."""
    says = [(5.0 * n + 1, "Ann", FOUR) for n in range(50)]
    mic = [(at + (0.01 if at < 120 else 0.25), who, text) for at, who, text in says]

    assert _left(_channel(*mic, seconds=254), _channel(*says, seconds=254)) == []


def test_a_few_minutes_of_loudspeakers_in_a_long_call_do_not_look_like_another_clock():
    """Nothing else of the call is in the microphone, where every phrase names any delay."""
    rate, seconds = 4000, 1830
    says = [(30.0 * n + 1, ("Ann", "Boris")[n % 2], FOUR) for n in range(60)]
    leaked = _channel(*says[-5:], seconds=seconds, rate=rate)

    mic = _heard(leaked, leaked.sound, noise=20)

    assert _left(mic, _channel(*says, seconds=seconds, rate=rate), rate) == []


@pytest.mark.parametrize(("late", "stays"), [(0.5, []), (0.55, [FOUR])])
def test_a_model_may_place_a_copy_a_little_off(late, stays):
    mic, monitor = _channel((5, "Ann", FOUR), late=late), _channel((5, "Ann", FOUR))

    assert _left(mic, monitor) == stays


@pytest.mark.parametrize("hers", [1, 5], ids=["once", "mostly"])
def test_a_program_that_lets_you_hear_yourself_does_not_take_your_words(hers):
    """Scenario: a program lets me hear myself. The call has your voice right after the microphone
    does, and the microphone the loudspeakers right after the call, however much they say."""
    theirs = [(8.0 + 4 * n, "Ann", "five six seven eight") for n in range(hers)]
    mic = _channel(
        (3.0, "Me", FOUR), *((at + 0.02, who, text) for at, who, text in theirs), seconds=30
    )

    assert _left(mic, _channel((3.02, "Me", FOUR), *theirs, seconds=30)) == [FOUR]


def test_nor_when_it_is_mostly_you_who_speaks():
    says = [(3.0 * n + 1, "Me", FOUR) for n in range(10)]
    call = [*((at + 0.02, who, text) for at, who, text in says), (32.0, "Ann", "nine ten")]

    assert _left(_channel(*says, seconds=36), _channel(*call, seconds=36)) == [FOUR] * 10


def test_a_mark_on_its_own_is_no_word_the_two_have_in_common():
    """A copy misheard from beginning to end stays (ADR-025)."""
    mic, monitor = _channel((5, "Ann", "- oh")), _channel((5, "Ann", "- now"))

    assert _left(mic, monitor) == ["- oh"]


def test_a_word_heard_as_another_goes_with_its_phrase():
    mic = _channel((5, "Ann", "one too three for"))

    assert _left(mic, _channel((5, "Ann", FOUR))) == []


def test_in_a_script_without_spaces_an_answer_is_an_answer_too():
    """Whisper gives such a language a word for each character: a repeated day is three of them."""
    mic, monitor = (
        _channel((5, "Me", "\u661f \u671f \u4e94")),
        _channel((7, "Ann", "\u661f \u671f \u4e94")),
    )

    assert _left(mic, monitor) == ["\u661f \u671f \u4e94"]


def test_text_without_word_times_is_not_compared():
    """A cloud model's: nothing says where in the upload a word stands."""
    copy = _channel((5, "Ann", FOUR))
    text = Channel([Segment(5.0, 7.0, FOUR)], copy.sound)

    assert _left(text, copy) == [FOUR]


@pytest.mark.parametrize(
    ("same", "shares", "gone"),
    [
        ([1], [0.3], [1]),
        ([1], [0.299], [0]),
        ([0], [0.5], [1]),
        ([0], [0.499], [0]),
        ([1, 1, 0, 1], [0.3, 0.3, 0.4, 0.1], [1, 1, 0, 1]),
        ([1, 1, 0, 1], [0.3, 0.3, 0.4, 0.099], [1, 1, 0, 0]),
        ([1, 1, 1, 1, 1], [0.3, 0.3, 0.0, 0.0, 0.0], [1, 1, 0, 0, 0]),
        ([1, 1, 1], [0.3, 0.0, 0.0], [0, 0, 0]),
        ([1, 1], [0.3, 0.1], [1, 1]),
    ],
    ids=[
        "a word heard here and there",
        "too little of its sound",
        "a word heard as another",
        "too little of that",
        "half of a phrase takes its other copies along",
        "but for one with next to nothing of their sound",
        "less than half goes alone",
        "one word of three is chance",
        "one of two is half",
    ],
)
def test_which_words_of_a_phrase_came_over(same, shares, gone):
    assert _came_over([bool(s) for s in same], shares) == [bool(g) for g in gone]
