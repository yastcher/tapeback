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


def _left(mic: Channel, monitor: Channel, rate: int = RATE) -> tuple[list[str], list[str]]:
    """What stays of each side."""
    mine, theirs = drop_crosstalk(mic, monitor, rate, print)
    return [phrase.text.strip() for phrase in mine], [phrase.text.strip() for phrase in theirs]


def _heard(channel: Channel, sound: np.ndarray, *, noise: float = 0.0) -> Channel:
    """The same words in another sound of them."""
    sound = sound + np.random.default_rng(5).normal(0, 1, len(sound)) * noise
    return Channel(channel.phrases, sound.astype(np.int16))


@pytest.mark.parametrize(
    ("later", "stays"),
    [(-0.02, [FOUR]), (-0.0025, []), (0.0, []), (0.02, []), (0.99, []), (1.1, [FOUR])],
)
def test_the_microphone_hears_the_loudspeakers_after_the_call(later, stays):
    """Or within the way between two microphones. Before the call it has the user's own voice, in a
    program that lets them hear themselves, as long as much of the call is not in it."""
    mic, monitor = _channel((5 + later, "Ann", FOUR)), _channel((5, "Ann", FOUR), HERS)

    assert _left(mic, monitor) == (stays, [FOUR, HERS[2]])


@pytest.mark.parametrize(("early", "stays"), [(0.02, []), (0.19, []), (0.3, [FOUR, HERS[2]])])
def test_all_of_the_call_in_an_early_microphone_is_out_of_the_loudspeakers(early, stays):
    """In a file whose sides stand that far apart: nobody talks there but the other side. Farther
    than the sides of a new recording can stand, nothing is taken from either."""
    call = ((5, "Ann", FOUR), HERS)
    mic = _channel(*((start - early, who, text) for start, who, text in call))

    assert _left(mic, _channel(*call)) == (stays, [FOUR, HERS[2]])


def test_nor_are_they_an_echo_when_a_phrase_of_theirs_was_not_heard():
    """An old recording, half a second apart, of a talk one listens to: all that the microphone has
    is in the call, and of the call nineteen phrases in twenty are in the microphone."""
    call = [(5.0 * n + 1, "Ann", FOUR) for n in range(20)]
    mic = _channel(*((at - 0.5, who, text) for at, who, text in call[1:]), seconds=104)

    assert _left(mic, _channel(*call, seconds=104)) == ([FOUR] * 19, [FOUR] * 20)


@pytest.mark.parametrize(("missing", "out"), [(1, True), (2, False)])
def test_how_much_of_the_call_in_an_early_microphone_is_all_of_it(missing, out):
    """Nineteen phrases of twenty: one was said over, or not heard. The user speaks as well, and
    that the call has not."""
    call = [(5.0 * n + 1, "Ann", FOUR) for n in range(20)]
    leaked = [(start - 0.1, who, text) for start, who, text in call[missing:]]
    mine = [(20.0 * n + 3.3, "Me", "this one is mine") for n in range(5)]

    kept, theirs = _left(_channel(*leaked, *mine, seconds=104), _channel(*call, seconds=104))

    assert (kept.count(FOUR), kept.count("this one is mine")) == (0 if out else len(leaked), 5)
    assert theirs == [FOUR] * 20


@pytest.mark.parametrize(
    ("later", "back"), [(0.02, False), (0.19, False), (0.21, True), (2.4, True), (2.6, False)]
)
def test_the_call_brings_a_voice_back_over_the_network(later, back):
    says = [(3.0, "Me", FOUR), (8.5, "Me", "nine ten")]
    call = _channel(*((at + later, who, text) for at, who, text in says), (15.0, *HERS[1:]))

    mine, theirs = _left(_channel(*says), call)

    assert mine == [FOUR, "nine ten"]
    assert theirs == ([HERS[2]] if back else [FOUR, "nine ten", HERS[2]])


def test_a_voice_that_comes_back_is_in_the_call_more_than_the_call_is_in_the_microphone():
    """An old recording whose microphone stands half a second early: two of their phrases in three
    came out of the loudspeakers, and that is as much as there is of them in the microphone."""
    call = [(5, "Ann", FOUR), HERS, (16.5, "Boris", "nine ten")]
    mic = _channel((4.5, "Ann", FOUR), (11.5, *HERS[1:]), (8.0, "Me", "and mine"))

    assert _left(mic, _channel(*call)) == (
        [FOUR, HERS[2], "and mine"],
        [FOUR, HERS[2], "nine ten"],
    )


def test_the_network_brings_every_phrase_back_a_little_sooner_or_later():
    says = [(5.0 * n + 1, "Me", FOUR) for n in range(6)]
    later = [0.6, 0.65, 0.62, 0.67, 0.635, 0.685]
    back = [(at + by, who, text) for by, (at, who, text) in zip(later, says, strict=True)]
    hers = [(33.0 + 4 * n, *HERS[1:]) for n in range(3)]

    mine, theirs = _left(_channel(*says, seconds=50), _channel(*back, *hers, seconds=50))

    assert (mine, theirs) == ([FOUR] * 6, [HERS[2]] * 3)


def test_the_delay_is_the_one_most_of_the_call_names():
    """What Ann says over the first phrase is no copy of it, and is like it at some delay, too."""
    more = "five six seven eight"
    mic = _channel((2, "Me", "a first one"), (7, "Me", FOUR), (12, "Me", more))
    hers = [(2.5, "Ann", "and mine"), (17.5, "Ann", "nine ten")]
    monitor = _channel(*hers, (9, "Me", FOUR), (14, "Me", more))

    assert _left(mic, monitor) == (["a first one", FOUR, more], ["and mine", "nine ten"])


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

    assert _left(mic, there, rate) == (["and mine"] * 10, [eight] * 30)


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

    assert _left(_in_a_room(call, call.sound), call) == ([], [FOUR, HERS[2]])


def test_a_word_on_its_own_is_heard_with_what_is_said_around_it():
    """A third of a second shows little of a room: the model made a phrase of one word."""
    call = _channel((3.0, "Ann", "one two three four five six seven"), HERS)
    phrase = call.phrases[0]
    words = phrase.words or []
    mic = _in_a_room(Channel([phrase.cut_to([words[3]])], call.sound), call.sound)

    assert _left(mic, call) == ([], [phrase.text, HERS[2]])


def test_a_fan_hums_over_what_the_microphone_hears():
    """Louder than the voice, and lower: what people say is in the highs of it."""
    call = _channel((5, "Ann", FOUR), HERS)
    hum = 20000 * np.sin(2 * np.pi * 50 * np.arange(len(call.sound)) / RATE)

    assert _left(_heard(call, call.sound * 0.3 + hum), call) == ([], [FOUR, HERS[2]])


def test_a_sound_may_come_between_two_samples():
    call = _channel((5, "Ann", FOUR), HERS)
    between = (call.sound[:-1].astype(float) + call.sound[1:]) / 2

    assert _left(_heard(call, np.append(0.0, between)), call) == ([], [FOUR, HERS[2]])


def test_a_word_the_model_gave_no_length_is_looked_at_where_it_stands():
    call = _channel((5, "Ann", FOUR), HERS)
    words = [Word(w.start, w.start, w.word, 0.9) for w in call.phrases[0].words or ()]
    mic = Channel([Segment(5.0, 7.0, FOUR, words)], call.sound)

    assert _left(mic, call) == ([], [FOUR, HERS[2]])


def test_one_word_is_enough_to_measure_the_way_by():
    mic, monitor = _channel((5.02, "Ann", "yes")), _channel((5, "Ann", "yes"))

    assert _left(mic, monitor) == ([], ["yes"])


def test_what_a_phrase_says_of_its_own_delay_counts_before_what_one_other_does():
    """In a room that is never silent every phrase names a delay, the true one or any."""
    call = _channel((5, "Ann", FOUR), (12.0, "Boris", HERS[2]))
    only_hers = _channel((5.3, "Ann", FOUR))

    mic = _heard(only_hers, only_hers.sound, noise=20)

    assert _left(mic, call) == ([], [FOUR, HERS[2]])


def test_the_delay_may_change_within_the_call():
    """Loudspeakers over Bluetooth after those of the laptop."""
    says = [(5.0 * n + 1, "Ann", FOUR) for n in range(50)]
    mic = [(at + (0.01 if at < 120 else 0.25), who, text) for at, who, text in says]

    assert _left(_channel(*mic, seconds=254), _channel(*says, seconds=254)) == ([], [FOUR] * 50)


def test_a_few_minutes_of_loudspeakers_in_a_long_call_do_not_look_like_another_clock():
    """Nothing else of the call is in the microphone, where every phrase names any delay."""
    rate, seconds = 4000, 1830
    says = [(30.0 * n + 1, ("Ann", "Boris")[n % 2], FOUR) for n in range(60)]
    leaked = _channel(*says[-5:], seconds=seconds, rate=rate)

    mic = _heard(leaked, leaked.sound, noise=20)

    assert _left(mic, _channel(*says, seconds=seconds, rate=rate), rate) == ([], [FOUR] * 60)


@pytest.mark.parametrize(("late", "stays"), [(0.5, []), (0.55, [FOUR])])
def test_a_model_may_place_a_copy_a_little_off(late, stays):
    mic, monitor = _channel((5, "Ann", FOUR), late=late), _channel((5, "Ann", FOUR))

    assert _left(mic, monitor) == (stays, [FOUR])


@pytest.mark.parametrize("hers", [1, 5], ids=["once", "mostly"])
def test_a_program_that_lets_you_hear_yourself_does_not_take_your_words(hers):
    """Scenario: a program lets me hear myself. The call has your voice right after the microphone
    does, and the microphone the loudspeakers right after the call, however much they say."""
    theirs = [(8.0 + 4 * n, "Ann", "five six seven eight") for n in range(hers)]
    mic = _channel(
        (3.0, "Me", FOUR), *((at + 0.02, who, text) for at, who, text in theirs), seconds=30
    )

    mine, _theirs = _left(mic, _channel((3.02, "Me", FOUR), *theirs, seconds=30))

    assert mine == [FOUR]


def test_nor_when_it_is_mostly_you_who_speaks():
    says = [(3.0 * n + 1, "Me", FOUR) for n in range(10)]
    call = [*((at + 0.02, who, text) for at, who, text in says), (32.0, "Ann", "nine ten")]

    mine, _theirs = _left(_channel(*says, seconds=36), _channel(*call, seconds=36))

    assert mine == [FOUR] * 10


def test_a_mark_on_its_own_is_no_word_the_two_have_in_common():
    """A copy misheard from beginning to end stays (ADR-025)."""
    mic, monitor = _channel((5, "Ann", "- oh")), _channel((5, "Ann", "- now"))

    assert _left(mic, monitor) == (["- oh"], ["- now"])


def test_a_sound_that_repeats_itself_is_not_lost_from_both_sides():
    """A line that stutters is later than itself whichever channel is asked."""
    stutter = np.resize(voice("Ann", RATE)[: RATE // 4], 2 * RATE)
    says, channels = [(3.0, "Ann", FOUR), (8.5, "Ann", FOUR)], []
    for later in (0.02, 0.0):
        said = _channel(*((at + later, who, text) for at, who, text in says))
        sound = np.zeros(20 * RATE)
        for at, _who, _text in says:
            sound[int((at + later) * RATE) :][: 2 * RATE] = stutter
        channels.append(Channel(said.phrases, (0.3 * sound * 32767).astype(np.int16)))
    mic, call = channels
    more = _channel((15.0, "Boris", HERS[2]))

    both = Channel([*call.phrases, *more.phrases], call.sound + more.sound)

    assert _left(mic, both) == ([], [FOUR, FOUR, HERS[2]])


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
