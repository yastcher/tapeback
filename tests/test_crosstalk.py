"""One voice in both channels of a call: the note has its words once, under who said them (ADR-025).

Acceptance: docs/spec/2026-12-27-speech-models.md. The calls go through the CLI with the default
model; people are tones, and the engine hears each in every channel their voice reaches. The bounds
of the rule are held apart, below.
"""

import shutil

import numpy as np
import pytest

from tapeback._crosstalk import Channel, _came_over, drop_crosstalk
from tapeback.cli import cli
from tapeback.models import Segment, Word
from tests.calls import SESSION, lines
from tests.fake_engine import they_say
from tests.fake_engine.tones import record, voice

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.default_model,
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
NUMBERS = "I will start with the numbers of the last quarter."
DIARIZED_OR_NOT = pytest.mark.parametrize(
    ("options", "ann"), [([], "Speaker 1"), (["--no-diarize"], "Other")], ids=["speakers", "none"]
)


def process(runner, audio, *args: str) -> str:
    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION, "--no-summarize", *args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result.output


def test_a_loud_yes_in_the_middle_of_a_sentence_leaves_it_in_the_note(
    runner, vault_env, tmp_path, monkeypatch
):
    """Scenario: somebody says "yes" while I speak."""
    they_say(monkeypatch, Me=["First we ship it.", "Then we call them back."], Ann=["Yes."])
    mine = [(0.0, 2.0, "Me", 0.1), (2.6, 4.2, "Me", 0.1)]

    process(runner, record(tmp_path / "call.wav", 6.0, mine, [(3.2, 3.6, "Ann", 0.4)]))

    assert lines(vault_env) == [
        "[00:00:00] **You:** First we ship it. Then we call them back.",
        "[00:00:03] **Speaker 1:** Yes.",
    ]


def test_a_sentence_said_while_they_talk_louder_stays(runner, vault_env, tmp_path, monkeypatch):
    they_say(monkeypatch, Me=["Wait a moment."], Ann=["Do not forget the invoice, please."])
    audio = record(tmp_path / "call.wav", 6.0, [(2.0, 3.0, "Me", 0.1)], [(1.0, 3.5, "Ann", 0.3)])

    process(runner, audio)

    assert lines(vault_env) == [
        "[00:00:01] **Speaker 1:** Do not forget the invoice, please.",
        "[00:00:02] **You:** Wait a moment.",
    ]


@DIARIZED_OR_NOT
@pytest.mark.parametrize("loud", [0.12, 0.4], ids=["under the call", "over the call"])
def test_the_other_side_out_of_the_loudspeakers_is_not_you(  # noqa: PLR0913 -- the fixtures
    runner, vault_env, tmp_path, monkeypatch, options, ann, loud
):
    """Scenario: the other side comes out of my loudspeakers."""
    they_say(monkeypatch, Me=["Good, go on please."], Ann=[NUMBERS, "Shall I?"])
    theirs = [(0.0, 8.0, "Ann", 0.2), (13.0, 14.0, "Ann", 0.2)]
    heard = [(0.1, 8.1, "Ann", loud), (9.0, 10.6, "Me", 0.3), (13.1, 14.1, "Ann", loud)]

    said = process(runner, record(tmp_path / "call.wav", 16.0, heard, theirs), *options)

    assert lines(vault_env) == [
        f"[00:00:00] **{ann}:** {NUMBERS}",
        "[00:00:09] **You:** Good, go on please.",
        f"[00:00:13] **{ann}:** Shall I?",
    ]
    assert (
        "Left out 12 of 16 words of your side: the other side, heard from your loudspeakers."
        in said.splitlines()
    )


def test_a_faint_leak_out_of_the_loudspeakers_does_not_reach_the_model(
    runner, vault_env, tmp_path, monkeypatch
):
    """The gate silences it: loudness is levelled before the model, which would write it down."""
    they_say(monkeypatch, Me=["Good."], Ann=["Shall I?"])
    heard = [(1.0, 2.0, "Ann", 0.02), (3.0, 4.0, "Me", 0.3)]

    process(runner, record(tmp_path / "call.wav", 6.0, heard, [(1.0, 2.0, "Ann", 0.2)]))

    assert lines(vault_env) == ["[00:00:01] **Speaker 1:** Shall I?", "[00:00:03] **You:** Good."]


@DIARIZED_OR_NOT
@pytest.mark.parametrize("loud", [0.005, 0.12], ids=["faint", "over the microphone"])
def test_your_voice_back_from_the_other_side_is_not_somebody_else(  # noqa: PLR0913 -- the fixtures
    runner, vault_env, tmp_path, monkeypatch, options, ann, loud
):
    """Scenario: my voice comes back from the other side."""
    they_say(monkeypatch, Me=[NUMBERS, "Shall I?"], Ann=["Good, go on please."])
    mine = [(0.0, 8.0, "Me", 0.06), (13.0, 14.0, "Me", 0.06)]
    theirs = [(0.5, 8.5, "Me", loud), (9.0, 10.6, "Ann", 0.1), (13.5, 14.5, "Me", loud)]

    said = process(runner, record(tmp_path / "call.wav", 16.0, mine, theirs), *options)

    assert lines(vault_env) == [
        f"[00:00:00] **You:** {NUMBERS}",
        f"[00:00:09] **{ann}:** Good, go on please.",
        "[00:00:13] **You:** Shall I?",
    ]
    assert (
        "Left out 12 of 16 words of the other side: your own voice, back from their loudspeakers."
        in said.splitlines()
    )


def test_a_word_two_people_say_at_once_is_said_by_both(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: we say goodbye together."""
    they_say(monkeypatch, Me=["Bye, bye."], Ann=["Bye, bye."])
    audio = record(tmp_path / "call.wav", 4.0, [(1.0, 1.7, "Me", 0.1)], [(1.2, 1.9, "Ann", 0.3)])

    process(runner, audio)

    assert lines(vault_env) == [
        "[00:00:01] **You:** Bye, bye.",
        "[00:00:01] **Speaker 1:** Bye, bye.",
    ]


def test_an_answer_in_the_same_words_is_an_answer(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: we greet each other. Her voice is quieter than mine, as an echo would be."""
    they_say(
        monkeypatch,
        Me=["Nice to meet you.", "We ship on Friday, right?", "8 916 55."],
        Ann=["Nice to meet you too.", "Right.", "8 916 55."],
    )
    mine = [(1.0, 2.2, "Me", 0.3), (6.0, 8.0, "Me", 0.3), (12.0, 13.2, "Me", 0.3)]
    hers = [(2.5, 3.8, "Ann", 0.1), (8.3, 8.7, "Ann", 0.1), (13.4, 14.6, "Ann", 0.1)]

    process(runner, record(tmp_path / "call.wav", 16.0, mine, hers))

    assert lines(vault_env) == [
        "[00:00:01] **You:** Nice to meet you.",
        "[00:00:02] **Speaker 1:** Nice to meet you too.",
        "[00:00:06] **You:** We ship on Friday, right?",
        "[00:00:08] **Speaker 1:** Right.",
        "[00:00:12] **You:** 8 916 55.",
        "[00:00:13] **Speaker 1:** 8 916 55.",
    ]


def test_an_answer_in_one_breath_with_what_leaked_stays(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: I answer before the loudspeakers are silent. The model hears one sentence."""
    they_say(monkeypatch, Ann=["Then we go there on Friday"], Me=["yes I agree."])
    heard = [(1.05, 4.05, "Ann", 0.12), (4.1, 5.3, "Me", 0.3)]

    process(runner, record(tmp_path / "call.wav", 8.0, heard, [(1.0, 4.0, "Ann", 0.2)]))

    assert lines(vault_env) == [
        "[00:00:01] **Speaker 1:** Then we go there on Friday",
        "[00:00:04] **You:** yes I agree.",
    ]


def test_their_answer_in_one_breath_with_your_echo_stays(runner, vault_env, tmp_path, monkeypatch):
    they_say(monkeypatch, Me=["Shall we go there on Friday"], Ann=["no on Monday."])
    theirs = [(1.5, 4.5, "Me", 0.05), (4.6, 5.8, "Ann", 0.2)]

    process(runner, record(tmp_path / "call.wav", 8.0, [(1.0, 4.0, "Me", 0.3)], theirs))

    assert lines(vault_env) == [
        "[00:00:01] **You:** Shall we go there on Friday",
        "[00:00:04] **Speaker 1:** no on Monday.",
    ]


def test_a_recorder_on_the_table_hears_everybody_once(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: a stereo file whose two microphones both hear us all. Who is "You" there nobody
    knows, but what was said is in the note, and once."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])
    left = [(1.0, 3.0, "Me", 0.21), (4.0, 7.0, "Ann", 0.19)]
    right = [(1.0, 3.0, "Me", 0.19), (4.0, 7.0, "Ann", 0.21)]

    process(runner, record(tmp_path / "call.wav", 9.0, left, right))

    assert [line.split(":** ")[1] for line in lines(vault_env)] == [
        "Shall we start?",
        "The report is ready.",
    ]


def test_a_quiet_person_who_only_says_yes_is_in_the_note(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: somebody there says "yes" and no more. A word of one token lasts 40 ms, and all
    of hers together less than a tenth of the time she sounds."""
    they_say(monkeypatch, Me=[NUMBERS] * 3, Ann=["Yes."] * 4, Boris=["Good."])
    hers = [(at, at + 0.6, "Ann", 0.05) for at in (4.0, 9.0, 14.0, 19.0)]
    audio = record(
        tmp_path / "call.wav", 40.0, [(0.0, 24.0, "Me", 0.3)], [*hers, (26.0, 38.0, "Boris", 0.3)]
    )

    process(runner, audio)

    assert [line.split("] ")[1] for line in lines(vault_env) if "Yes" in line] == [
        "**Speaker 1:** Yes."
    ] * 4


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
