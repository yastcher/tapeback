"""One voice in both channels of a call: the note has its words once, under who said them (ADR-025).

Acceptance: docs/spec/2026-12-27-speech-models.md. The calls go through the CLI with the default
model; people are tones, and the engine hears each in every channel their voice reaches. The bounds
of the rule: tests/test_crosstalk_bounds.py.
"""

import shutil

import pytest

from tapeback.cli import cli
from tests.calls import SESSION, lines
from tests.fake_engine import they_say
from tests.fake_engine.tones import record

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.default_model,
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
NUMBERS = "I will start with the numbers of the last quarter."
# What the other channel never has: a voice is known by some seconds of it.
ALONE = "Good so tell us what we can do about it here today."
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
@pytest.mark.parametrize("loud", [0.05, 0.3], ids=["at the next desk", "beside me"])
def test_somebody_in_my_room_who_is_in_the_call_keeps_her_words(  # noqa: PLR0913 -- the fixtures
    runner, vault_env, tmp_path, monkeypatch, options, ann, loud
):
    """Scenario: a colleague in my room is in the same call. My microphone has her before the
    network brings her, as it has me before my echo: her words stay hers, and mine mine."""
    they_say(monkeypatch, Me=[ALONE], Ann=[NUMBERS])
    heard = [(0.1, 8.1, "Ann", loud), (9.0, 17.0, "Me", 0.3)]
    audio = record(tmp_path / "call.wav", 18.0, heard, [(0.5, 8.5, "Ann", 0.2)])

    process(runner, audio, *options)

    assert lines(vault_env) == [
        f"[00:00:00] **You:** {NUMBERS}",
        f"[00:00:00] **{ann}:** {NUMBERS}",
        f"[00:00:09] **You:** {ALONE}",
    ]


@DIARIZED_OR_NOT
def test_your_voice_back_from_the_other_side_takes_nothing_from_you(
    runner, vault_env, tmp_path, monkeypatch, options, ann
):
    """Scenario: my voice comes back from somebody's loudspeakers, louder than my microphone."""
    they_say(monkeypatch, Me=[NUMBERS, ALONE], Ann=["Good, go on please."])
    mine = [(0.0, 8.0, "Me", 0.06), (17.0, 25.0, "Me", 0.06)]
    theirs = [(0.5, 8.5, "Me", 0.12), (9.0, 10.6, "Ann", 0.1)]

    process(runner, record(tmp_path / "call.wav", 26.0, mine, theirs), *options)

    assert [line for line in lines(vault_env) if "**You:**" in line] == [
        f"[00:00:00] **You:** {NUMBERS}",
        f"[00:00:17] **You:** {ALONE}",
    ]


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


@pytest.mark.parametrize("apart", [0.1, 0.7], ids=["a device that woke late", "an old recording"])
def test_the_other_side_keeps_its_words_where_the_microphone_stands_early(
    runner, vault_env, tmp_path, monkeypatch, apart
):
    """Scenario: the two sides of the file do not stand as they sounded. Out of the loudspeakers
    every sentence of theirs is in the microphone, and before the call has it: not their echo."""
    hers = ["The report is ready.", "It goes out on Friday.", NUMBERS, "Is that all right?"]
    they_say(monkeypatch, Me=["Good, go on please."], Ann=hers)
    call = [(1.0, 3.0, "Ann", 0.2), (5.0, 7.0, "Ann", 0.2), (11.0, 16.0, "Ann", 0.2)]
    call.append((18.0, 20.0, "Ann", 0.2))
    leaked = [(start - apart, end - apart, who, 0.12) for start, end, who, _ in call]

    process(runner, record(tmp_path / "call.wav", 24.0, [*leaked, (8.0, 9.6, "Me", 0.3)], call))

    said = [line.split("] ")[1] for line in lines(vault_env)]
    assert " ".join(line for line in said if line.startswith("**Speaker 1")).split(":** ")[1:] == [
        "The report is ready. **Speaker 1",
        "It goes out on Friday. **Speaker 1",
        f"{NUMBERS} **Speaker 1",
        "Is that all right?",
    ]
    mine = [line for line in said if line.startswith("**You")]
    assert (mine == ["**You:** Good, go on please."]) is (apart == 0.1)


def test_a_recorder_on_the_table_hears_everybody_once(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: a stereo file whose two microphones both hear us all. Who is "You" there nobody
    knows, but what was said is in the note, and once."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])
    a_hand = 0.0003  # each sits that much nearer to one of them, in the time of sound
    left = [(1.0, 3.0, "Me", 0.21), (4.0 + a_hand, 7.0 + a_hand, "Ann", 0.19)]
    right = [(1.0 + a_hand, 3.0 + a_hand, "Me", 0.19), (4.0, 7.0, "Ann", 0.21)]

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
