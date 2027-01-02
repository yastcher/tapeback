"""Regression: a recorder that ran and got no sound was noticed only at the stop (ADR-022).

The sound server gave neither `parecord` a byte: both lived, both files stayed at the 44
bytes of their header, and `tapeback start` said nothing for the whole call. Scenarios:
docs/spec/2026-12-31-a-recorder-that-gets-no-sound.md.

Faked: `parecord` (a script on PATH), what the sound server plays to it, the Whisper model
and the user's Ctrl+C. Everything inside tapeback is real.
"""

import numpy as np
import pytest

from tests.simulated_call import session_file

# What is said on each side, by the seconds it takes. In between, the monitor is digitally
# silent for less than its own watch waits.
SAID = {
    "mic": [(0, 2, "Hello, it is me."), (18, 20, "I will send the report.")],
    "monitor": [(2, 4, "Good evening."), (20, 23, "Thanks, see you Friday.")],
}
SECONDS = 24
WHAT_HELPS = [
    "  Restarting the sound server may help: systemctl --user restart pulseaudio",
    "  (every app loses sound for a moment; the recording goes on by itself)",
]


def _lost(channel: str, since: str) -> str:
    return (
        f"Warning: {channel} is not being recorded: no sound has come to its recorder since "
        f"{since}."
    )


def _gap(channel: str, begins: str, ends: str) -> str:
    return (
        f"> [!warning] {channel} was not recorded from 00:00:{begins} to 00:00:{ends}: "
        "no sound reached its recorder."
    )


def _callouts(note: str) -> list[str]:
    return [line for line in note.splitlines() if line.startswith("> [!warning]")]


@pytest.mark.parametrize(
    ("troubles", "watch", "callouts"),
    [
        pytest.param(
            {"lost": {"mic": range(14)}},
            [
                _lost("the microphone", "23:10:45"),
                *WHAT_HELPS,
                "The microphone is being recorded again from 23:10:59.",
            ],
            [_gap("The microphone", "00", "14")],
            id="one side from the start",
        ),
        pytest.param(
            {"lost": {"mic": range(4, 18)}},
            [
                _lost("the microphone", "23:10:49"),
                *WHAT_HELPS,
                "The microphone is being recorded again from 23:11:03.",
            ],
            [_gap("The microphone", "04", "18")],
            id="one side in the middle",
        ),
        pytest.param(
            {"lost": {"mic": range(14), "monitor": range(14)}},
            [
                _lost("the system audio", "23:10:45"),
                _lost("the microphone", "23:10:45"),
                *WHAT_HELPS,
                "The system audio is being recorded again from 23:10:59.",
                "The microphone is being recorded again from 23:10:59.",
            ],
            [_gap("The microphone", "00", "14"), _gap("The system audio", "00", "14")],
            id="both sides from the start",
        ),
        pytest.param(
            {"lost": {"mic": range(8)}},
            [],
            [_gap("The microphone", "00", "08")],
            id="a device slow to wake",
        ),
        pytest.param(
            {"lost": {"mic": range(5, 11)}},
            [],
            [_gap("The microphone", "05", "11")],
            id="a break of six seconds",
        ),
        pytest.param(
            {"lost": {"monitor": range(14, 19)}},
            [],
            [_gap("The system audio", "14", "19")],
            id="a break on the other side",
        ),
        pytest.param(
            {"late": {"mic": range(5, 17), "monitor": range(5, 17)}},
            [
                _lost("the system audio", "23:10:50"),
                _lost("the microphone", "23:10:50"),
                *WHAT_HELPS,
                "The system audio is being recorded again from 23:10:50.",
                "The microphone is being recorded again from 23:10:50.",
            ],
            [],
            id="a sound server that hung and then gave what it had kept",
        ),
    ],
)
def test_every_word_stands_where_it_was_said_and_what_was_lost_is_told(
    recorded, fake_parecord, troubles, watch, callouts
):
    call = recorded(SAID, SECONDS, **troubles)

    assert call.result.exit_code == 0, call.result.output + repr(call.result.exception)
    assert call.watch == watch
    assert len(fake_parecord()) == 2
    assert np.array_equal(call.stereo[:, 0], call.heard["mic"])
    assert np.array_equal(call.stereo[:, 1], call.heard["monitor"])
    assert _callouts(call.note) == callouts
    assert "[00:00:18] **You:** I will send the report." in call.note
    assert "[00:00:20] **Other:** Thanks, see you Friday." in call.note


def test_a_side_that_loses_its_sound_before_the_stop_keeps_its_words_where_they_were(recorded):
    """A headset switched off right after a call: taken for one whose sound came late, its
    whole side moved by as much, was compared with the wrong moment of the call and cut."""
    said = {"mic": [(0, 2, "Hello, it is me.")], "monitor": [(2, 4, "Good evening.")]}

    call = recorded(said, 12, lost={"mic": range(7, 12)})

    assert np.array_equal(call.stereo[:, 0], call.heard["mic"])
    assert _callouts(call.note) == [_gap("The microphone", "07", "12")]
    assert "[00:00:00] **You:** Hello, it is me." in call.note


def test_both_sides_that_lose_their_sound_until_the_stop_are_told_to_the_stop(recorded):
    """The recording is as long as its sound, and only the note can say that the call was not."""
    call = recorded(SAID, SECONDS, lost={"mic": range(9, 24), "monitor": range(9, 24)})

    assert call.watch == [
        _lost("the system audio", "23:10:54"),
        _lost("the microphone", "23:10:54"),
        *WHAT_HELPS,
    ]
    assert 'duration: "00:00:09"\n' in call.note
    assert _callouts(call.note) == [
        _gap("The microphone", "09", "24"),
        _gap("The system audio", "09", "24"),
    ]


@pytest.mark.parametrize(
    ("seconds", "watch", "words"),
    [
        (8, [], "[00:00:00] **You:** Hello, it is me."),
        (
            SECONDS,
            [_lost("the system audio", "23:10:45"), *WHAT_HELPS],
            "[00:00:18] **You:** I will send the report.",
        ),
    ],
)
def test_a_side_that_gets_nothing_until_the_stop_is_named_for_the_whole_call(
    recorded, seconds, watch, words
):
    """The system audio holds nothing then, and the note used to blame the output the meeting
    app played to, or say nothing at all when the silent side was the microphone."""
    call = recorded(SAID, seconds, lost={"monitor": range(seconds)})

    assert call.result.exit_code == 0, call.result.output + repr(call.result.exception)
    assert call.watch == watch
    assert _callouts(call.note) == [_gap("The system audio", "00", f"{seconds:02}")]
    assert words in call.note


def test_a_call_with_no_sound_at_all_does_not_end_as_one_shorter_than_a_second(recorded):
    call = recorded(SAID, 35, lost={"mic": range(35), "monitor": range(35)})

    assert call.result.exit_code == 1
    assert call.watch == [
        _lost("the system audio", "23:10:45"),
        _lost("the microphone", "23:10:45"),
        *WHAT_HELPS,
    ]
    assert call.result.output.splitlines()[-1] == (
        "Error: Less than a second of sound was recorded: nothing to transcribe. "
        f"Its audio stays in {session_file().parent / 'sessions' / call.NAME}."
    )
    assert call.note == ""
