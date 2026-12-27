"""Regression: one word in a hundred was missing from every stereo note.

Whisper gives 0.8% of its words the same start and end. The silence filter measured nothing
between the two and dropped them, and "not on Friday" became "not Friday".
"""

import shutil
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tapeback.diarizer import assign_speakers
from tapeback.models import DiarizationSegment, Segment, Word
from tests.fake_pyannote import by_pyannote
from tests.fixtures import create_stereo_wav_segments, mock_whisper_by_channel


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize(
    "theirs",
    [
        [(3.0, 4.0, "then"), (4.0, 4.0, "on"), (4.0, 6.0, "Monday")],
        [(3.0, 4.0, "then"), (4.0, 6.0, "on"), (6.0, 6.0, "Monday")],
    ],
    ids=["amid speech", "at the end of the recording"],
)
def test_they_reach_the_note_from_both_channels(runner, vault_env, tmp_path, theirs):
    audio = tmp_path / "call.wav"
    create_stereo_wav_segments(audio, 48000, [(3.0, 0.5, 0.003), (3.0, 0.003, 0.5)])
    mine = [(0.0, 1.0, "not"), (1.0, 1.0, "on"), (1.0, 3.0, "Friday")]
    model = mock_whisper_by_channel([(0.0, 3.0, "", mine)], [(3.0, 6.0, "", theirs)])

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), "--no-diarize", "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault_env / "meetings" / "call.md").read_text()
    assert note.endswith(
        "[00:00:00] **You:** not on Friday\n\n[00:00:03] **Other:** then on Monday\n"
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_one_heard_from_the_loudspeaker_is_not_yours(runner, vault_env, tmp_path):
    """The microphone catches the other side's answer, and Whisper gives it no length there."""
    audio = tmp_path / "call.wav"
    create_stereo_wav_segments(audio, 48000, [(2.0, 0.5, 0.003), (2.0, 0.2, 0.5)])
    yes = (2.4, 2.4, "Yes.")
    mine = [(0.0, 2.0, "Shall we ship?"), (*yes, [yes])]
    model = mock_whisper_by_channel(mine, [(2.4, 4.0, "Yes, on Friday.")])

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), "--no-diarize", "--no-summarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault_env / "meetings" / "call.md").read_text()
    assert note.endswith(
        "[00:00:00] **You:** Shall we ship?\n\n[00:00:02] **Other:** Yes, on Friday.\n"
    )


def _said(*words: tuple[float, float, str]) -> Segment:
    timed = [Word(start, end, f" {word}", 0.9) for start, end, word in words]
    return Segment(timed[0].start, timed[-1].end, "".join(w.word for w in timed), timed)


@pytest.mark.parametrize("room", [False, True], ids=["call", "room"])
@pytest.mark.parametrize(
    ("words", "first"),
    [
        (
            [(0.0, 1.6, "Please do"), (1.60, 1.64, "not"), (1.64, 3.0, "start yet.")],
            "Please do not",
        ),
        (
            [(0.0, 1.3, "We ship"), (1.5, 1.5, "today"), (1.64, 3.0, "Do we?")],
            "We ship today",
        ),
        (
            [(0.0, 1.64, "We ship"), (1.64, 1.64, "today"), (1.64, 3.0, "Do we?")],
            "We ship today",
        ),
    ],
    ids=["short", "without a length", "where the turns meet"],
)
def test_they_stay_with_who_said_them(words, first, room):
    """The second speaker begins right after the word, and coughs beside it."""
    turns = [
        DiarizationSegment("SPEAKER_01", 1.40, 1.45),
        DiarizationSegment("SPEAKER_00", 0.0, 1.64),
        DiarizationSegment("SPEAKER_01", 1.64, 3.0),
    ]

    labeled = assign_speakers([_said(*words)], by_pyannote(turns), room=room)

    assert [s.text for s in labeled] == [first, words[-1][2]]
