"""Speakers told apart by the engine that comes with tapeback (ADR-023).

Acceptance: docs/spec/2026-12-26-nemotron-diarization.md. Recordings go through the CLI, ffmpeg, the
engine's own process and the vault for real; faked are Whisper and the two models, where
tapeback ends (tests/fake_engine: people are tones, and the fakes hear them).
"""

import shutil
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tapeback.voice_profiles import profiles_path
from tests.calls import (
    CALL,
    LOUD,
    MINE,
    SESSION,
    TWO_PEOPLE,
    lines,
    note,
    old_profile,
    process,
    said,
    two_people,
)
from tests.fake_engine.tones import PEOPLE, PHONE, record
from tests.fake_pyannote import pyannote_output
from tests.fixtures import mock_whisper_by_channel, requires_pyannote

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


def test_a_fresh_install_tells_speakers_apart(runner, vault_env, nemotron, tmp_path):
    """Scenario: no extra, no token, and nothing asks for an account."""
    result = process(runner, two_people(tmp_path), [MINE], CALL)

    assert lines(vault_env) == TWO_PEOPLE
    assert "room_speakers" not in note(vault_env)
    assert "Diarization: Nemotron-3-Diarization on cpu\n" in result.output
    assert "token" not in result.output.lower()
    assert "Warning" not in result.output


def test_a_mono_file_is_diarized_too(runner, vault_env, nemotron, tmp_path):
    audio = record(tmp_path / "memo.wav", 6.5, [(0.0, 3.0, "Ann", LOUD), (3.0, 6.0, "Boris", LOUD)])

    speech = [said((0.0, 3.0, "First.")), said((3.0, 6.0, "Second."))]
    result = process(runner, audio, [], speech)

    assert lines(vault_env) == [
        "[00:00:00] **Speaker 1:** First.",
        "[00:00:03] **Speaker 2:** Second.",
    ]
    assert "\nDiarizing speakers...\n" in result.output
    assert "\nStage 'diarize' took " in result.output


def test_a_meeting_recorded_here_is_diarized(
    runner, vault_env, nemotron, fake_audio, fake_parecord, ctrl_c_while_recording
):
    """`tapeback start`, Ctrl+C, a note: nothing set up beforehand."""
    record(fake_audio / "fake.mic.wav", 4.0, [(0.0, 2.0, "Me", LOUD)])
    record(
        fake_audio / "fake.monitor.wav", 4.0, [(2.0, 3.0, "Ann", LOUD), (3.0, 4.0, "Boris", LOUD)]
    )
    model = mock_whisper_by_channel([MINE], [said((2.0, 3.0, "Yes."), (3.0, 4.0, "Go on."))])

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["start", SESSION, "--no-summarize", "--no-live"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Speaker 1:** Yes.",
        "[00:00:03] **Speaker 2:** Go on.",
    ]


def test_people_in_one_room_are_told_apart_too(runner, vault_env, nemotron, tmp_path):
    """Two at the microphone, which also hears the call: that is nobody in the room."""
    audio = record(
        tmp_path / "hybrid.wav",
        8.5,
        [(0.0, 2.0, "Ann", LOUD), (2.0, 5.0, "Cyril", 0.06), (5.0, 8.0, "Boris", LOUD)],
        [(2.0, 5.0, "Cyril", LOUD)],
    )
    room = [said((0.0, 2.0, "Bring the folder.")), said((5.0, 8.0, "Mark the page."))]

    process(runner, audio, room, [said((2.0, 5.0, "Can you hear me?"))], "--diarize-mic")

    assert lines(vault_env) == [
        "[00:00:00] **Room 1:** Bring the folder.",
        "[00:00:02] **Speaker 1:** Can you hear me?",
        "[00:00:05] **Room 2:** Mark the page.",
    ]
    assert "\nroom_speakers: true\n---\n" in note(vault_env)


@pytest.mark.parametrize(
    ("until", "labels"),
    [(7.4, ["Ann", "Speaker 1", "Ann"]), (8.0, ["Speaker 1", "Speaker 2", "Speaker 1"])],
    ids=["a word", "a tenth of the speech"],
)
def test_a_name_given_in_advance_goes_to_the_only_speaker(
    runner, vault_env, nemotron, tmp_path, until, labels
):
    """Boris puts in a word, which makes no second speaker of him, or says more than that."""
    audio = record(
        tmp_path / "call.wav",
        12.5,
        [(0.0, 2.0, "Me", LOUD)],
        [(2.0, 7.0, "Ann", LOUD), (7.0, until, "Boris", LOUD), (until, 12.0, "Ann", LOUD)],
    )
    speech = said((2.0, 7.0, "We ship."), (7.0, until, "Right."), (until, 12.0, "As planned."))

    result = process(runner, audio, [MINE], [speech], "--with", "Ann")

    assert [line.split("**")[1] for line in lines(vault_env)[1:]] == [f"{x}:" for x in labels]
    assert ("other side is not used: more than one" in result.output) == ("Ann" not in labels)


def test_words_where_the_engine_hears_nobody_are_the_other_sides(
    runner, vault_env, nemotron, tmp_path
):
    audio = record(tmp_path / "call.wav", 4.5, [(0.0, 2.0, "Me", LOUD)], [(2.0, 4.0, PHONE, LOUD)])

    process(runner, audio, [MINE], [said((2.0, 4.0, "Please hold."))])

    assert lines(vault_env)[1:] == ["[00:00:02] **Other:** Please hold."]


def test_a_short_reply_keeps_its_speaker(runner, vault_env, nemotron, tmp_path):
    """Scenario: one person talks, and the other answers "yes" between two sentences."""
    audio = record(
        tmp_path / "call.wav",
        7.5,
        [(0.0, 1.0, "Me", LOUD)],
        [(1.0, 3.0, "Ann", LOUD), (3.2, 3.6, "Boris", LOUD), (3.8, 7.0, "Ann", LOUD)],
    )
    exchange = said(
        (1.0, 3.0, "We ship on Friday?"), (3.2, 3.6, "Yes."), (3.8, 7.0, "Then tests first.")
    )

    process(runner, audio, [said((0.0, 1.0, "Hello."))], [exchange])

    assert lines(vault_env) == [
        "[00:00:00] **You:** Hello.",
        "[00:00:01] **Speaker 1:** We ship on Friday?",
        "[00:00:03] **Speaker 2:** Yes.",
        "[00:00:03] **Speaker 1:** Then tests first.",
    ]


def test_a_word_without_a_length_stays_with_who_said_it(runner, vault_env, nemotron, tmp_path):
    """Whisper gives one word in a hundred none. This one lies in the middle of Ann's long turn,
    just after Boris coughed over it."""
    speech = [(0.0, 20.0, "Ann", LOUD), (9.0, 9.6, "Boris", LOUD), (20.5, 24.0, "Boris", LOUD)]
    audio = record(tmp_path / "memo.wav", 24.5, speech)
    hers = said((0.0, 9.0, "We"), (10.0, 10.0, "ship"), (10.0, 20.0, "tomorrow."))

    process(runner, audio, [], [hers, said((20.5, 24.0, "Good."))])

    assert lines(vault_env) == [
        "[00:00:00] **Speaker 1:** We ship tomorrow.",
        "[00:00:20] **Speaker 2:** Good.",
    ]


def test_a_doubtful_word_stays_marked_under_its_speaker(runner, vault_env, nemotron, tmp_path):
    """Whisper was not sure of it, and the note says so in italics."""
    words = [(2.0, 3.0, "The"), (3.0, 4.0, "report", 0.2), (4.0, 5.0, "is ready.")]
    speech = [(2.0, 5.0, "The report is ready.", words), CALL[1]]

    process(runner, two_people(tmp_path), [MINE], speech)

    assert lines(vault_env)[1:] == [
        "[00:00:02] **Speaker 1:** The *report* is ready.",
        "[00:00:05] **Speaker 2:** Then we ship on Friday.",
    ]


def test_eight_speakers_name_the_other_engine(runner, vault_env, nemotron, tmp_path):
    """Scenario: eight is the most the engine finds, so a ninth person would be lost in them."""
    crowd = [(float(i), float(i + 1), who, LOUD) for i, who in enumerate(PEOPLE[1:])]
    audio = record(tmp_path / "town-hall.wav", 9.0, [], crowd)
    speech = [said((float(i), float(i + 1), f"Point {i}.")) for i in range(8)]

    result = process(runner, audio, [], speech)

    assert [line.split("**")[1] for line in lines(vault_env)] == [
        f"Speaker {i}:" for i in range(1, 9)
    ]
    assert (
        "Diarization found 8 speakers, the most Nemotron-3-Diarization can tell apart. If more "
        "people spoke, set TAPEBACK_DIARIZE_ENGINE=pyannote"
    ) in result.output


def test_seven_speakers_do_not(runner, vault_env, nemotron, tmp_path):
    crowd = [(float(i), float(i + 1), who, LOUD) for i, who in enumerate(PEOPLE[1:8])]
    audio = record(tmp_path / "town-hall.wav", 8.0, [], crowd)
    speech = [said((float(i), float(i + 1), f"Point {i}.")) for i in range(7)]

    result = process(runner, audio, [], speech)

    assert len(lines(vault_env)) == 7
    assert "the most" not in result.output


@requires_pyannote
def test_pyannote_chosen_diarizes_as_before_and_knows_the_same_voices(
    runner, vault_env, tmp_path, monkeypatch
):
    """Scenario: pyannote with its package and token, its own rules, and the learned voices."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    path = profiles_path()
    path.parent.mkdir(parents=True, mode=0o700)
    path.write_text(old_profile([1.0, 0.0]))
    output = pyannote_output(
        [(2.0, 5.0, "SPEAKER_00"), (5.0, 7.5, "SPEAKER_01"), (7.5, 8.0, "SPEAKER_00")],
        {"SPEAKER_00": [0.0, 1.0], "SPEAKER_01": [1.0, 0.0]},
    )
    # Half a second of another voice is pyannote's boundary put a word off, and is folded.
    speech = [CALL[0], said((5.0, 7.5, "Then we ship"), (7.5, 8.0, "on Friday."))]

    with patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: output):
        result = process(runner, two_people(tmp_path), [MINE], speech)

    assert lines(vault_env) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Speaker 1:** The report is ready.",
        "[00:00:05] **Ann:** Then we ship on Friday.",
    ]
    assert "Diarization: pyannote/speaker-diarization-3.1 on cpu" in result.output
