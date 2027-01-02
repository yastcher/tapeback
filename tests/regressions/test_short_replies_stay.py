"""Regression: "Agreed?" stood in the note and "Yes." did not.

The note left out every line under a second as noise that voice detection had let through. On
recorded calls two in three of those lines were words the recogniser was sure of: answers, and the
pieces a pause cuts off a longer sentence. Now only a hum and a guess are left out.
"""

import shutil

import pytest

from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Segment, Word
from tests.calls import lines, process
from tests.fixtures import create_stereo_wav_segments

QUIET, LOUD = 0.003, 0.5
META = TranscriptMeta(
    session_name="2026-12-27_10-00-00",
    audio_rel_path="attachments/2026-12-27_10-00-00.wav",
    duration_seconds=5.0,
    language="en",
    stt_model="gigaam-v4",
)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_an_answer_and_a_piece_before_a_pause_reach_the_note(runner, vault_env, tmp_path):
    audio = tmp_path / "call.wav"
    create_stereo_wav_segments(
        audio,
        48000,
        [
            (2.0, QUIET, LOUD),  # they ask
            (0.5, LOUD, QUIET),  # you answer
            (2.0, QUIET, LOUD),  # they ask again
            (0.5, LOUD, QUIET),  # "No."
            (1.5, QUIET, QUIET),  # you think
            (1.5, LOUD, QUIET),  # and go on in the same Whisper segment
            (0.5, QUIET, LOUD),  # they agree
        ],
    )
    monitor = [
        (0.0, 2.0, "Is the report ready?"),
        (2.5, 4.5, "And do we ship today?"),
        (8.0, 8.5, "", [(8.0, 8.5, "Fine.")]),
    ]
    mic = [
        (2.0, 2.5, "", [(2.0, 2.5, "Yes.")]),
        (4.5, 8.0, "", [(4.5, 5.0, "No."), (6.5, 7.2, "On"), (7.2, 8.0, "Friday.")]),
    ]

    process(runner, audio, mic, monitor, "--no-diarize")

    assert lines(vault_env) == [
        "[00:00:00] **Other:** Is the report ready?",
        "[00:00:02] **You:** Yes.",
        "[00:00:02] **Other:** And do we ship today?",
        "[00:00:04] **You:** No.",
        "[00:00:06] **You:** On Friday.",
        "[00:00:08] **Other:** Fine.",
    ]


@pytest.mark.parametrize(("sentence_seconds", "stays"), [(3.0, True), (0.1, False), (None, False)])
def test_a_word_of_one_letter_cut_off_a_sentence_is_no_hum(sentence_seconds, stays):
    """The diarizer gave the first word of a question to somebody else: in Russian "I have" and
    "but if" begin with such a word."""
    letter = "У"  # noqa: RUF001 -- Cyrillic
    word = Word(1.0, 1.1, f" {letter}", 1.0)
    piece = Segment(1.0, 1.1, letter, [word], "Speaker 1", source_duration=sentence_seconds)

    note = format_markdown([piece], META)

    assert (f"[00:00:01] **Speaker 1:** {letter}" in note.splitlines()) is stays


def _line_of(text: str, seconds: float, probability: float | None) -> list[str]:
    words = None if probability is None else [Word(1.0, 1.0 + seconds, text, probability)]
    note = format_markdown([Segment(1.0, 1.0 + seconds, text, words, speaker="You")], META)
    return [line for line in note.splitlines() if line.startswith("[00:")]


@pytest.mark.parametrize(
    ("text", "seconds", "probability", "stays"),
    [
        pytest.param("Yes.", 0.4, 0.7, True, id="sure enough"),
        pytest.param("Yes.", 0.4, 0.69, False, id="a guess"),
        pytest.param("Yes.", 1.0, 0.69, True, id="a guess that lasted a second"),
        pytest.param("Yes.", 0.4, None, True, id="a cloud model says nothing of how sure it is"),
        pytest.param("Mm-hmm.", 0.4, 0.95, False, id="a hum"),
        pytest.param("Mm-hmm.", 1.0, 0.95, False, id="a hum that lasted a second"),
        pytest.param("Mm-hmm. Uh-huh.", 3.0, 0.95, False, id="two hums in a breath"),
        pytest.param("Mm-hmm, sure.", 0.4, 0.95, True, id="a hum before a word"),
        pytest.param("15.", 0.4, 0.95, True, id="a number"),
    ],
)
def test_a_line_needs_words_and_under_a_second_certainty_too(text, seconds, probability, stays):
    expected = [f"[00:00:01] **You:** {text}"] if stays else []

    assert _line_of(text, seconds, probability) == expected
