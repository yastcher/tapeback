"""A cloud model's phrases have no times of words, whisper-1's included: tapeback does not read
them, since they stray from the phrases (docs/spec/BACKLOG.md, section 11). Each phrase goes whole
to the voice with the longest turn in it.
"""

import shutil
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.fake_openai import reply, stt_endpoint
from tests.fake_pyannote import pyannote_output
from tests.fixtures import create_stereo_wav_segments, requires_pyannote

pytestmark = [
    requires_pyannote,
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
    pytest.mark.usefixtures("cpu_only"),
]

type Timed = tuple[str, float, float]

A, B = "SPEAKER_00", "SPEAKER_01"


@pytest.fixture
def process_call(runner, vault_env, monkeypatch):
    """`tapeback process` with whisper-1's answer for the other side and the turns heard there: the
    lines of the note."""

    def run(phrases: list[Timed], words: list[Timed], turns, *options) -> list[str]:
        monkeypatch.setenv("TAPEBACK_STT_MODEL", "whisper-1")
        monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
        audio = vault_env / "call.wav"
        create_stereo_wav_segments(audio, 16000, [(phrases[-1][2], 0, 0.5)])
        answer = {
            "text": " ".join(text for text, *_ in phrases),
            "language": "english",
            "duration": phrases[-1][2],
            "segments": [
                {"id": i, "start": start, "end": end, "text": f" {text}"}
                for i, (text, start, end) in enumerate(phrases)
            ],
            "words": [{"word": word, "start": start, "end": end} for word, start, end in words],
        }
        heard = pyannote_output(turns, {A: [1.0, 0.0], B: [0.0, 1.0]})

        with (
            stt_endpoint(monkeypatch, [(200, answer), reply("")]),
            patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: heard),
        ):
            result = runner.invoke(
                cli, ["process", str(audio), "--name", "whisper-1", "--no-summarize", *options]
            )

        assert result.exit_code == 0, result.output + repr(result.exception)
        note = (vault_env / "meetings" / "whisper-1.md").read_text()
        return [line for line in note.splitlines() if line.startswith("[00:")]

    return run


def test_two_people_who_say_the_same_stay_two(process_call):
    """The API gave the word of the second alone, and the first phrase must not take it."""
    phrases = [("Right.", 0.0, 2.0), ("Right.", 2.0, 4.0)]

    lines = process_call(phrases, [("Right", 2.0, 4.0)], [(0.0, 1.8, A), (2.0, 4.0, B)])

    assert lines == ["[00:00:00] **Speaker 1:** Right.", "[00:00:02] **Speaker 2:** Right."]


@pytest.mark.parametrize(
    ("last", "options", "label"),
    [(B, [], "Speaker 1"), (B, ["--with", "Ann"], "Speaker 1"), (A, ["--with", "Ann"], "Ann")],
    ids=["two people", "two people, one name", "one person, one name"],
)
def test_a_phrase_goes_whole_to_one(process_call, last, options, label):
    turns = [(0.0, 0.8, A), (1.7, 2.5, A), (2.5, 4.5, last)]
    words = [("So", 0.0, 0.8), ("wait", 1.7, 2.5), ("We", 2.5, 3.0), ("ship", 3.0, 3.5)]
    friday = [("on", 3.5, 4.0), ("Friday", 4.0, 4.5)]

    lines = process_call(
        [("So, wait. We ship on Friday.", 0.0, 4.5)], [*words, *friday], turns, *options
    )

    assert lines == [f"[00:00:00] **{label}:** So, wait. We ship on Friday."]
