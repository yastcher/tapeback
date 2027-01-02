"""A speaker's voice (ADR-023): what the voice model hears of a recording.

tests/voice_reference.npz is what the stack the profiles were made with heard in
tests/smoke/speech.wav on 2026-12-26: torchaudio 2.11's Kaldi filterbank, every 24th frame, and
the voice pyannote.audio 4.0.7 made of it. The e2e suite holds the real model to the voice.
"""

import wave

import numpy as np
import pytest

from tapeback._voice import fbank, voices_of
from tapeback.models import DiarizationSegment
from tapeback.speaker_merge import voice_pieces
from tests.fake_engine import install_voice_model
from tests.fake_engine.tones import record
from tests.fixtures import REPO_ROOT


@pytest.mark.parametrize("channel", ["mic", "monitor"])
def test_the_filterbank_is_the_one_the_profiles_were_made_with(channel):
    reference = np.load(REPO_ROOT / "tests" / "voice_reference.npz")
    with wave.open(str(REPO_ROOT / "tests" / "smoke" / "speech.wav"), "rb") as wav:
        both = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).reshape(-1, 2)
    speech = both[:, ("mic", "monitor").index(channel)]
    speech = speech[int(reference[f"{channel}_from"]) : int(reference[f"{channel}_to"])]

    features = fbank(speech)

    assert features.shape == {"mic": (302, 80), "monitor": (137, 80)}[channel]
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[::24], reference[f"{channel}_features"], atol=1e-3)


def _voices(tmp_path, *speech: tuple[float, float, str], turns: list[DiarizationSegment]):
    end = max(end for _, end, _ in speech)
    audio = record(tmp_path / "16k.wav", end, [(*s, 0.5) for s in speech], rate=16000)
    return voices_of(audio, turns, print)


@pytest.mark.parametrize(
    ("start", "end", "known"),
    # From 2.88 on, six seconds later less 2.88 is a hair under six in floating point.
    [(0.0, 5.9, False), (0.0, 6.0, True), (0.0, 6.1, True), (2.88, 9.5, True)],
)
def test_a_voice_takes_six_seconds_of_speech(tmp_path, monkeypatch, start, end, known):
    install_voice_model(tmp_path, monkeypatch)
    turns = [DiarizationSegment("SPEAKER_00", start, end)]

    voices = _voices(tmp_path, (start, end, "Ann"), turns=turns)

    assert list(voices) == (["SPEAKER_00"] if known else [])


def test_a_voice_holds_nobody_elses_speech(tmp_path, monkeypatch):
    """Boris talks over the end of Ann's turn: that part is left out of both voices."""
    install_voice_model(tmp_path, monkeypatch)
    ann, both, boris = (0.0, 8.0, "Ann"), (8.0, 10.0, "Cyril"), (10.0, 18.0, "Boris")
    overlapping = [
        DiarizationSegment("SPEAKER_00", 0.0, 10.0),
        DiarizationSegment("SPEAKER_01", 8.0, 18.0),
    ]

    mixed = _voices(tmp_path, ann, both, boris, turns=overlapping)

    alone = [
        DiarizationSegment("SPEAKER_00", 0.0, 8.0),
        DiarizationSegment("SPEAKER_01", 10.0, 18.0),
    ]
    assert mixed == _voices(tmp_path, ann, both, boris, turns=alone)
    assert float(np.dot(mixed["SPEAKER_00"], mixed["SPEAKER_01"])) < 0.01
    assert float(np.linalg.norm(mixed["SPEAKER_00"])) == pytest.approx(1.0)


@pytest.mark.parametrize(("seconds", "known"), [(1.9, False), (2.0, True)])
def test_speech_in_short_scraps_is_no_voice(tmp_path, monkeypatch, seconds, known):
    """Ten turns, long enough together. Under two seconds there is no voice to hear in one."""
    install_voice_model(tmp_path, monkeypatch)
    turns = [DiarizationSegment("SPEAKER_00", i * 3.0, i * 3.0 + seconds) for i in range(10)]

    voices = _voices(tmp_path, *((t.start, t.end, "Ann") for t in turns), turns=turns)

    assert list(voices) == (["SPEAKER_00"] if known else [])


def test_the_voice_model_is_not_fetched_when_nobody_has_a_voice(tmp_path, monkeypatch):
    asked = install_voice_model(tmp_path, monkeypatch)

    _voices(tmp_path, (0.0, 3.0, "Ann"), turns=[DiarizationSegment("SPEAKER_00", 0.0, 3.0)])

    assert asked == []


def _turns(*spans: tuple[float, float]) -> list[DiarizationSegment]:
    return [DiarizationSegment("SPEAKER_00", start, end) for start, end in spans]


def test_a_long_speech_is_heard_all_through():
    """An hour of one person is sixteen pieces of six seconds from every part of it."""
    pieces = voice_pieces(_turns((0.0, 3600.0)), "SPEAKER_00")

    assert len(pieces) == 16
    assert {seconds for _, seconds in pieces} == {6.0}
    assert (pieces[0][0], pieces[-1][0]) == (0.0, 3372.0)


def test_the_longest_pieces_are_taken_first():
    """Sixteen of thirty-eight: all of five and of four seconds, and one of those of three and a
    half."""
    seconds = [3.0] * 20 + [3.5] * 3 + [4.0] * 5 + [5.0] * 10
    speech = [(i * 10.0, length) for i, length in enumerate(seconds)]

    pieces = voice_pieces(_turns(*((at, at + length) for at, length in speech)), "SPEAKER_00")

    assert pieces == [speech[20], *speech[23:]]
