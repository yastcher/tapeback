"""Takes merged into the stereo file: what a header says is not what a take holds."""

import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from tapeback._takes import _lay_out, _read_take, _Take, merge_takes
from tapeback.models import Gap
from tapeback.recorder import RecordingTooShort
from tests.fixtures import create_mono_wav_segments, create_session_file, wav_samples

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


def _killed(wav: Path) -> np.ndarray:
    """Zero the header's data size, as a SIGKILLed parecord leaves it; returns the data."""
    content = wav.read_bytes()
    size_at = content.index(b"data") + 4
    wav.write_bytes(content[:size_at] + struct.pack("<I", 0) + content[size_at + 4 :])
    return np.frombuffer(content[size_at + 4 :], dtype=np.int16)


def test_takes_of_killed_recorders_are_as_long_as_their_data_not_their_headers(tmp_path):
    """Both recorders SIGKILLed, so both headers say 0: read by them, two seconds of a
    meeting were "shorter than a second" and nothing was transcribed."""
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(2.0, 0.8)])
    create_mono_wav_segments(tmp_path / "mic.wav", 48000, [(2.0, 0.4)])
    monitor, mic = _killed(tmp_path / "monitor.wav"), _killed(tmp_path / "mic.wav")
    session = create_session_file(tmp_path / "session.json", wav_dir=tmp_path, rate=48000)

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    stereo = wav_samples(stereo_path).reshape(-1, 2)
    assert gaps == []
    assert stereo.shape == (96000, 2)
    assert np.array_equal(stereo[:, 0], mic)
    assert np.array_equal(stereo[:, 1], monitor)


RATE = 100  # frames per second: a layout counted in whole frames reads as seconds


def _take(seconds: float, start: float = 0.0, *, ended: bool = False) -> _Take:
    frames = round(seconds * RATE)
    return _Take(Path("take.wav"), 44, frames, frames, start, ended)


@pytest.mark.parametrize(
    ("mic", "monitor", "starts", "gaps", "total"),
    [
        pytest.param(
            [_take(2, ended=True), _take(2, start=1.5)],
            [_take(6)],
            [0, 400],
            [Gap("mic", 2.0, 4.0, restarted=True)],
            600,
            id="the take that ran to the stop ends with the channel that never died",
        ),
        pytest.param(
            [_take(1, ended=True), _take(1, start=3, ended=True), _take(1, start=7)],
            [_take(10)],
            [0, 300, 900],
            [Gap("mic", 1.0, 3.0, restarted=True), Gap("mic", 4.0, 9.0, restarted=True)],
            1000,
            id="a take between two restarts starts where the clock saw it start",
        ),
        pytest.param(
            [_take(2, ended=True), _take(1, start=2, ended=True), _take(1, start=5)],
            [_take(6)],
            [0, 200, 500],
            [Gap("mic", 3.0, 5.0, restarted=True)],
            600,
            id="a take the clock puts at the end of the one before leaves no gap",
        ),
        pytest.param(
            [_take(2, ended=True), _take(1, start=2.01, ended=True), _take(1, start=5)],
            [_take(6)],
            [0, 201, 500],
            [Gap("mic", 2.0, 2.01, restarted=True), Gap("mic", 3.01, 5.0, restarted=True)],
            600,
            id="a take the clock puts a frame after the end of the one before leaves a gap",
        ),
        pytest.param(
            [_take(2, ended=True), _take(1, start=1.5, ended=True), _take(1, start=5)],
            [_take(6)],
            [0, 200, 500],
            [Gap("mic", 3.0, 5.0, restarted=True)],
            600,
            id="a take the clock puts before the end of the one before starts after it",
        ),
        pytest.param(
            [_take(1, ended=True), _take(2, start=3)],
            [_take(1, ended=True), _take(2, start=3.5)],
            [0, 350],
            [Gap("mic", 1.0, 3.5, restarted=True), Gap("monitor", 1.0, 3.5, restarted=True)],
            550,
            id="when every channel was restarted the takes at the stop end together",
        ),
        pytest.param(
            [_take(2, ended=True), _take(0, 3, ended=True), _take(0, 33, ended=True), _take(1, 59)],
            [_take(60)],
            [0, 300, 3300, 5900],
            [Gap("mic", 2.0, 59.0, restarted=True)],
            6000,
            id="restarts that recorded nothing make one gap, not one each",
        ),
        pytest.param(
            [_take(2, ended=True), _take(3, start=5, ended=True)],
            [_take(60)],
            [0, 500],
            [Gap("mic", 2.0, 5.0, restarted=True), Gap("mic", 8.0, 60.0, restarted=False)],
            6000,
            id="a take that died and was never replaced sits by the clock, then a gap",
        ),
    ],
)
def test_takes_on_the_timeline(mic, monitor, starts, gaps, total):
    placed, length, found = _lay_out({"monitor": monitor, "mic": mic}, RATE)

    assert (placed["mic"], found, length) == (starts, gaps, total)


@pytest.mark.parametrize(("frames", "too_short"), [(47999, True), (48000, False)])
def test_a_recording_is_too_short_only_below_a_second_in_both_channels(tmp_path, frames, too_short):
    """A second in one channel is enough, even when the other recorded nothing at all:
    its recorder died before it wrote a file."""
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(frames / 48000, 0.8)])
    session = create_session_file(tmp_path / "session.json", wav_dir=tmp_path, rate=48000)

    if too_short:
        with pytest.raises(RecordingTooShort):
            merge_takes(session, tmp_path, 48000)
    else:
        stereo_path, _gaps = merge_takes(session, tmp_path, 48000)
        stereo = wav_samples(stereo_path).reshape(-1, 2)
        assert np.array_equal(stereo[:, 1], wav_samples(tmp_path / "monitor.wav"))
        assert not stereo[:, 0].any()


@pytest.mark.parametrize(
    ("content", "frames"),
    [
        pytest.param(None, 0, id="no file"),
        pytest.param(b"RIFF\x00", 0, id="shorter than its RIFF header"),
        pytest.param(
            b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + bytes(16), 0, id="no data chunk"
        ),
        pytest.param(
            b"RIFF\x00\x00\x00\x00WAVE"
            + b"LIST\x03\x00\x00\x00abc\x00"
            + b"data\x04\x00\x00\x00"
            + bytes(6),
            3,
            id="an odd chunk, padded, before the data",
        ),
    ],
)
def test_a_takes_data_is_found_past_the_chunks_before_it(tmp_path, content, frames):
    wav = tmp_path / "take.wav"
    if content is not None:
        wav.write_bytes(content)

    assert _read_take({"path": str(wav), "pid": 1, "start": 0.0}).frames == frames
