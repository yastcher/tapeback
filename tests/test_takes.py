"""Takes merged into the stereo file: what a header says is not what a take holds."""

import shutil
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tapeback._session import Take
from tapeback._takes import _lay_out, _read_take, _Take, merge_takes
from tapeback.models import Gap
from tapeback.recorder import RecordingTooShort
from tests.fixtures import create_mono_wav_segments, create_session_file, wav_samples

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


def _killed(wav: Path, says: int) -> np.ndarray:
    """Leave another data size in the header, as a SIGKILLed parecord does; returns the data."""
    content = wav.read_bytes()
    size_at = content.index(b"data") + 4
    wav.write_bytes(content[:size_at] + struct.pack("<I", says) + content[size_at + 4 :])
    return np.frombuffer(content[size_at + 4 :], dtype=np.int16)


@pytest.mark.parametrize("says", [0, 96000], ids=["nothing", "what it held a second before"])
def test_takes_of_killed_recorders_are_as_long_as_their_data_not_their_headers(tmp_path, says):
    """Both recorders SIGKILLed, so both headers say 0: read by them, two seconds of a
    meeting were "shorter than a second" and nothing was transcribed."""
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(2.0, 0.8)])
    create_mono_wav_segments(tmp_path / "mic.wav", 48000, [(2.0, 0.4)])
    monitor, mic = (_killed(tmp_path / f"{channel}.wav", says) for channel in ("monitor", "mic"))
    session = create_session_file(tmp_path / "session.json", wav_dir=tmp_path, rate=48000)

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    stereo = wav_samples(stereo_path).reshape(-1, 2)
    assert gaps == []
    assert stereo.shape == (96000, 2)
    assert np.array_equal(stereo[:, 0], mic)
    assert np.array_equal(stereo[:, 1], monitor)


RATE = 100  # frames per second: a layout counted in whole frames reads as seconds
STOP = 22.0


def _take(*heard: tuple[float, float], ran=(0.0, STOP), died: bool = False) -> _Take:
    """A take that holds so many seconds of sound, heard from that second on, for each pair."""
    marks, frames = [], 0
    for seconds, since in heard:
        marks.append((frames, since))
        frames += round(seconds * RATE)
    marks = marks or [(0, ran[0])]
    start, until = ran
    return _Take(Path("take.wav"), 44, frames, frames, tuple(marks), start, until, died)


WHOLE = [_take((21.9, 0.1))]


@pytest.mark.parametrize(
    ("mic", "monitor", "starts", "gaps", "total"),
    [
        pytest.param(
            [_take((21.71, 0.29))], WHOLE, [0], [], 2190, id="two that began within a buffer"
        ),
        pytest.param(
            [_take((21.7, 0.3))],
            WHOLE,
            [20],
            [],
            2190,
            id="one that began a fifth of a second later",
        ),
        pytest.param(
            [_take((18.91, 3.09))],
            WHOLE,
            [299],
            [],
            2190,
            id="a device that woke in under three seconds",
        ),
        pytest.param(
            [_take((18.9, 3.1))],
            WHOLE,
            [300],
            [Gap("mic", 0.0, 3.0, "no sound")],
            2190,
            id="one that took three",
        ),
        pytest.param(
            [_take((8, 14.0))],
            [_take((14, 8.0))],
            [1400],
            [Gap("mic", 0.0, 14.0, "no sound"), Gap("monitor", 0.0, 8.0, "no sound")],
            2200,
            id="both late: the timeline starts with the recording",
        ),
        pytest.param(
            [_take((19, 3.0))],
            [_take((19, 3.0))],
            [300],
            [Gap("mic", 0.0, 3.0, "no sound"), Gap("monitor", 0.0, 3.0, "no sound")],
            2200,
            id="both late by three seconds",
        ),
        pytest.param(
            [_take((4, 0.1), (11.9, 10.1))],
            WHOLE,
            [0, 1000],
            [Gap("mic", 4.0, 10.0, "no sound")],
            2190,
            id="a break in the sound of one recorder",
        ),
        pytest.param(
            [_take((4, 0.1), (15.91, 6.09))],
            WHOLE,
            [0, 599],
            [],
            2190,
            id="a break too short to tell of moves the words all the same",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 2.9), died=True), _take((17, 5.0), ran=(3.9, STOP))],
            WHOLE,
            [0, 490],
            [Gap("mic", 2.0, 4.9, "restarted")],
            2190,
            id="a recorder that died and the next one",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 4.0), died=True), _take((15, 7.0), ran=(5.0, STOP))],
            WHOLE,
            [0, 690],
            [Gap("mic", 2.0, 6.9, "restarted")],
            2190,
            id="neither of the two ran for long without sound",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 2.1), died=True), _take((19.9, 2.1), ran=(2.1, STOP))],
            WHOLE,
            [0, 200],
            [],
            2190,
            id="a take heard as the one before it ended",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 2.1), died=True), _take((19.89, 2.11), ran=(2.1, STOP))],
            WHOLE,
            [0, 201],
            [Gap("mic", 2.0, 2.01, "restarted")],
            2190,
            id="one heard a frame later",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 1.5), died=True), _take((20, 1.5), ran=(1.5, STOP))],
            WHOLE,
            [0, 200],
            [],
            2200,
            id="a take the clock puts inside the one before it starts after it",
        ),
        pytest.param(
            [
                _take((2, 0.1), ran=(0.0, 2.5), died=True),
                _take(ran=(3.5, 3.6), died=True),
                _take(ran=(5.6, 5.7), died=True),
                _take((12, 10.0), ran=(9.7, STOP)),
            ],
            WHOLE,
            [0, 990],
            [Gap("mic", 2.0, 9.9, "restarted")],
            2190,
            id="restarts that recorded nothing make one gap",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 12.1), died=True), _take((8, 14.0), ran=(13.1, STOP))],
            WHOLE,
            [0, 1390],
            [Gap("mic", 2.0, 13.9, "no sound")],
            2190,
            id="a recorder that got no sound for long before it died",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 2.5), died=True), _take((8, 14.0), ran=(3.5, STOP))],
            WHOLE,
            [0, 1390],
            [Gap("mic", 2.0, 13.9, "no sound")],
            2190,
            id="a restarted one that got no sound for long",
        ),
        pytest.param(
            [_take((2, 0.1), ran=(0.0, 2.5), died=True)],
            WHOLE,
            [0],
            [Gap("mic", 2.0, 21.9, "not restarted")],
            2190,
            id="a recorder that died and was never restarted",
        ),
        pytest.param(
            [_take((6, 0.1), ran=(0.0, 6.5), died=True)],
            [_take((6, 0.1), ran=(0.0, 6.5), died=True)],
            [0],
            [Gap("mic", 6.0, 21.9, "not restarted"), Gap("monitor", 6.0, 21.9, "not restarted")],
            600,
            id="both dead and never restarted: told to the stop, not padded to it",
        ),
        pytest.param(
            [_take((18.91, 0.1))], WHOLE, [0], [], 2190, id="sound that ended just before the stop"
        ),
        pytest.param(
            [_take((18.9, 0.1))],
            WHOLE,
            [0],
            [Gap("mic", 18.9, 21.9, "no sound")],
            2190,
            id="sound that ended three seconds before it keeps its words where they were",
        ),
        pytest.param(
            [_take((6, 0.1))],
            [_take((7, 0.1))],
            [0],
            [Gap("mic", 6.0, 21.9, "no sound"), Gap("monitor", 7.0, 21.9, "no sound")],
            700,
            id="both sides lost for good",
        ),
        pytest.param(
            [_take()],
            WHOLE,
            [],
            [Gap("mic", 0.0, 21.9, "no sound")],
            2190,
            id="a side that got nothing until the stop",
        ),
        pytest.param(
            [_take((6, 0.1), ran=(0.0, 6.1))],
            WHOLE,
            [0],
            [Gap("mic", 6.0, 21.9, "not restarted")],
            2190,
            id="a recorder that died with nobody watching",
        ),
        pytest.param(
            [_take((4, 0.1), (12, 14.0), ran=(0.0, STOP))],
            WHOLE,
            [0, 990],
            [Gap("mic", 4.0, 9.9, "no sound")],
            2190,
            id="sound cannot have been heard after the stop: it was late when the watch saw it",
        ),
    ],
)
def test_takes_on_the_timeline(mic, monitor, starts, gaps, total):
    placed, length, found = _lay_out({"monitor": monitor, "mic": mic}, RATE, STOP)

    assert ([at for _stretch, at in placed["mic"]], _rounded(found), length) == (
        starts,
        gaps,
        total,
    )


def _rounded(gaps: list[Gap]) -> list[Gap]:
    return [replace(gap, start=round(gap.start, 6), end=round(gap.end, 6)) for gap in gaps]


@pytest.mark.parametrize(
    ("mic", "starts", "gaps"),
    [
        ([(5, 0.0, False)], [0], []),
        (
            [(2, 0.0, True), (3, 6.0, False)],
            [0, 600],
            [Gap("mic", 2.0, 6.0, "restarted")],
        ),
        (
            [(2, 0.0, True), (3, 6.0, True)],
            [0, 600],
            [Gap("mic", 2.0, 6.0, "restarted"), Gap("mic", 9.0, 22.0, "not restarted")],
        ),
    ],
)
def test_an_older_tapeback_s_takes_stand_where_it_says_they_start(tmp_path, mic, starts, gaps):
    """It did not note when sound came, nor until when a recorder ran, and its `ended` is True."""

    def read(name: str, seconds: float, start: float, ended: bool) -> _Take:
        wav = tmp_path / f"{name}.wav"
        create_mono_wav_segments(wav, RATE, [(seconds, 0.5)])
        take = Take(path=str(wav), pid=1, start=start)
        return _read_take(Take(**take, ended=True) if ended else take)

    placed, length, found = _lay_out(
        {
            "monitor": [read("monitor", 22, 0.0, False)],
            "mic": [read(f"mic{n}", *take) for n, take in enumerate(mic)],
        },
        RATE,
        0.0,
    )

    assert ([at for _stretch, at in placed["mic"]], found, length) == (starts, gaps, 2200)


def _session_of(tmp_path, mic, monitor):
    """A session of one take on each side, with what was noted of it, stopped after 4 s."""
    session = create_session_file(
        tmp_path / "session.json", wav_dir=tmp_path, rate=48000, stopped=4.0
    )
    session["takes"]["mic"][0].update(mic)
    session["takes"]["monitor"][0].update(monitor)
    return session


def test_a_microphone_that_woke_a_second_late_is_heard_when_it_was(tmp_path):
    """Laid from the start, the two sides of the call stood a second apart."""
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(3.0, 0.8)])
    create_mono_wav_segments(tmp_path / "mic.wav", 48000, [(2.0, 0.4)])
    session = _session_of(
        tmp_path, {"heard": [(0, 1.5)], "until": 3.5}, {"heard": [(0, 0.5)], "until": 3.5}
    )

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    stereo = wav_samples(stereo_path).reshape(-1, 2)
    assert gaps == []
    assert not stereo[:48000, 0].any()
    assert np.array_equal(stereo[48000:, 0], wav_samples(tmp_path / "mic.wav"))
    assert np.array_equal(stereo[:, 1], wav_samples(tmp_path / "monitor.wav"))


def test_sound_nobody_looked_at_before_the_stop_is_heard_up_to_it(tmp_path):
    """The microphone came alive in the last second of a call, after the watch's last look. That
    second stood at the start of the call."""
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(4.0, 0.8)])
    create_mono_wav_segments(tmp_path / "mic.wav", 48000, [(0.5, 0.4)])
    session = _session_of(tmp_path, {"until": 4.0}, {"heard": [(0, 0.0)], "until": 4.0})

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    mic = wav_samples(stereo_path).reshape(-1, 2)[:, 0]
    assert gaps == [Gap("mic", 0.0, 3.5, "no sound")]
    assert not mic[:168000].any()
    assert np.array_equal(mic[168000:], wav_samples(tmp_path / "mic.wav"))


def test_what_was_lost_in_the_middle_of_a_take_is_silence_where_it_was(tmp_path):
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(4.0, 0.8)])
    create_mono_wav_segments(tmp_path / "mic.wav", 48000, [(0.5, 0.4), (0.5, 0.2)])
    session = _session_of(
        tmp_path,
        {"heard": [(0, 0.0), (48000, 3.5)], "until": 4.0},
        {"heard": [(0, 0.0)], "until": 4.0},
    )

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    mic, heard = wav_samples(stereo_path).reshape(-1, 2)[:, 0], wav_samples(tmp_path / "mic.wav")
    assert gaps == [Gap("mic", 0.5, 3.5, "no sound")]
    assert np.array_equal(mic[:24000], heard[:24000])
    assert not mic[24000:168000].any()
    assert np.array_equal(mic[168000:], heard[24000:])


def test_a_recorder_that_never_wrote_a_file_leaves_what_the_other_one_recorded(tmp_path):
    create_mono_wav_segments(tmp_path / "monitor.wav", 48000, [(2.0, 0.8)])
    session = _session_of(tmp_path, {"ended": 0.5}, {"heard": [(0, 0.0)], "until": 4.0})

    stereo_path, gaps = merge_takes(session, tmp_path, 48000)

    stereo = wav_samples(stereo_path).reshape(-1, 2)
    assert gaps == [Gap("mic", 0.0, 4.0, "not restarted")]
    assert np.array_equal(stereo[:, 1], wav_samples(tmp_path / "monitor.wav"))
    assert not stereo[:, 0].any()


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
