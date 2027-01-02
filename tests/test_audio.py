import shutil
import wave
from unittest.mock import patch

import numpy as np
import pytest

from tapeback._takes import merge_takes
from tapeback.audio import (
    convert_to_mono16k,
    gate_wav_inactive,
    merge_channels,
    split_channels_16k,
)
from tapeback.recorder import RecordingTooShort
from tests.fixtures import (
    create_mono_wav_segments,
    create_session_file,
    create_silent_wav,
    create_stereo_wav,
    wav_samples,
)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_merge_channels_pads_the_shorter_channel_instead_of_cutting_the_longer(tmp_path):
    """The mic, left, has a second; the system audio, right, half of one. Cutting to the
    shorter channel lost the end of the meeting (ADR-022)."""
    monitor = tmp_path / "monitor.wav"
    mic = tmp_path / "mic.wav"
    create_mono_wav_segments(monitor, 48000, [(0.5, 0.8)])
    create_mono_wav_segments(mic, 48000, [(1.0, 0.4)])

    stereo_path = merge_channels(monitor, mic, tmp_path / "output", 48000)

    with wave.open(str(stereo_path), "rb") as wf:
        assert (wf.getnchannels(), wf.getnframes()) == (2, 48000)
    stereo = wav_samples(stereo_path).reshape(-1, 2)
    assert np.array_equal(stereo[:, 0], wav_samples(mic))
    assert np.array_equal(stereo[:24000, 1], wav_samples(monitor))
    assert not stereo[24000:, 1].any()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_convert_to_mono16k(tmp_path):
    """Convert a WAV file to 16kHz mono."""

    input_file = tmp_path / "input.wav"
    output_dir = tmp_path / "output"

    create_silent_wav(input_file, sample_rate=44100)

    result = convert_to_mono16k(input_file, output_dir)

    assert result.exists()
    with wave.open(str(result), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_split_channels_16k(tmp_path):
    """Split stereo into two mono 16kHz WAVs."""

    stereo = tmp_path / "stereo.wav"
    output_dir = tmp_path / "output"

    create_stereo_wav(
        stereo, duration=1.0, sample_rate=48000, left_amplitude=0.8, right_amplitude=0.3
    )

    mic_16k, monitor_16k = split_channels_16k(stereo, output_dir)

    assert mic_16k.exists()
    assert monitor_16k.exists()

    # Verify both are mono 16kHz
    with wave.open(str(mic_16k), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000

    with wave.open(str(monitor_16k), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000


def test_gate_wav_inactive_silences_listening_region(tmp_path):
    """gate_wav_inactive zeroes the listening half of a 16k mic WAV in place."""
    sr_16k = 16000
    raw_sr = 48000
    mic_path = tmp_path / "mic_16k.wav"
    samples = np.full(2 * sr_16k, 8000, dtype=np.int16)
    with wave.open(str(mic_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr_16k)
        wf.writeframes(samples.tobytes())

    # User speaks the first second, listens the second (mic quiet, monitor loud).
    mic_raw = np.concatenate([np.full(raw_sr, 5000.0), np.zeros(raw_sr)]).astype(np.float32)
    monitor_raw = np.concatenate([np.zeros(raw_sr), np.full(raw_sr, 5000.0)]).astype(np.float32)

    gate_wav_inactive(mic_path, mic_raw, monitor_raw, raw_sr)

    with wave.open(str(mic_path), "rb") as wf:
        out = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert np.any(out[:sr_16k] != 0)
    assert np.all(out[sr_16k:] == 0)


@pytest.mark.parametrize(
    ("mic", "monitor", "kept"),
    [(129, 1000, False), (130, 1000, True), (131, 1000, True), (1, 0, True), (1, 7, True)],
)
def test_a_model_given_speech_alone_is_spared_only_the_loudspeakers(tmp_path, mic, monitor, kept):
    """A quiet microphone is the user's, however quiet: this model makes nothing up over it."""
    path = tmp_path / "mic_16k.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, 16000, 0, "NONE", ""))
        wf.writeframes(np.full(1600, 8000, dtype=np.int16).tobytes())
    mic_raw, monitor_raw = (np.full(4800, level, dtype=np.int16) for level in (mic, monitor))

    gate_wav_inactive(path, mic_raw, monitor_raw, 48000, given="speech")

    with wave.open(str(path), "rb") as wf:
        out = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert out.tolist() == [8000 if kept else 0] * 1600


def test_takes_that_recorded_nothing_are_too_short_to_merge(tmp_path):
    """Recorders that died before writing a header leave empty files: neither channel
    holds a second, so there is nothing to transcribe."""
    for name in ("monitor.wav", "mic.wav"):
        (tmp_path / name).write_bytes(b"")
    session = create_session_file(tmp_path / "session.json", wav_dir=tmp_path) | {"rate": 48000}

    with pytest.raises(RecordingTooShort) as raised:
        merge_takes(session, tmp_path, 48000)

    assert str(raised.value) == (
        "Less than a second of sound was recorded: nothing to transcribe. "
        f"Its audio stays in {tmp_path}."
    )


def test_ffmpeg_not_found(tmp_path):
    """Should give clear error when ffmpeg is not installed."""

    monitor = tmp_path / "monitor.wav"
    mic = tmp_path / "mic.wav"
    create_silent_wav(monitor)
    create_silent_wav(mic)

    with (
        patch("tapeback.audio.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="ffmpeg not found"),
    ):
        merge_channels(monitor, mic, tmp_path / "output", 48000)
