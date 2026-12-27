"""Quiet system audio goes through the real process command, FFmpeg and the vault."""

import shutil
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tapeback.audio import _QuietSpeech, filter_monitor_segments, split_channels_16k
from tapeback.channel import load_stereo_channels
from tapeback.cli import cli
from tapeback.models import Segment
from tests.fake_pyannote import FakeAnnotation
from tests.fixtures import mock_whisper_by_channel, requires_pyannote

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required"),
]

# Tracked, generated speech: mic has "review the budget"; monitor has "Good morning everyone".
SPEECH_WAV = Path(__file__).resolve().parents[1] / "smoke" / "speech.wav"
MIC = [(0.5, 3.6, "Review the budget."), (4.5, 6.2, "Microphone echo.")]
WORDS = [(4.43, 5.05, "Good"), (5.05, 5.39, "morning"), (5.39, 6.03, "everyone.")]
NOISE_WORD = (6.65, 7.0, "phantom")
MISSING = "the other side was not recorded"


def _write_recording(
    path: Path,
    volume: float,
    noise: str = "",
    *,
    pad: float = 0,
    clip: tuple[float, float] | None = None,
) -> None:
    with wave.open(str(SPEECH_WAV), "rb") as source:
        rate = source.getframerate()
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, 2)
    mic = pcm[:, 0].astype(float) + pcm[:, 1] * 0.015
    monitor = pcm[:, 1].astype(float) * volume
    rng = np.random.default_rng(54)
    if noise == "pause":
        monitor[int(6.55 * rate) :] += rng.normal(0, 132, len(monitor) - int(6.55 * rate))
    if noise == "bursts":
        phase = np.arange(len(monitor)) / rate
        active = ((phase > 1.0) & (phase < 2.0)) | ((phase > 4.4) & (phase < 6.1))
        monitor += rng.normal(0, 132, len(monitor)) * active
    if noise == "hum":
        monitor += 180 * np.sin(2 * np.pi * 240 * np.arange(len(monitor)) / rate)
    if clip is not None:
        first, last = (int(seconds * rate) for seconds in clip)
        monitor[:first] = 0
        monitor[last:] = 0
    with wave.open(str(path), "wb") as wav:
        prefix = np.zeros((int(pad * rate), 2), dtype="<i2")
        frames = np.concatenate((prefix, np.stack((mic, monitor), axis=1)))
        wav.setparams((2, 2, rate, len(frames), "NONE", "not compressed"))
        wav.writeframes(np.rint(frames).astype("<i2").tobytes())


def _process(runner, vault, path, monitor, *, diarize=False, pad=0):
    mic = [(start + pad, end + pad, text) for start, end, text in MIC]
    model = mock_whisper_by_channel(mic_segments=mic, monitor_segments=monitor)
    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        args = ["process", str(path), "--name", "quiet-test", "--no-summarize"]
        result = runner.invoke(cli, args if diarize else [*args, "--no-diarize"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault / "meetings" / "quiet-test.md").read_text()
    assert " **You:** Review the budget." in note
    assert "Microphone echo" not in note
    return result.output, note


@pytest.mark.parametrize(
    ("volume", "noise", "audible"),
    [(0.04, "", True), (0, "", False), (0, "bursts", False), (0, "hum", False)],
)
def test_cloud_upload_keeps_quiet_speech_only_in_its_own_block(tmp_path, volume, noise, audible):
    path = tmp_path / "quiet-upload.wav"
    _write_recording(path, volume, noise, pad=5)
    _, raw, rate = load_stereo_channels(path)
    _, normalized = split_channels_16k(path, tmp_path)
    first = Segment(0, 5, "Guess from a silent upload.")
    second = Segment(5, len(raw) / rate, "Second upload.")
    kept, missing = filter_monitor_segments(
        [first, second], raw, rate, normalized, lambda _: None, upload_spans=True
    )
    assert kept == ([second] if audible else [])
    assert missing is not audible


def test_quiet_words_survive_but_a_guess_in_the_next_pause_does_not(runner, vault_env, tmp_path):
    path = tmp_path / "quiet.wav"
    _write_recording(path, 0.04, "pause")
    output, note = _process(
        runner,
        vault_env,
        path,
        [(4.43, 7.0, "Good morning everyone. phantom", [*WORDS, NOISE_WORD])],
    )
    assert "[00:00:04] **Other:** Good morning everyone." in note
    assert "phantom" not in note
    assert MISSING not in output


def test_a_confirmed_quiet_word_keeps_its_longer_source_duration(runner, vault_env, tmp_path):
    path = tmp_path / "very-quiet.wav"
    _write_recording(path, 0.03)
    output, note = _process(
        runner,
        vault_env,
        path,
        [(4.43, 6.03, "Good morning everyone.", WORDS)],
    )
    assert "[00:00:05] **Other:** morning\n" in note
    assert MISSING not in output


def test_a_quiet_word_without_a_length_is_heard_too(runner, vault_env, tmp_path):
    path = tmp_path / "quiet-no-length.wav"
    _write_recording(path, 0.04)
    words = [WORDS[0], (5.05, 5.05, "old"), *WORDS[1:]]
    _, note = _process(runner, vault_env, path, [(4.43, 6.03, "Good old morning everyone.", words)])
    assert "[00:00:04] **Other:** Good old morning everyone.\n" in note


def test_quiet_segment_without_word_times_is_preserved(runner, vault_env, tmp_path):
    path = tmp_path / "quiet-untimed.wav"
    _write_recording(path, 0.04)
    output, note = _process(runner, vault_env, path, [(4.5, 6.3, "Good morning everyone.")])
    assert "[00:00:04] **Other:** Good morning everyone." in note
    assert MISSING not in output


@pytest.mark.parametrize("noise", ["", "hum", "bursts"])
def test_below_old_floor_silence_and_noise_do_not_create_speech(runner, vault_env, tmp_path, noise):
    path = tmp_path / "not-speech.wav"
    _write_recording(path, 0, noise)
    output, note = _process(runner, vault_env, path, [(4.5, 6.0, "This never happened.")])
    assert "This never happened" not in note
    assert MISSING in output


def test_normal_system_audio_does_not_run_the_quiet_detector(runner, vault_env, tmp_path):
    path = tmp_path / "normal.wav"
    _write_recording(path, 1.0)
    with patch("faster_whisper.vad.get_speech_timestamps") as quiet_detector:
        output, note = _process(
            runner, vault_env, path, [(4.43, 6.03, "Good morning everyone.", WORDS)]
        )
    assert "[00:00:04] **Other:** Good morning everyone." in note
    assert MISSING not in output
    quiet_detector.assert_not_called()


def test_unavailable_quiet_detector_does_not_abort_the_note(runner, vault_env, tmp_path):
    path = tmp_path / "fallback.wav"
    _write_recording(path, 0.04)
    with patch(
        "faster_whisper.vad.get_speech_timestamps",
        side_effect=RuntimeError("internal diagnostic"),
    ) as quiet_detector:
        output, note = _process(
            runner, vault_env, path, [(4.43, 6.03, "Good morning everyone.", WORDS)]
        )
    assert "Good morning" not in note
    assert output.count("could not check quiet system audio") == 1
    assert "internal diagnostic" not in output
    assert MISSING in output
    assert quiet_detector.call_count == 1


def test_quiet_speech_crosses_a_detector_window_without_losing_a_word(runner, vault_env, tmp_path):
    path = tmp_path / "across-a-window.wav"
    pad = 25.2
    _write_recording(path, 0.04, pad=pad)
    shifted = [(start + pad, end + pad, word) for start, end, word in WORDS]
    output, note = _process(
        runner, vault_env, path, [(29.63, 31.23, "Good morning everyone.", shifted)], pad=pad
    )
    assert "[00:00:29] **Other:** Good morning everyone." in note
    assert MISSING not in output


@pytest.mark.parametrize(("rms", "kept"), [(99.0, False), (100.0, True), (101.0, True)])
def test_the_quiet_floor_includes_the_boundary(tmp_path, rms, kept):
    _, normalized = split_channels_16k(SPEECH_WAV, tmp_path)
    with wave.open(str(normalized), "rb") as wav:
        detector = _QuietSpeech(normalized, wav.getnframes(), lambda _message: None)
    assert detector.confirm(5.05, 5.39, rms) is kept


def test_a_brief_normal_word_does_not_mean_the_monitor_was_unrecorded(runner, vault_env, tmp_path):
    path = tmp_path / "brief.wav"
    _write_recording(path, 0.06, clip=(4.7, 4.9))
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")[1::2].astype(float)
    during_word = raw[int(4.7 * rate) : int(4.9 * rate)]
    enclosing_second = raw[rate * 4 : rate * 5]
    assert round(float(np.sqrt(np.mean(during_word**2)))) == 260
    assert round(float(np.sqrt(np.mean(enclosing_second**2)))) == 116

    output, _note = _process(runner, vault_env, path, [(4.7, 4.9, "Good", [(4.7, 4.9, "Good")])])
    assert MISSING not in output


@requires_pyannote
def test_the_quiet_monitor_can_be_diarized(runner, vault_env, tmp_path, monkeypatch):
    path = tmp_path / "diarize-quiet.wav"
    _write_recording(path, 0.04)
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    annotation = FakeAnnotation([(4.4, 6.4, "S0")])
    with patch("pyannote.audio.Pipeline.from_pretrained") as pipeline:
        pipeline.return_value.return_value = annotation
        output, note = _process(
            runner,
            vault_env,
            path,
            [(4.43, 6.03, "Good morning everyone.", WORDS)],
            diarize=True,
        )
    assert " **Speaker 1:** Good morning everyone." in note
    assert MISSING not in output
    assert pipeline.call_count == 1
