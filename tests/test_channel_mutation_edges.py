"""Regression edges for preserving quiet system-audio words."""

import numpy as np
import pytest

from tapeback import channel
from tapeback.audio import _QuietSpeech, filter_monitor_segments
from tapeback.channel import filter_silent_segments, is_silent_throughout
from tapeback.models import Segment, Word


@pytest.mark.parametrize(
    ("source_duration", "expected_duration"),
    [(None, 0.75), (0.5, 0.75), (1.5, 1.5)],
)
def test_quiet_word_keeps_actual_source_duration(source_duration, expected_duration):
    """Retain the original speech span, not an arbitrary one-second floor or timestamp.

    The word itself is unusually short, but the surrounding ASR segment was speech.
    The formatter uses source_duration to distinguish a quiet real word from an
    artifact; inflating that value can also admit artifacts.
    """
    sample_rate = 16
    channel = np.full(10 * sample_rate, 120, dtype=np.int16)
    word = Word(start=8.25, end=8.5, word="Yes", probability=0.9)
    original = Segment(
        start=8.0,
        end=8.75,
        text="Yes",
        words=[word],
        speaker="Other",
        source_duration=source_duration,
    )

    result = filter_silent_segments(
        [original], channel, sample_rate, confirm_quiet=lambda _start, _end, _rms: True
    )

    assert result == [
        Segment(
            start=8.25,
            end=8.5,
            text="Yes",
            words=[word],
            speaker="Other",
            source_duration=expected_duration,
        )
    ]


@pytest.mark.parametrize(
    ("samples", "expected"),
    [([], True), ([0, 0, 0, 0, 0], True), ([0, 0, 0, 0, 200], False)],
)
def test_system_audio_silence_counts_the_partial_final_second(samples, expected):
    """An audible last partial second is enough to establish that audio was recorded."""
    assert is_silent_throughout(np.array(samples, dtype=np.int16), 4) is expected


def test_silence_scan_work_is_bounded_by_recording_seconds(monkeypatch):
    """A silent recording must not trigger a scan proportional to its sample count."""
    rate = 16000
    samples = np.zeros(2 * rate + rate // 2, dtype=np.int16)
    actual_rms = channel._rms_for_range
    evaluations = 0

    def bounded_rms(start, end, values, sample_rate):
        nonlocal evaluations
        evaluations += 1
        # Allow one extra empty window; this budget only rejects runaway scans.
        assert evaluations <= 4
        return actual_rms(start, end, values, sample_rate)

    monkeypatch.setattr(channel, "_rms_for_range", bounded_rms)

    assert channel.is_silent_throughout(samples, rate)


@pytest.mark.parametrize(
    ("level", "vad_speech", "kept"),
    [
        (200, False, True),
        (199, True, True),
        (199, False, False),
        (100, True, True),
        (99, True, False),
        (0, True, False),
    ],
)
def test_text_upload_retains_short_response_at_speech_floor(
    tmp_path, monkeypatch, level, vad_speech, kept
):
    """Normal-level evidence is sufficient; quiet speech needs VAD and a lower floor."""
    rate = 16000
    raw = np.zeros(10 * rate, dtype=np.int16)
    raw[8 * rate : 9 * rate] = level
    block = Segment(start=2.0, end=10.0, text="Yes")
    detected = ((8 * rate, 9 * rate),) if vad_speech else ()
    monkeypatch.setattr(_QuietSpeech, "_read_window", lambda _self, _window: detected)

    result, missing = filter_monitor_segments(
        [block], raw, rate, tmp_path / "synthetic.wav", lambda _report: None, upload_spans=True
    )

    assert result == ([block] if kept else [])
    assert missing is not kept
