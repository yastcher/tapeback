"""Diarizer tests — speaker identification, assignment, channel analysis, silence splitting."""

import itertools
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydantic import SecretStr

from tapeback._pyannote import Diarizer
from tapeback.channel import (
    classify_segment_by_channel,
    identify_user_speaker,
    load_stereo_channels,
    split_on_silence,
)
from tapeback.diarizer import (
    _resegment_by_words,
    assign_speakers,
    consolidate_segments,
    merge_channel_segments,
)
from tapeback.models import DiarizationSegment, Segment, Word
from tapeback.settings import Settings
from tests.fake_pyannote import FakeAnnotation, by_pyannote, pyannote_output
from tests.fixtures import (
    create_mono_wav,
    create_stereo_wav,
    create_stereo_wav_segments,
    requires_pyannote,
)

# --- Diarizer init / diarize ---


@requires_pyannote
def test_diarizer_init_without_token(tmp_vault):
    """Diarizer should raise RuntimeError when hf_token is empty."""

    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr(""))

    with pytest.raises(RuntimeError, match="HuggingFace token required"):
        Diarizer(settings)


@requires_pyannote
def test_diarizer_clustering_threshold(tmp_vault):
    """Diarizer should apply custom clustering_threshold, skip when None."""

    # With threshold — should call instantiate
    settings_with = Settings(
        vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu", clustering_threshold=0.85
    )
    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_pipeline = MagicMock()
        mock_cls.from_pretrained.return_value = mock_pipeline
        mock_pipeline.parameters.return_value = {
            "clustering": {"method": "centroid", "min_cluster_size": 12, "threshold": 0.7},
            "segmentation": {"min_duration_off": 0.0},
        }
        Diarizer(settings_with)

    mock_pipeline.instantiate.assert_called_once()
    assert mock_pipeline.instantiate.call_args[0][0]["clustering"]["threshold"] == 0.85

    # Without threshold — should not touch params
    settings_without = Settings(
        vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu", clustering_threshold=None
    )
    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_pipeline = MagicMock()
        mock_cls.from_pretrained.return_value = mock_pipeline
        Diarizer(settings_without)

    mock_pipeline.parameters.assert_not_called()
    mock_pipeline.instantiate.assert_not_called()


@requires_pyannote
def test_diarize_returns_segments(tmp_vault):
    """Diarizer.diarize should return list of DiarizationSegment."""

    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")

    mock_turn_1 = MagicMock()
    mock_turn_1.start = 0.0
    mock_turn_1.end = 3.0
    mock_turn_2 = MagicMock()
    mock_turn_2.start = 3.5
    mock_turn_2.end = 7.0

    mock_annotation = MagicMock()
    mock_annotation.itertracks.return_value = [
        (mock_turn_1, None, "SPEAKER_00"),
        (mock_turn_2, None, "SPEAKER_01"),
    ]

    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_pipeline = MagicMock()
        mock_cls.from_pretrained.return_value = mock_pipeline
        mock_pipeline.return_value = mock_annotation

        diarizer = Diarizer(settings)
        result = diarizer.diarize(Path("/fake/audio.wav")).segments

    assert len(result) == 2
    assert result[0].speaker == "SPEAKER_00"
    assert result[0].start == 0.0
    assert result[0].end == 3.0
    assert result[1].speaker == "SPEAKER_01"


@requires_pyannote
def test_diarize_falls_back_to_cpu_on_cublas_error(tmp_vault):
    """cuBLAS load failure must trigger CPU fallback.

    Regression: the old substring check (`"CUDA" not in str(exc)`) missed
    cuBLAS/cuDNN library errors and re-raised instead of falling back.
    """
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")

    mock_turn = MagicMock()
    mock_turn.start = 0.0
    mock_turn.end = 1.0
    mock_annotation = MagicMock()
    mock_annotation.itertracks.return_value = [(mock_turn, None, "SPEAKER_00")]

    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_pipeline = MagicMock()
        mock_cls.from_pretrained.return_value = mock_pipeline
        mock_pipeline.side_effect = [
            RuntimeError("libcublas.so.11: cannot open shared object file"),
            mock_annotation,
        ]

        diarizer = Diarizer(settings)
        result = diarizer.diarize(Path("/fake/audio.wav")).segments

    assert mock_pipeline.call_count == 2  # retried on CPU after fallback
    assert result[0].speaker == "SPEAKER_00"


@requires_pyannote
def test_diarize_propagates_non_cuda_error(tmp_vault):
    """A non-CUDA RuntimeError must propagate, not silently retry on CPU."""
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")

    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_pipeline = MagicMock()
        mock_cls.from_pretrained.return_value = mock_pipeline
        mock_pipeline.side_effect = RuntimeError("corrupt audio frame")

        diarizer = Diarizer(settings)
        with pytest.raises(RuntimeError, match="corrupt audio frame"):
            diarizer.diarize(Path("/fake/audio.wav"))

        assert mock_pipeline.call_count == 1


IDLE = "0x0000000000000001"
CLAMPED = "0x0000000000000024"  # SwPowerCap + SwThermalSlowdown, as caught live


def _on_gpu(tmp_vault, **overrides) -> Settings:
    return Settings(
        vault_path=tmp_vault,
        hf_token=SecretStr("hf_fake"),
        device="cuda",
        thermal_clamp_check=True,
        thermal_clamp_wait=0.0,
        **overrides,
    )


@requires_pyannote
@pytest.mark.parametrize(
    ("reasons", "cpu_fallback", "device", "warning"),
    [
        (IDLE, True, "cuda", None),
        (
            CLAMPED,
            True,
            "cpu",
            "Warning: GPU is thermally clamped and did not release — diarization runs on "
            "the CPU, which is faster in this state. Let the machine idle to clear it.",
        ),
        (
            CLAMPED,
            False,
            "cuda",
            "Warning: GPU is thermally clamped; diarization will be very slow. "
            "Set TAPEBACK_THERMAL_CLAMP_CPU_FALLBACK=true to use the CPU instead.",
        ),
    ],
    ids=["cool", "clamped", "clamped without the CPU fallback"],
)
def test_diarization_leaves_a_clamped_gpu_as_transcription_does(
    tmp_vault, fake_nvidia_smi, reasons, cpu_fallback, device, warning
):
    fake_nvidia_smi(4096, reasons)
    reported: list[str] = []

    with patch("pyannote.audio.Pipeline") as pipeline_cls:
        pipeline = pipeline_cls.from_pretrained.return_value
        Diarizer(_on_gpu(tmp_vault, thermal_clamp_cpu_fallback=cpu_fallback), reported.append)

    assert reported[-1] == f"Diarization: pyannote/speaker-diarization-3.1 on {device}"
    assert pipeline.to.called is (device == "cuda")
    assert (warning in reported) if warning else not any("Warning" in r for r in reported)


@requires_pyannote
@pytest.mark.parametrize(("free_mib", "device"), [(1499, "cpu"), (1500, "cuda"), (1501, "cuda")])
def test_diarization_needs_1500_mib_of_free_vram_for_the_gpu(
    tmp_vault, fake_nvidia_smi, free_mib, device
):
    fake_nvidia_smi(free_mib, IDLE)
    reported: list[str] = []

    with patch("pyannote.audio.Pipeline"):
        Diarizer(_on_gpu(tmp_vault), reported.append)

    assert reported[-1] == f"Diarization: pyannote/speaker-diarization-3.1 on {device}"
    shortage = (
        f"Warning: only {free_mib} MiB VRAM free, below the 1500 MiB diarization needs — "
        "using CPU. A previous CUDA out-of-memory leaks VRAM until the process restarts."
    )
    assert (shortage in reported) is (device == "cpu")


@requires_pyannote
def test_diarization_reports_how_far_into_the_recording_each_step_is(tmp_vault, tmp_path):
    audio = tmp_path / "monitor.wav"
    create_mono_wav(audio, duration=10.0, sample_rate=16000)

    def pyannote(_audio, *, hook, **_kwargs):
        hook("segmentation", None, file={}, total=4, completed=0)
        hook("segmentation", None, file={}, total=4, completed=2)
        hook("segmentation", "the step's result", file={})  # no counts: not progress
        hook("embeddings", None, file={}, total=10, completed=5)
        return FakeAnnotation([(0.0, 10.0, "SPEAKER_00")])

    reported: list[str] = []
    ticks = itertools.count(0.0, 100.0)  # every update is past the throttle
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")
    with (
        patch("pyannote.audio.Pipeline") as pipeline_cls,
        patch("tapeback._timing.time.monotonic", side_effect=lambda: next(ticks)),
    ):
        pipeline_cls.from_pretrained.return_value = MagicMock(side_effect=pyannote)
        Diarizer(settings, reported.append).diarize(audio)

    assert [line for line in reported if "%" in line] == [
        "  diarize segmentation: 0% (0:00 / 0:10)",
        "  diarize segmentation: 50% (0:05 / 0:10)",
        "  diarize embeddings: 50% (0:05 / 0:10)",
    ]


@requires_pyannote
def test_a_speaker_pyannote_has_no_centroid_for_has_no_voice(tmp_vault):
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")
    output = pyannote_output(
        [(0.0, 3.0, "SPEAKER_00"), (3.0, 3.5, "SPEAKER_01")], {"SPEAKER_00": [0.6, 0.8]}
    )
    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_cls.from_pretrained.return_value = MagicMock(return_value=output)
        result = Diarizer(settings).diarize(Path("/fake/audio.wav"))

    assert result.voices == {"SPEAKER_00": (0.6, 0.8)}


@requires_pyannote
def test_pyannote_3_is_asked_for_the_voices_it_returns_only_when_asked(tmp_vault):
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")
    annotation = FakeAnnotation([(0.0, 3.0, "SPEAKER_00")])
    pipeline = MagicMock(return_value=(annotation, np.array([[0.6, 0.8]])))
    with (
        patch("pyannote.audio.Pipeline") as mock_cls,
        patch("tapeback._pyannote.version", return_value="3.1.1"),
    ):
        mock_cls.from_pretrained.return_value = pipeline
        result = Diarizer(settings).diarize(Path("/fake/audio.wav"))

    assert pipeline.call_args.kwargs["return_embeddings"] is True
    assert result.voices == {"SPEAKER_00": (0.6, 0.8)}


@requires_pyannote
def test_voices_that_do_not_fit_the_speakers_are_left_out_and_said_so(tmp_vault):
    settings = Settings(vault_path=tmp_vault, hf_token=SecretStr("hf_fake"), device="cpu")
    annotation = FakeAnnotation([(0.0, 3.0, "SPEAKER_00"), (3.0, 6.0, "SPEAKER_01")])
    output = pyannote_output([(0.0, 3.0, "SPEAKER_00")], {"SPEAKER_00": [0.6, 0.8]})
    output.speaker_diarization = annotation
    reported: list[str] = []
    with patch("pyannote.audio.Pipeline") as mock_cls:
        mock_cls.from_pretrained.return_value = MagicMock(return_value=output)
        result = Diarizer(settings, reported.append).diarize(Path("/fake/audio.wav"))

    assert result.voices == {}
    assert reported[-1] == (
        "Warning: pyannote gave 1 voice embeddings for 2 speakers; speakers are not "
        "merged by voice."
    )


# --- identify_user_speaker ---


@pytest.mark.parametrize(
    "wav_setup,dsegs,expected",
    [
        pytest.param(
            {"type": "uniform", "left": 0.8, "right": 0.05},
            [DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=1.0)],
            None,
            id="single_speaker",
        ),
        pytest.param(
            {"type": "uniform", "left": 0.5, "right": 0.5},
            [
                DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=0.5),
                DiarizationSegment(speaker="SPEAKER_01", start=0.5, end=1.0),
            ],
            None,
            id="ambiguous",
        ),
        pytest.param(
            {"type": "segments", "spec": [(1.0, 0.8, 0.05), (1.0, 0.05, 0.8)]},
            [
                DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=1.0),
                DiarizationSegment(speaker="SPEAKER_01", start=1.0, end=2.0),
            ],
            "SPEAKER_00",
            id="distinct_speakers",
        ),
    ],
)
def test_identify_user_speaker(tmp_path, wav_setup, dsegs, expected):
    """identify_user_speaker: single→None, ambiguous→None, distinct→mic speaker."""
    wav_path = tmp_path / "stereo.wav"
    if wav_setup["type"] == "uniform":
        create_stereo_wav(wav_path, 1.0, 16000, wav_setup["left"], wav_setup["right"])
    else:
        create_stereo_wav_segments(wav_path, 16000, wav_setup["spec"])

    assert identify_user_speaker(dsegs, wav_path) == expected


# --- classify_segment_by_channel ---


@pytest.mark.parametrize(
    "left_amp,right_amp,expected",
    [
        pytest.param(0.8, 0.1, "mic", id="mic_dominant"),
        pytest.param(0.1, 0.8, "monitor", id="monitor_dominant"),
        pytest.param(0.5, 0.5, None, id="ambiguous"),
    ],
)
def test_classify_segment_by_channel(tmp_path, left_amp, right_amp, expected):
    """Channel classification based on RMS energy ratio."""
    wav_path = tmp_path / "stereo.wav"
    create_stereo_wav(wav_path, 2.0, 16000, left_amp, right_amp)
    mic, monitor, sr = load_stereo_channels(wav_path)
    assert classify_segment_by_channel(0.0, 2.0, mic, monitor, sr) == expected


# --- assign_speakers ---


@pytest.mark.parametrize(
    "stereo_spec,user_speaker,expected_labels",
    [
        pytest.param(
            [(1.0, 0.1, 0.8), (1.0, 0.8, 0.1)],
            "SPEAKER_00",
            ["Speaker 1", "You"],
            id="channel_overrides_pyannote",
        ),
        pytest.param(
            None,
            "SPEAKER_00",
            ["You", "Speaker 1"],
            id="pyannote_with_user_speaker",
        ),
        pytest.param(
            None,
            None,
            ["Speaker 1", "Speaker 2"],
            id="no_user_speaker",
        ),
    ],
)
def test_assign_speakers_labeling(tmp_path, stereo_spec, user_speaker, expected_labels):
    """assign_speakers: channel override, pyannote assignment, no-user numbering."""
    wav_path = None
    if stereo_spec is not None:
        wav_path = tmp_path / "stereo.wav"
        create_stereo_wav_segments(wav_path, 16000, stereo_spec)

    segments = [
        Segment(start=0.0, end=1.0, text="First", words=None),
        Segment(start=1.0, end=2.0, text="Second", words=None),
    ]
    dsegs = [
        DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=1.0),
        DiarizationSegment(speaker="SPEAKER_01", start=1.0, end=2.0),
    ]

    result = assign_speakers(
        segments, by_pyannote(dsegs), user_speaker=user_speaker, stereo_wav=wav_path
    )
    assert [s.speaker for s in result] == expected_labels
    # Input not mutated
    assert all(s.speaker is None for s in segments)


def test_assign_speakers_ambiguous_falls_back_to_pyannote(tmp_path):
    """Ambiguous channel energy should fall back to pyannote + user_speaker."""
    wav_path = tmp_path / "stereo.wav"
    create_stereo_wav(wav_path, 2.0, 16000, 0.5, 0.5)

    segments = [
        Segment(start=0.0, end=1.0, text="A", words=None),
        Segment(start=1.0, end=2.0, text="B", words=None),
    ]
    dsegs = [
        DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=1.0),
        DiarizationSegment(speaker="SPEAKER_01", start=1.0, end=2.0),
    ]

    result = assign_speakers(
        segments, by_pyannote(dsegs), user_speaker="SPEAKER_00", stereo_wav=wav_path
    )
    assert result[0].speaker == "You"
    assert result[1].speaker == "Speaker 1"


def test_assign_speakers_with_words_and_gaps():
    """Word-level voting and gap handling in speaker assignment."""
    segments = [
        Segment(
            start=0.0,
            end=2.0,
            text="Hello there",
            words=[Word(start=0.0, end=1.0, word="Hello", probability=0.9)],
        ),
        # Word in gap between diarization segments → nearest speaker
        Segment(
            start=2.0,
            end=4.0,
            text="Gap word",
            words=[Word(start=2.5, end=3.0, word="Gap", probability=0.9)],
        ),
        Segment(
            start=5.0,
            end=7.0,
            text="Hi back",
            words=[Word(start=5.0, end=6.0, word="Hi", probability=0.9)],
        ),
    ]

    dsegs = [
        DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=2.0),
        # Gap at 2.0-4.5
        DiarizationSegment(speaker="SPEAKER_01", start=4.5, end=7.0),
    ]

    result = assign_speakers(segments, by_pyannote(dsegs), user_speaker="SPEAKER_00")
    assert result[0].speaker == "You"
    assert result[1].speaker == "You"  # gap word closer to SPEAKER_00
    assert result[2].speaker == "Speaker 1"

    # Speakers numbered by appearance, not by pyannote label
    segments_reversed = [
        Segment(start=0.0, end=2.0, text="A", words=None),
        Segment(start=3.0, end=5.0, text="B", words=None),
    ]
    dsegs_reversed = [
        DiarizationSegment(speaker="SPEAKER_02", start=0.0, end=2.5),
        DiarizationSegment(speaker="SPEAKER_00", start=2.5, end=5.0),
    ]
    result2 = assign_speakers(segments_reversed, by_pyannote(dsegs_reversed), user_speaker=None)
    assert result2[0].speaker == "Speaker 1"  # SPEAKER_02 appeared first
    assert result2[1].speaker == "Speaker 2"


# --- _resegment_by_words ---


def test_resegment_splits_at_speaker_boundary():
    """Segment with words from two speakers should be split into two sub-segments."""
    seg = Segment(
        start=10.0,
        end=20.0,
        text="hello world foo bar",
        words=[
            Word(start=10.0, end=11.0, word=" hello", probability=0.9),
            Word(start=11.0, end=12.0, word=" world", probability=0.9),
            Word(start=15.0, end=16.0, word=" foo", probability=0.9),
            Word(start=16.0, end=17.0, word=" bar", probability=0.9),
        ],
    )
    dsegs = [
        DiarizationSegment(speaker="SPEAKER_00", start=10.0, end=13.0),
        DiarizationSegment(speaker="SPEAKER_01", start=14.0, end=18.0),
    ]

    result = _resegment_by_words(seg, by_pyannote(dsegs), nearest=True)
    assert len(result) == 2
    assert result[0][1] == "SPEAKER_00"
    assert result[0][0].text == "hello world"
    assert result[1][1] == "SPEAKER_01"
    assert result[1][0].text == "foo bar"


def test_resegment_single_speaker_no_split():
    """Segment with all words from one speaker should not be split."""
    seg = Segment(
        start=0.0,
        end=5.0,
        text="hello world",
        words=[
            Word(start=0.0, end=1.0, word=" hello", probability=0.9),
            Word(start=1.0, end=2.0, word=" world", probability=0.9),
        ],
    )
    dsegs = [DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=5.0)]

    result = _resegment_by_words(seg, by_pyannote(dsegs), nearest=True)
    assert len(result) == 1
    assert result[0][1] == "SPEAKER_00"


@pytest.mark.parametrize(
    ("start", "room", "speaker"),
    [(1.0, False, "Speaker 1"), (5.0, False, "Speaker 1"), (5.0, True, "Room")],
)
def test_a_segment_without_words_is_looked_up_whole(start, room, speaker):
    """Outside every turn it is the nearest speaker's, and at the microphone nobody's."""
    segment = Segment(start=start, end=start + 1.5, text="hello")
    turns = [DiarizationSegment(speaker="SPEAKER_00", start=0.0, end=4.0)]

    (labeled,) = assign_speakers([segment], by_pyannote(turns), room=room)

    assert labeled.speaker == speaker


# --- consolidate_segments ---


def test_consolidate_merges_same_speaker():
    """Consecutive same-speaker segments should merge into one."""
    segments = [
        Segment(start=0.0, end=2.0, text="hello", speaker="You"),
        Segment(start=2.5, end=4.0, text="world", speaker="You"),
        Segment(start=5.0, end=6.0, text="foo", speaker="Speaker 1"),
    ]
    result = consolidate_segments(segments, pause_threshold=1.0)
    assert len(result) == 2
    assert result[0].text == "hello world"
    assert result[0].start == 0.0
    assert result[0].end == 4.0
    assert result[0].speaker == "You"
    assert result[1].speaker == "Speaker 1"


def test_consolidate_different_speakers_kept():
    """Alternating speakers should not be merged."""
    segments = [
        Segment(start=0.0, end=2.0, text="A", speaker="You"),
        Segment(start=2.0, end=4.0, text="B", speaker="Speaker 1"),
        Segment(start=4.0, end=6.0, text="C", speaker="You"),
    ]
    result = consolidate_segments(segments, pause_threshold=1.0)
    assert len(result) == 3


def test_consolidate_empty():
    """Empty list should return empty."""
    assert consolidate_segments([], pause_threshold=1.0) == []


# --- assign_speakers word-level split ---


def test_assign_speakers_splits_multi_speaker_segment():
    """assign_speakers should split a segment that spans two pyannote speakers."""
    seg = Segment(
        start=10.0,
        end=20.0,
        text="hello world foo bar",
        words=[
            Word(start=10.0, end=11.0, word=" hello", probability=0.9),
            Word(start=11.0, end=12.0, word=" world", probability=0.9),
            Word(start=15.0, end=16.0, word=" foo", probability=0.9),
            Word(start=16.0, end=17.0, word=" bar", probability=0.9),
        ],
    )
    dsegs = [
        DiarizationSegment(speaker="SPEAKER_00", start=10.0, end=13.0),
        DiarizationSegment(speaker="SPEAKER_01", start=14.0, end=18.0),
    ]

    result = assign_speakers([seg], by_pyannote(dsegs))
    assert len(result) == 2
    assert result[0].speaker == "Speaker 1"
    assert result[0].text == "hello world"
    assert result[1].speaker == "Speaker 2"
    assert result[1].text == "foo bar"


# --- merge_channel_segments ---


@pytest.mark.parametrize(
    "mic_segs,mon_segs,expected_starts",
    [
        pytest.param(
            [
                Segment(start=0.0, end=3.0, text="A", speaker="You"),
                Segment(start=5.0, end=7.0, text="B", speaker="You"),
            ],
            [
                Segment(start=2.0, end=4.0, text="C", speaker="Speaker 1"),
                Segment(start=6.0, end=8.0, text="D", speaker="Speaker 1"),
            ],
            [0.0, 2.0, 5.0, 6.0],
            id="interleaved",
        ),
        pytest.param(
            [Segment(start=0.0, end=5.0, text="A", speaker="You")],
            [Segment(start=2.0, end=6.0, text="B", speaker="Speaker 1")],
            [0.0, 2.0],
            id="overlapping",
        ),
    ],
)
def test_merge_channel_segments(mic_segs, mon_segs, expected_starts):
    """Segments from both channels merged and sorted by start time."""
    result = merge_channel_segments(mic_segs, mon_segs, pause_threshold=1.0)
    assert [s.start for s in result] == expected_starts


def test_merge_channel_segments_consolidates_same_speaker():
    """Adjacent same-speaker segments should be consolidated after merge."""
    mic = [
        Segment(start=0.0, end=2.0, text="A", speaker="You"),
        Segment(start=2.5, end=5.0, text="B", speaker="You"),
    ]
    mon = [Segment(start=6.0, end=8.0, text="C", speaker="Speaker 1")]
    result = merge_channel_segments(mic, mon, pause_threshold=1.0)
    assert len(result) == 2
    assert result[0].text == "A B"
    assert result[0].speaker == "You"
    assert result[1].speaker == "Speaker 1"


# --- split_on_silence ---


def test_split_on_silence_at_real_pause(stereo_wav):
    """Segment spanning speech-silence-speech should be split at the silence gap."""
    wav_path = stereo_wav([(1.0, 0.8, 0.0), (1.5, 0.0, 0.0), (1.5, 0.8, 0.0)])
    mic_raw, _monitor_raw, sr = load_stereo_channels(wav_path)

    seg = Segment(
        start=0.0,
        end=4.0,
        text="hello world",
        words=[
            Word(start=0.0, end=0.8, word="hello", probability=0.9),
            Word(start=2.7, end=3.5, word="world", probability=0.9),
        ],
        speaker="You",
    )

    result = split_on_silence([seg], mic_raw, sr, pause_threshold=1.0)
    assert len(result) == 2
    assert result[0].text == "hello"
    assert result[1].text == "world"
    assert result[0].speaker == "You"


def test_split_on_silence_no_pause(stereo_wav):
    """Continuous speech should not be split."""
    wav_path = stereo_wav([(3.0, 0.8, 0.0)])
    mic_raw, _monitor_raw, sr = load_stereo_channels(wav_path)

    seg = Segment(
        start=0.0,
        end=3.0,
        text="continuous speech here",
        words=[
            Word(start=0.0, end=1.0, word="continuous", probability=0.9),
            Word(start=1.0, end=2.0, word="speech", probability=0.9),
            Word(start=2.0, end=3.0, word="here", probability=0.9),
        ],
    )
    assert len(split_on_silence([seg], mic_raw, sr, pause_threshold=1.0)) == 1


def test_split_on_silence_short_pause_ignored(stereo_wav):
    """Silence shorter than pause_threshold should not cause a split."""
    wav_path = stereo_wav([(1.0, 0.8, 0.0), (0.5, 0.0, 0.0), (1.5, 0.8, 0.0)])
    mic_raw, _monitor_raw, sr = load_stereo_channels(wav_path)

    seg = Segment(start=0.0, end=3.0, text="no split", speaker="You")
    assert len(split_on_silence([seg], mic_raw, sr, pause_threshold=1.0)) == 1


def test_split_on_silence_monitor_relative(stereo_wav):
    """When mic is quiet but monitor is loud, detect pause via monitor ratio."""
    wav_path = stereo_wav([(2.0, 0.8, 0.0), (2.0, 0.05, 0.8), (2.0, 0.8, 0.0)])
    mic_raw, monitor_raw, sr = load_stereo_channels(wav_path)

    seg = Segment(
        start=0.0,
        end=6.0,
        text="hello world",
        words=[
            Word(start=0.5, end=1.5, word="hello", probability=0.9),
            Word(start=4.5, end=5.5, word="world", probability=0.9),
        ],
        speaker="You",
    )

    result = split_on_silence([seg], mic_raw, sr, pause_threshold=1.0, monitor_samples=monitor_raw)
    assert len(result) == 2
    assert result[0].text == "hello"
    assert result[1].text == "world"


def test_a_known_voice_takes_its_name_and_the_others_count_from_one():
    segments = [
        Segment(start=float(i), end=float(i + 1), text=text, words=None)
        for i, text in enumerate(["First", "Second", "Third"])
    ]
    dsegs = [
        DiarizationSegment(speaker=f"SPEAKER_0{i}", start=float(i), end=float(i + 1))
        for i in range(3)
    ]

    result = assign_speakers(segments, by_pyannote(dsegs), names={"SPEAKER_01": "Ann"})

    assert [s.speaker for s in result] == ["Speaker 1", "Ann", "Speaker 2"]
