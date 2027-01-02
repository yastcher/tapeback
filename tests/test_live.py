"""Live transcription tests — LiveTranscriber, WAV parsing, resampling, dedup."""

import struct
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tapeback._session import Take
from tapeback.live import (
    LiveTranscriber,
    adjust_timestamps,
    find_data_offset,
    resample_48k_to_16k,
    splice,
)
from tapeback.models import Segment, Word
from tapeback.settings import Settings
from tests.fake_openai import stt_endpoint
from tests.fixtures import create_mono_wav, mock_whisper_transcribe

# --- find_data_offset ---


def test_find_data_offset_standard_wav(tmp_path):
    """Standard 44-byte WAV header: data starts at byte 44."""
    wav_path = tmp_path / "test.wav"
    create_mono_wav(wav_path, duration=0.1, sample_rate=16000)

    offset = find_data_offset(wav_path)
    assert offset == 44


def test_find_data_offset_extended_wav(tmp_path):
    """WAV with extra chunks before 'data' should still find correct offset."""
    wav_path = tmp_path / "extended.wav"

    # Build a WAV with an extra "INFO" chunk before "data"
    with open(wav_path, "wb") as f:
        # RIFF header (placeholder size)
        f.write(b"RIFF")
        f.write(struct.pack("<I", 0xFFFFFFFF))
        f.write(b"WAVE")

        # fmt chunk (standard PCM, mono, 16kHz, 16-bit)
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))  # chunk size
        f.write(struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16))

        # Extra "INFO" chunk (4 bytes of padding)
        f.write(b"INFO")
        f.write(struct.pack("<I", 4))
        f.write(b"\x00\x00\x00\x00")

        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", 100))
        data_start = f.tell()
        f.write(b"\x00" * 100)

    offset = find_data_offset(wav_path)
    assert offset == data_start


def test_find_data_offset_nonexistent_file(tmp_path):
    """Non-existent file falls back to 44."""
    offset = find_data_offset(tmp_path / "nope.wav")
    assert offset == 44


def test_find_data_offset_not_riff(tmp_path):
    """Non-RIFF file falls back to 44."""
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"NOT_RIFF_DATA" * 10)
    assert find_data_offset(bad) == 44


# --- resample_48k_to_16k ---


def test_resample_48k_to_16k_length():
    """Output length should be input_length / 3."""
    # 4800 samples at 48kHz = 0.1s → 1600 samples at 16kHz
    samples_48k = np.zeros(4800, dtype=np.int16)
    result = resample_48k_to_16k(samples_48k.tobytes())
    assert len(result) == 1600


def test_resample_48k_to_16k_values():
    """Decimation picks every 3rd sample."""
    samples = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int16)
    result = resample_48k_to_16k(samples.tobytes())
    np.testing.assert_array_equal(result, [1, 4, 7])


# --- adjust_timestamps ---


def test_adjust_timestamps_offsets_segments_and_words():
    """All timestamps should be shifted by offset_seconds."""
    segments = [
        Segment(
            start=0.0,
            end=2.0,
            text="Hello",
            words=[
                Word(start=0.0, end=0.5, word="Hello", probability=0.9),
            ],
            speaker="You",
        ),
        Segment(start=2.0, end=4.0, text="World", words=None, speaker="Other"),
    ]

    result = adjust_timestamps(segments, 60.0)

    assert result[0].start == pytest.approx(60.0)
    assert result[0].end == pytest.approx(62.0)
    assert result[0].words is not None
    assert result[0].words[0].start == pytest.approx(60.0)
    assert result[0].words[0].end == pytest.approx(60.5)
    assert result[0].speaker == "You"

    assert result[1].start == pytest.approx(62.0)
    assert result[1].end == pytest.approx(64.0)
    assert result[1].words is None


def test_adjust_timestamps_preserves_text():
    """Text and speaker should not change."""
    segments = [Segment(start=0.0, end=1.0, text="Test", speaker="You")]
    result = adjust_timestamps(segments, 10.0)
    assert result[0].text == "Test"
    assert result[0].speaker == "You"


# --- splice ---


def _phrase(*words: tuple[float, float, str]) -> Segment:
    said = [Word(start, end, f" {word}", 1.0) for start, end, word in words]
    text = " ".join(word for _, _, word in words)
    return Segment(start=words[0][0], end=words[-1][1], text=text, words=said, speaker="You")


FIRST = _phrase((57.0, 57.4, "Yes,"), (59.2, 59.6, "we"), (59.7, 60.0, "shoot"))


@pytest.mark.parametrize(
    ("again", "said"),
    [
        pytest.param([], ["Yes, we shoot"], id="silence"),
        pytest.param(
            [_phrase((59.2, 59.6, "we"), (59.7, 60.2, "should"), (60.3, 60.6, "go."))],
            ["Yes,", "we should go."],
            id="a word cut off",
        ),
        pytest.param([_phrase((58.0, 58.3, "yes,"))], ["Yes, we shoot"], id="nothing after"),
        pytest.param(
            [_phrase((58.99, 59.4, "we"), (59.7, 60.2, "should"))],
            ["Yes, we should"],
            id="a word on the line, earlier",
        ),
        pytest.param(
            [_phrase((59.0, 59.4, "we"), (59.7, 60.2, "should"))],
            ["Yes,", "we should"],
            id="a word on the line",
        ),
        pytest.param([_phrase((61.0, 61.5, "Sure."))], ["Yes, we shoot", "Sure."], id="later"),
        pytest.param(
            [_phrase((59.3, 59.65, "we"), (59.7, 60.2, "should"))],
            ["Yes,", "we should"],
            id="the same word, a moment later",
        ),
        pytest.param(
            [_phrase((58.9, 59.5, "we"), (59.55, 60.2, "should"))],
            ["Yes, we should"],
            id="the next word, before the end of the last",
        ),
    ],
)
def test_two_pieces_change_over_in_the_middle_of_what_they_share(again, said):
    """The first piece ends at 60 s, and the second one begins at 58."""
    assert [segment.text for segment in splice([FIRST], again, middle=59.0)] == said


@pytest.mark.parametrize(
    ("last", "said"),
    [
        (57.9, "Yes, Go on."),
        (58.2, "Yes, Go on."),
        (58.21, "Yes, on."),
        (58.9, "Yes, on."),
    ],
)
def test_what_the_first_piece_has_not_heard_is_taken_before_the_middle_too(last, said):
    """Somebody began a second before its end, and it made nothing of so little. But a word right
    behind its last one is that word again."""
    heard = _phrase((last - 0.3, last, "Yes,"))
    again = _phrase((58.5, 58.6, "Go"), (59.5, 60.5, "on."))

    assert " ".join(s.text for s in splice([heard], [again], middle=59.0)) == said


def test_a_phrase_heard_in_two_goes_is_one():
    """The other side may have begun in the middle of it, and would stand between its halves."""
    again = _phrase((58.9, 59.4, "we"), (59.7, 60.2, "should"), (60.3, 60.6, "go."))

    [phrase] = splice([FIRST], [again], middle=59.0)

    assert phrase.text == "Yes, we should go."
    assert (phrase.start, phrase.end, phrase.speaker) == (57.0, 60.6, "You")


def test_the_end_of_a_phrase_does_not_go_to_one_said_long_before():
    heard = [_phrase((20.0, 20.4, "Yes,")), _phrase((59.7, 60.0, "shoot"))]
    again = [_phrase((58.9, 59.3, "we"), (59.6, 60.2, "should"))]

    said = splice(heard, again, middle=59.0)

    assert [(phrase.start, phrase.text) for phrase in said] == [(20.0, "Yes,"), (59.6, "should")]


def test_a_phrase_is_as_long_as_the_words_left_of_it():
    [before, after] = splice([FIRST], [_phrase((59.7, 60.2, "should"), (60.3, 60.6, "go."))], 59.0)

    assert (before.start, before.end) == (57.0, 59.6)
    assert (after.start, after.end) == (59.7, 60.6)


def test_a_phrase_without_words_stays_when_it_goes_on_past_what_was_heard():
    """OpenAI's text has no words, and one phrase is the whole piece."""
    heard = Segment(0.0, 60.0, "The first minute.")
    minute = Segment(58.0, 120.0, "The second minute.")
    repeated = Segment(58.5, 60.0, "minute.")

    assert splice([heard], [repeated, minute], middle=59.0) == [heard, minute]
    assert splice([], [repeated], middle=59.0) == [repeated]


# --- LiveTranscriber ---


def test_live_transcriber_start_stop_lifecycle(tmp_path, tmp_vault):
    """LiveTranscriber should start a thread, process final chunk on stop, and clean up."""
    settings = Settings(vault_path=tmp_vault, live_interval=1, live_min_chunk=0.01)

    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"
    create_mono_wav(mic_path, duration=0.5, sample_rate=48000)
    create_mono_wav(monitor_path, duration=0.5, sample_rate=48000)

    mock_model = mock_whisper_transcribe([(0.0, 0.5, "Test speech.")])

    with patch("tapeback._whisper.WhisperModel", return_value=mock_model):
        lt = LiveTranscriber(settings, "2026-04-18_10-00-00", mic_path, monitor_path)
        lt.start()
        # Let it run briefly — the thread will pick up the audio
        lt._stop_event.wait(timeout=0.1)
        lt.stop()

    # Live markdown should have been written
    live_md = tmp_vault / "meetings" / "2026-04-18_10-00-00_live.md"
    assert live_md.exists()


def test_live_transcriber_no_crash_on_empty_audio(tmp_path, tmp_vault):
    """LiveTranscriber should not crash when WAV files don't exist yet."""
    settings = Settings(vault_path=tmp_vault, live_interval=1, live_min_chunk=0.01)

    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"
    # Files don't exist!

    lt = LiveTranscriber(settings, "test-session", mic_path, monitor_path)
    lt.start()
    lt._stop_event.wait(timeout=0.1)
    lt.stop()

    # Should still write the "waiting" markdown
    live_md = tmp_vault / "meetings" / "test-session_live.md"
    assert live_md.exists()
    assert "Waiting for first transcription cycle" in live_md.read_text()


def test_live_transcriber_no_crash_on_transcription_error(tmp_path, tmp_vault):
    """LiveTranscriber should catch transcription errors and continue."""
    settings = Settings(vault_path=tmp_vault, live_interval=1, live_min_chunk=0.01)

    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"
    create_mono_wav(mic_path, duration=1.0, sample_rate=48000)
    create_mono_wav(monitor_path, duration=1.0, sample_rate=48000)

    mock_model = MagicMock()
    mock_model.transcribe.side_effect = RuntimeError("CUDA out of memory")

    with patch("tapeback._whisper.WhisperModel", return_value=mock_model):
        lt = LiveTranscriber(settings, "error-session", mic_path, monitor_path)
        lt.start()
        lt._stop_event.wait(timeout=0.1)
        lt.stop()

    # Should not crash — live markdown still written (empty segments)
    live_md = tmp_vault / "meetings" / "error-session_live.md"
    assert live_md.exists()


def test_live_transcriber_process_chunk_accumulates_segments(tmp_path, tmp_vault):
    """_process_chunk should accumulate segments from transcription."""
    settings = Settings(
        vault_path=tmp_vault,
        live_interval=60,
        live_min_chunk=0.01,
        live_overlap=0.0,
        sample_rate=48000,
    )

    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"
    create_mono_wav(mic_path, duration=1.0, sample_rate=48000)
    create_mono_wav(monitor_path, duration=1.0, sample_rate=48000)

    mock_model = mock_whisper_transcribe([(0.0, 1.0, "Hello world.")])

    with patch("tapeback._whisper.WhisperModel", return_value=mock_model):
        lt = LiveTranscriber(settings, "chunk-test", mic_path, monitor_path)
        lt._process_chunk()

    # Should have accumulated segments from both channels
    assert len(lt._segments) > 0
    speakers = {s.speaker for s in lt._segments}
    assert "You" in speakers
    assert "Other" in speakers


def test_live_markdown_written_atomically(tmp_path, tmp_vault):
    """Live markdown should be written via atomic temp+rename pattern."""
    settings = Settings(vault_path=tmp_vault, live_interval=60)

    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"

    lt = LiveTranscriber(settings, "atomic-test", mic_path, monitor_path)
    lt._write_live_markdown()

    live_md = tmp_vault / "meetings" / "atomic-test_live.md"
    assert live_md.exists()
    # No leftover .tmp file
    assert not live_md.with_suffix(".md.tmp").exists()


def test_write_chunk_wav_creates_valid_wav(tmp_path):
    """_write_chunk_wav should create a readable 16kHz mono WAV."""
    samples = np.array([0, 100, -100, 200, -200], dtype=np.int16)
    chunk_path = tmp_path / "chunk.wav"

    LiveTranscriber._write_chunk_wav(samples, chunk_path)

    with wave.open(str(chunk_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 5


@pytest.mark.parametrize("other_name", ["", "Ann"])
def test_the_live_note_gives_each_side_its_name(tmp_path, tmp_vault, other_name):
    settings = Settings(
        vault_path=tmp_vault,
        live_interval=60,
        live_min_chunk=0.01,
        live_overlap=0.0,
        sample_rate=48000,
        your_name="Mira",
        other_name=other_name,
    )
    mic_path = tmp_path / "mic.wav"
    monitor_path = tmp_path / "monitor.wav"
    create_mono_wav(mic_path, duration=1.0, sample_rate=48000)
    create_mono_wav(monitor_path, duration=1.0, sample_rate=48000)

    with patch(
        "tapeback._whisper.WhisperModel",
        return_value=mock_whisper_transcribe([(0.0, 1.0, "Hello world.")]),
    ):
        live = LiveTranscriber(settings, "name-test", mic_path, monitor_path)
        live._process_chunk()

    assert [s.speaker for s in live._segments] == ["Mira", other_name or "Other"]


def test_the_live_note_names_nobody_with_a_cloud_model_that_labels_speakers(
    tmp_path, tmp_vault, monkeypatch
):
    """Every piece of the draft is an upload of its own, and its letters start anew."""
    turns = [
        {"start": 0.0, "end": 0.5, "text": "We ship.", "speaker": "A"},
        {"start": 0.5, "end": 1.0, "text": "On Friday.", "speaker": "B"},
    ]
    said = (200, {"text": "We ship. On Friday.", "duration": 1.0, "segments": turns})
    for channel in ("mic", "monitor"):
        create_mono_wav(tmp_path / f"{channel}.wav", duration=1.0, sample_rate=48000)

    with stt_endpoint(monkeypatch, [said, said]):
        settings = Settings(
            vault_path=tmp_vault,
            live_min_chunk=0.01,
            live_overlap=0.0,
            sample_rate=48000,
            stt_model="gpt-4o-transcribe-diarize",
            other_name="Ann",
        )
        live = LiveTranscriber(settings, "cloud", tmp_path / "mic.wav", tmp_path / "monitor.wav")
        live._process_chunk()

    assert [(s.speaker, s.text) for s in live._segments if s.speaker != "You"] == [
        ("Other", "We ship."),
        ("Other", "On Friday."),
    ]


def test_a_stop_between_the_two_sides_leaves_the_other_one_alone(tmp_path, tmp_vault):
    """A cloud model would still be sent it."""
    wavs = [tmp_path / "mic.wav", tmp_path / "monitor.wav"]
    for wav in wavs:
        create_mono_wav(wav, duration=1.0, sample_rate=48000)
    live = LiveTranscriber(Settings(vault_path=tmp_vault, live_min_chunk=0.01), "daily", *wavs)
    model = MagicMock()
    model.transcribe.side_effect = lambda *_, **__: live._stop_event.set() or ([], {})

    with patch("tapeback.live.load_transcriber", return_value=model):
        live._process_chunk()

    assert model.transcribe.call_count == 1


def test_the_live_note_reads_every_take_of_a_restarted_recorder_where_it_starts(
    tmp_path, tmp_vault
):
    """The mic recorder died twice between two live chunks (ADR-022): what was left of
    mic.wav, too little for a chunk of its own, and all of mic.1.wav and mic.2.wav are
    read, each placed where its take starts."""
    settings = Settings(
        vault_path=tmp_vault, live_min_chunk=2.0, live_overlap=0.0, sample_rate=48000
    )
    mic, monitor = tmp_path / "mic.wav", tmp_path / "monitor.wav"
    create_mono_wav(mic, duration=1.0, sample_rate=48000)
    create_mono_wav(monitor, duration=3.0, sample_rate=48000)
    model = mock_whisper_transcribe([(0.0, 1.0, "Hello world.")])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        live = LiveTranscriber(settings, "restart-test", mic, monitor)
        live._process_chunk()
        assert [(s.speaker, s.start) for s in live._segments] == [("Other", 0.0)]

        takes = [Take(path=str(mic), pid=1, start=0.0)]
        for name, start, seconds in (("mic.1.wav", 5.0, 1.0), ("mic.2.wav", 10.0, 3.0)):
            create_mono_wav(tmp_path / name, duration=seconds, sample_rate=48000)
            takes.append(Take(path=str(tmp_path / name), pid=1, start=start))
        live.follow({"mic": takes, "monitor": [Take(path=str(monitor), pid=1, start=0.0)]})
        live._process_chunk()

    assert [(s.speaker, s.start) for s in live._segments] == [
        ("Other", 0.0),
        ("You", 0.0),
        ("You", 5.0),
        ("You", 10.0),
    ]


def test_the_live_note_places_each_chunk_where_its_sound_was_heard(tmp_path, tmp_vault):
    """Sound came to the microphone half a minute into the call, and again after a break."""
    settings = Settings(
        vault_path=tmp_vault, live_min_chunk=2.0, live_overlap=0.0, sample_rate=48000
    )
    mic, monitor = tmp_path / "mic.wav", tmp_path / "monitor.wav"
    model = mock_whisper_transcribe([(0.0, 1.0, "Hello world.")])

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        live = LiveTranscriber(settings, "late-sound", mic, monitor)
        create_mono_wav(mic, duration=3.0, sample_rate=48000)
        live.follow({"mic": [Take(path=str(mic), pid=1, start=0.0, heard=[(0, 31.5)])]})
        live._process_chunk()
        create_mono_wav(mic, duration=6.0, sample_rate=48000)
        again = [(0, 31.5), (3 * 96000, 50.0)]
        live.follow({"mic": [Take(path=str(mic), pid=1, start=0.0, heard=again)]})
        live._process_chunk()

    assert [(s.speaker, s.start) for s in live._segments] == [("You", 31.5), ("You", 50.0)]
