"""Tests for reusing an already-transcribed channel."""

import hashlib
import os
import shutil
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tapeback import _resume
from tapeback.cli import cli
from tapeback.models import Segment, Word
from tapeback.transcriber import Transcriber
from tests.fixtures import create_mono_wav, create_stereo_wav, mock_whisper_transcribe


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "monitor_16k.wav"
    path.write_bytes(b"not really audio, but it has a size and a sound")
    return path


@pytest.fixture
def cached_settings(settings, tmp_path):
    return settings.model_copy(
        update={"device": "cpu", "resume_cache": True, "resume_cache_dir": tmp_path / "resume"}
    )


def _info(partial: bool = False):
    info = MagicMock()
    info.language, info.language_probability, info.duration = "ru", 0.9, 60.0
    return info


def _whisper_segment(start: float, end: float, text: str):
    seg = MagicMock()
    seg.start, seg.end, seg.text = start, end, text
    word = MagicMock()
    word.start, word.end, word.word, word.probability = start, end, text, 0.8
    seg.words = [word]
    return seg


def test_the_key_follows_the_sound_and_not_the_file(cached_settings, audio, tmp_path):
    """Every run writes its 16 kHz copy anew: another folder, another time, the same sound."""
    stamp = (1_700_000_000, 1_700_000_000)
    os.utime(audio, stamp)
    base = _resume.resume_key(audio, cached_settings, "transcribe")
    assert base is not None
    assert len(base.digest) == 32

    copy = tmp_path / "another run" / "copy.wav"
    copy.parent.mkdir()
    copy.write_bytes(audio.read_bytes())
    assert _resume.resume_key(copy, cached_settings, "transcribe") == base

    copy.write_bytes(audio.read_bytes().replace(b"size", b"SIZE"))
    os.utime(copy, stamp)
    assert _resume.resume_key(copy, cached_settings, "transcribe") != base


def test_the_sound_is_read_once_for_all_chunks(cached_settings, audio, monkeypatch):
    """An hour is a hundred megabytes, and a cloud upload asks for a key twice a chunk."""
    read = MagicMock(side_effect=hashlib.file_digest)
    monkeypatch.setattr("tapeback._resume.hashlib.file_digest", read)

    keys = [
        _resume.chunk_resume_key(
            audio, cached_settings, "mic", chunk_index=i, time_offset=60.0 * i, piece_duration=60.0
        )
        for i in range(3)
    ]

    assert len(set(keys)) == 3
    assert read.call_count == 1


def test_a_chunk_key_is_as_long_as_a_channel_key(cached_settings, audio):
    key = _resume.chunk_resume_key(
        audio, cached_settings, "transcribe", chunk_index=2, time_offset=600.0, piece_duration=599.5
    )
    assert key is not None
    assert len(key.digest) == 32


def test_key_changes_per_channel(cached_settings, audio):
    assert _resume.resume_key(audio, cached_settings, "transcribe mic") != _resume.resume_key(
        audio, cached_settings, "transcribe monitor"
    )


@pytest.mark.parametrize(
    "field",
    ["stt_model", "compute_type", "beam_size", "chunk_length", "hotwords", "language"],
)
def test_key_changes_when_an_output_affecting_setting_changes(cached_settings, audio, field):
    """A cached channel is only reusable if it would be produced the same way."""
    base = _resume.resume_key(audio, cached_settings, "transcribe")
    changed = {
        "stt_model": "tiny",
        "compute_type": "float32",
        "beam_size": 1,
        "chunk_length": 7,
        "hotwords": "different, glossary",
        "language": "de",
    }[field]
    other = cached_settings.model_copy(update={field: changed})
    assert base != _resume.resume_key(audio, other, "transcribe")


def test_key_is_none_for_missing_audio(cached_settings, tmp_path):
    assert _resume.resume_key(tmp_path / "gone.wav", cached_settings, "transcribe") is None


def test_round_trip_preserves_segments_and_words(cached_settings, audio, tmp_path):
    key = _resume.resume_key(audio, cached_settings, "transcribe")
    assert key is not None
    directory = tmp_path / "resume"
    segments = [
        Segment(
            start=0.0,
            end=5.0,
            text="реплика",
            speaker="You",
            words=[Word(start=0.0, end=5.0, word="реплика", probability=0.77)],
        )
    ]

    _resume.store(key, directory, segments, {"language": "ru", "duration": 5.0})
    restored = _resume.load(key, directory)

    assert restored is not None
    loaded, info = restored
    assert loaded == segments
    assert loaded[0].words is not None
    assert loaded[0].words[0].probability == 0.77
    assert info["language"] == "ru"


def test_corrupt_entry_is_ignored(cached_settings, audio, tmp_path):
    """A half-written cache file must cost a redo, not a failed run."""
    key = _resume.resume_key(audio, cached_settings, "transcribe")
    assert key is not None
    directory = tmp_path / "resume"
    directory.mkdir()
    (directory / key.filename).write_text("{ this is not json")

    assert _resume.load(key, directory) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
def test_processing_a_recording_again_does_not_transcribe_it_again(
    runner, tmp_path, vault_env, channels
):
    """The whole path: each run makes its own 16 kHz copy, and knows the sound by itself."""
    audio = tmp_path / "call.wav"
    if channels == 1:
        create_mono_wav(audio, 2.0, 48000, 0.5)
    else:
        create_stereo_wav(audio, 2.0, 48000, 0.5, 0.5)
    model = mock_whisper_transcribe([(0.0, 1.0, "Hello there.")])
    command = ["process", str(audio), "--name", "call", "--no-diarize", "--no-summarize"]

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        first = runner.invoke(cli, command)
        again = runner.invoke(cli, command)

    assert (first.exit_code, again.exit_code) == (0, 0), first.output + again.output
    assert model.transcribe.call_count == channels
    assert again.output.count("result from an earlier run.") == channels
    # Whole notes but for the recording each links: every run stores a copy of its own.
    notes = [(vault_env / "meetings" / name).read_text() for name in ("call.md", "call_1.md")]
    assert "Hello there." in notes[0]
    assert notes[1] == notes[0].replace("audio/call.wav", "audio/call_1.wav")


def test_second_run_reuses_the_first(cached_settings, audio):
    """The point: an interrupted run must not redo a channel it already finished."""
    messages: list[str] = []
    with patch("tapeback._whisper.WhisperModel") as mock_model_cls:
        instance = mock_model_cls.return_value
        instance.transcribe.return_value = (
            iter([_whisper_segment(0.0, 5.0, "готово")]),
            _info(),
        )
        first, _ = Transcriber(cached_settings).transcribe(audio, stage="transcribe monitor")

        # A second transcriber, as a re-run would build: Whisper must not be called.
        instance.transcribe.reset_mock()
        second, _ = Transcriber(cached_settings).transcribe(
            audio, stage="transcribe monitor", on_status=messages.append
        )

    assert [s.text for s in second] == [s.text for s in first]
    instance.transcribe.assert_not_called()
    assert any("Reusing" in m for m in messages)


def test_partial_results_are_not_cached(cached_settings, audio, tmp_path):
    """Caching a truncated channel would make the next run call it finished."""

    def _interrupting():
        yield _whisper_segment(0.0, 5.0, "начало")
        raise KeyboardInterrupt

    with patch("tapeback._whisper.WhisperModel") as mock_model_cls:
        instance = mock_model_cls.return_value
        instance.transcribe.return_value = (_interrupting(), _info())
        segments, info = Transcriber(cached_settings).transcribe(audio, stage="transcribe")

    assert info["partial"] is True
    assert len(segments) == 1
    assert list((tmp_path / "resume").glob("*.json")) == []


def test_cache_can_be_disabled(settings, audio, tmp_path):
    s = settings.model_copy(
        update={"device": "cpu", "resume_cache": False, "resume_cache_dir": tmp_path / "resume"}
    )
    with patch("tapeback._whisper.WhisperModel") as mock_model_cls:
        instance = mock_model_cls.return_value
        instance.transcribe.return_value = (iter([_whisper_segment(0.0, 5.0, "x")]), _info())
        Transcriber(s).transcribe(audio)

    assert not (tmp_path / "resume").exists()


def _entries(directory, stamps):
    directory.mkdir()
    for index, stamp in enumerate(stamps):
        entry = directory / f"{index}.json"
        entry.write_text("{}")
        os.utime(entry, (stamp, stamp))


def test_prune_keeps_the_newest(tmp_path):
    """By modification time, which here runs against the names."""
    directory = tmp_path / "resume"
    _entries(directory, [5000, 4000, 3000, 2000, 1000])

    _resume._prune(directory, keep=3)

    remaining = sorted(p.name for p in directory.glob("*.json"))
    assert remaining == ["0.json", "1.json", "2.json"]


@pytest.mark.parametrize(
    ("count", "remaining"),
    [
        (2, ["0.json", "1.json"]),
        (3, ["0.json", "1.json", "2.json"]),
        (4, ["1.json", "2.json", "3.json"]),
    ],
)
def test_prune_starts_past_the_limit(tmp_path, count, remaining):
    directory = tmp_path / "resume"
    _entries(directory, [(index + 1) * 1000 for index in range(count)])

    _resume._prune(directory, keep=3)

    assert sorted(p.name for p in directory.glob("*.json")) == remaining


def test_an_entry_another_run_pruned_first_is_no_failure(tmp_path, monkeypatch):
    """Two runs at once prune the same directory: the later unlink finds nothing."""
    directory = tmp_path / "resume"
    _entries(directory, [1000, 2000, 3000, 4000])
    unlink = Path.unlink

    def raced(path, missing_ok=False):
        os.remove(path)
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", raced)
    _resume._prune(directory, keep=3)

    assert sorted(p.name for p in directory.glob("*.json")) == ["1.json", "2.json", "3.json"]


@pytest.mark.parametrize("exists", [False, True], ids=["missing", "existing"])
def test_store_returns_the_file_it_wrote(tmp_path, exists):
    directory = tmp_path / "data" / "tapeback" / "resume"
    if exists:
        directory.mkdir(parents=True)
    key = _resume.ResumeKey("0123456789abcdef0123456789abcdef")

    path = _resume.store(key, directory, [Segment(start=0.0, end=5.0, text="x")], {})

    assert path == tmp_path / "data/tapeback/resume/0123456789abcdef0123456789abcdef.json"


def test_default_dir_honours_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert _resume.default_resume_dir() == tmp_path / "xdg" / "tapeback" / "resume"


@pytest.mark.parametrize("xdg", [None, ""], ids=["unset", "empty"])
def test_default_dir_falls_back_to_home(monkeypatch, tmp_path, xdg):
    if xdg is None:
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_DATA_HOME", xdg)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert _resume.default_resume_dir() == tmp_path / ".local/share/tapeback/resume"


@pytest.fixture
def _everybody_may_read():
    before = os.umask(0o022)
    yield
    os.umask(before)


def _modes(*paths: Path) -> list[int]:
    return [stat.S_IMODE(path.stat().st_mode) for path in paths]


@pytest.mark.usefixtures("_everybody_may_read")
@pytest.mark.parametrize("before", [None, 0o755], ids=["a first run", "an earlier version's"])
def test_the_words_of_a_call_are_the_users_alone(cached_settings, audio, before):
    """Every note's words are kept here, whoever else uses the machine."""
    folder = _resume.default_resume_dir()
    if before:
        folder.mkdir(parents=True, mode=before)
    key = _resume.resume_key(audio, cached_settings, "transcribe")
    assert key is not None

    kept = _resume.store(key, folder, [], {})

    assert kept is not None
    assert _modes(folder, kept) == [0o700, 0o600]


@pytest.mark.usefixtures("_everybody_may_read")
def test_a_folder_of_the_users_own_choice_stays_as_open_as_it_was(cached_settings, audio):
    folder = cached_settings.resume_cache_dir
    folder.mkdir(mode=0o755)
    key = _resume.resume_key(audio, cached_settings, "transcribe")
    assert key is not None

    kept = _resume.store(key, folder, [], {})

    assert kept is not None
    assert _modes(folder, kept) == [0o755, 0o600]
