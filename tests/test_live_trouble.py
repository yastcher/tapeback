"""The live note when something is in its way: the vault, the model, a long call without it. The
recording goes on, and the terminal says what is wrong in a line, once."""

import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tapeback._errors import TapebackError
from tapeback.live import LiveTranscriber
from tapeback.models import Segment
from tapeback.settings import Settings
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_parecord import wait_until
from tests.fixtures import create_silent_wav

WORDS = [Segment(0.0, 1.0, "Shall we start?")]


def _live(tmp_path: Path, vault: Path, **options) -> LiveTranscriber:
    settings = Settings(vault_path=vault).model_copy(update={"live_interval": 0.01} | options)
    return LiveTranscriber(settings, "daily", tmp_path / "mic.wav", tmp_path / "monitor.wav")


def _both_sides(tmp_path: Path, seconds: float) -> None:
    for side in ("mic", "monitor"):
        create_silent_wav(tmp_path / f"{side}.wav", duration=seconds)


def _draft(live: LiveTranscriber) -> str:
    return live.live_md_path.read_text() if live.live_md_path.exists() else ""


@pytest.fixture
def model():
    """A speech model that hears WORDS in every piece."""
    heard = MagicMock()
    heard.transcribe.return_value = (WORDS, {})
    with patch("tapeback.live.load_transcriber", return_value=heard):
        yield heard


def test_a_vault_that_is_not_there_yet_gets_the_draft_once_it_is(tmp_path, model, capsys):
    """A disk mounted a moment after the start: the thread had died of its first line."""
    _both_sides(tmp_path, seconds=6.0)
    disk = tmp_path / "disk"
    disk.touch()
    live = _live(tmp_path, disk / "vault")
    live.start()
    assert wait_until(lambda: model.transcribe.call_count == 2)
    disk.unlink()
    _both_sides(tmp_path, seconds=12.0)

    assert wait_until(lambda: "Shall we start?" in _draft(live))

    live.stop()
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("Warning: the live note is not written: [Errno 20] Not a directory: ")


def test_a_long_call_without_a_model_is_not_read_whole_every_minute(tmp_path, tmp_vault, model):
    """It grew by a minute with every try: 1.2 GB at an hour and a half."""
    minutes = 12
    _both_sides(tmp_path, seconds=1.0)
    for side in ("mic", "monitor"):
        with (tmp_path / f"{side}.wav").open("r+b") as wav:
            wav.truncate(44 + minutes * 60 * 48000 * 2)
    live = _live(tmp_path, tmp_vault)
    read, pieces = live._read_new_pcm, []

    def counted(reader, *bounds):
        pcm = read(reader, *bounds)
        pieces.append(len(pcm or b"") / 96000 / 60)
        return pcm

    with patch.object(live, "_read_new_pcm", counted):
        model.transcribe.side_effect = TapebackError("no model")
        live._try(live._process_chunk)
        assert pieces == [5.0, 5.0]

        model.transcribe.side_effect = None
        for _ in range(3):
            live._process_chunk()

    # All of it is heard, each piece with the two seconds before it.
    assert [round(piece, 2) for piece in pieces[2::2]] == [5.0, 5.0, 2.07]


@pytest.mark.usefixtures("cpu_only", "nemotron")
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_whisper_says_what_is_wrong_once_too(tmp_path, tmp_vault, monkeypatch, capfd):
    """Its process wrote to the terminal itself, with every piece of the call."""
    they_say(monkeypatch, Me=["Shall we start?"])
    record(tmp_path / "mic.wav", 6.0, [(0.0, 2.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 6.0, [])
    whisper = {"stt_model": "tiny", "isolate_transcription": True, "compute_type": "float16"}
    live = _live(tmp_path, tmp_vault, **whisper)

    live._process_chunk()

    assert [segment.text for segment in live._segments] == ["Shall we start?"]
    warning = "Warning: compute type float16 is GPU-only; using int8 on cpu."
    assert capfd.readouterr().err.splitlines().count(warning) == 1


def test_a_draft_says_that_its_recording_has_ended(tmp_path, tmp_vault, model):
    """Where the note could not be made it stays, and said that the recording went on."""
    _both_sides(tmp_path, seconds=6.0)
    live = _live(tmp_path, tmp_vault)
    live.start()
    assert wait_until(lambda: "Shall we start?" in _draft(live))
    assert "**Status:** recording in progress" in _draft(live)

    live.stop()

    assert "**Status:** recorded, no note yet" in _draft(live)
    assert "Shall we start?" in _draft(live)
