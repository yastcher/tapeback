"""Regression: ffmpeg read what was typed for the shell.

It takes its input for commands, and a "q" there ends it as if the file were over. Typed while a
long call was being prepared, it gave a note of the first seconds and not a word about the rest. In
a `while read` loop ffmpeg ate the list of the recordings still to be processed.
"""

import shutil
import subprocess
import sys

import pytest

from tapeback._stt_media import _wav_duration
from tests.calls import LOUD
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fixtures import create_silent_wav

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


def test_a_loop_over_a_list_of_recordings_makes_a_whole_note_of_each(
    vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["Goodbye."])
    names = ["first", "sequel"]
    for name in names:
        mine, theirs = [(0.0, 2.0, "Me", LOUD)], [(27.0, 29.0, "Ann", LOUD)]
        record(tmp_path / f"{name}.wav", 30.0, mine, theirs)
    tapeback = [sys.executable, "-c", "from tapeback.cli import cli; cli()"]
    options = ["process", "--no-diarize", "--no-summarize"]

    subprocess.run(
        ["sh", "-c", 'while read -r file; do "$@" "$file"; done', "sh", *tapeback, *options],
        input="".join(f"{name}.wav\n" for name in names),
        cwd=tmp_path,
        text=True,
        check=True,
    )

    notes = {path.stem: path.read_text() for path in (vault_env / "meetings").iterdir()}
    assert sorted(notes) == names
    for note in notes.values():
        assert 'duration: "00:00:30"\n' in note
        assert "[00:00:27] **Other:** Goodbye." in note


def test_the_sound_for_a_cloud_model_is_whole_too(tmp_path):
    piece, sent = tmp_path / "piece.wav", tmp_path / "piece.mp3"
    create_silent_wav(piece, duration=600.0, sample_rate=16000)
    encode = "import sys; from pathlib import Path; from tapeback._stt_media import _encode_mp3; "
    encode += "_encode_mp3(Path(sys.argv[1]), Path(sys.argv[2]), timeout=60)"

    subprocess.run([sys.executable, "-c", encode, piece, sent], input=b"q", check=True)

    back = tmp_path / "back.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", sent, back], input=b"", check=True)
    assert _wav_duration(back) == pytest.approx(600.0, abs=0.1)
