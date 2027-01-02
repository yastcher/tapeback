"""Regression: a stereo WAV of 24 or 32 bits a sample ended `tapeback process` in a traceback.

Field recorders and sound editors save such files. One of 8 bits was read as noise, and one of
numbers with a fraction was taken for a mono file, where nobody is You.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from tapeback.cli import cli
from tests.calls import SESSION, TWO_PEOPLE, lines, note, two_long_speeches, two_people
from tests.fake_engine import they_say

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


@pytest.fixture(autouse=True)
def what_is_heard(monkeypatch):
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")


def _saved_as(codec: str, call: Path) -> Path:
    """The recording, as another program saves it."""
    saved = call.with_name(f"{codec}.wav")
    command = ["ffmpeg", "-loglevel", "error", "-i", call, "-c:a", codec, saved]
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
    return saved


@pytest.mark.parametrize("codec", ["pcm_u8", "pcm_s24le", "pcm_s32le", "pcm_f32le"])
def test_it_is_a_call_like_any_other(runner, vault_env, tmp_path, codec):
    audio = _saved_as(codec, two_people(tmp_path))

    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert lines(vault_env) == TWO_PEOPLE
    assert "**Duration:** 8s" in note(vault_env)
    # The vault keeps the file as it was given.
    kept = vault_env / "attachments" / "audio" / f"{SESSION}.wav"
    assert kept.read_bytes() == audio.read_bytes()


def test_its_voices_can_be_learned_too(runner, vault_env, tmp_path):
    """The user's echo in it is told by the loudness of both sides."""
    audio = _saved_as("pcm_s24le", two_long_speeches(tmp_path))
    runner.invoke(cli, ["process", str(audio), "--name", SESSION])
    its_note = str(vault_env / "meetings" / f"{SESSION}.md")

    learned = runner.invoke(cli, ["voices", "learn", its_note, "Speaker 1=Boris"])

    assert learned.output.splitlines()[-1] == "Learned Boris's voice."
