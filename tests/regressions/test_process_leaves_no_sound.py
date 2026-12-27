"""Regression: a `tapeback process` that did not finish left the meeting's sound behind.

Its 16 kHz copies lie in a temporary folder that only a finished note removed: every failure
and every Ctrl+C left one in /tmp.
"""

import shutil
import tempfile
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.fixtures import create_silent_wav, create_stereo_wav

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


@pytest.mark.parametrize(
    "ending", [RuntimeError("no such model"), KeyboardInterrupt()], ids=["failure", "Ctrl+C"]
)
@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_a_run_that_does_not_finish_takes_its_copies_with_it(
    stereo, ending, runner, tmp_path, monkeypatch, vault_env
):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    audio = tmp_path / "call.wav"
    if stereo:
        create_stereo_wav(audio, 1.0, 48000, 0.5, 0.5)
    else:
        create_silent_wav(audio)
    copies = []

    def load_model(*_args, **_kwargs):
        copies.extend(path.name for path in scratch.rglob("*.wav"))
        raise ending

    with patch("tapeback.transcriber.WhisperModel", side_effect=load_model):
        result = runner.invoke(cli, ["process", str(audio), "--no-diarize"])

    assert result.exit_code == 1
    assert sorted(copies) == (["mic_16k.wav", "monitor_16k.wav"] if stereo else ["mono_16k.wav"])
    assert list(scratch.iterdir()) == []
