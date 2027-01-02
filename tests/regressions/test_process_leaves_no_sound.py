"""Regression: a `tapeback process` that did not finish left the meeting's sound behind.

Its 16 kHz copies lie in a temporary folder that only a finished note removed: every failure
and every Ctrl+C left one in /tmp, and then every closed terminal and every kill still did.
"""

import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.calls import two_people
from tests.fake_engine import they_say
from tests.fake_parecord import gone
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

    with patch("tapeback._whisper.WhisperModel", side_effect=load_model):
        result = runner.invoke(cli, ["process", str(audio), "--no-diarize"])

    assert result.exit_code == 1
    assert sorted(copies) == (["mic_16k.wav", "monitor_16k.wav"] if stereo else ["mono_16k.wav"])
    assert list(scratch.iterdir()) == []


@pytest.mark.usefixtures("cpu_only", "nemotron", "vault_env")
@pytest.mark.parametrize("signum", [signal.SIGHUP, signal.SIGTERM])
def test_a_run_whose_terminal_is_closed_or_that_is_killed_does_too(tmp_path, monkeypatch, signum):
    """And its model, which would go on with nobody to hear it."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("FAKE_ENGINE", "hangs")
    they_say(monkeypatch, Me=["Shall we start?"])
    command = [sys.executable, "-c", "from tapeback.cli import cli; cli()", "process"]

    with subprocess.Popen(
        [*command, str(two_people(tmp_path))],
        cwd=tmp_path,
        start_new_session=True,
        stderr=subprocess.PIPE,
        text=True,
    ) as run:
        assert run.stderr is not None
        assert any(line.startswith("Transcription: GigaAM v4 on cpu") for line in run.stderr)
        copies = sorted(path.name for path in scratch.rglob("*.wav"))
        (engine,) = Path(f"/proc/{run.pid}/task/{run.pid}/children").read_text().split()
        run.stderr.close()  # nobody reads what it says any more
        run.send_signal(signum)

    assert run.returncode != 0
    assert copies == ["mic_16k.wav", "monitor_16k.wav"]
    assert list(scratch.iterdir()) == []
    assert gone(int(engine))
