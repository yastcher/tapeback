"""FFmpeg failures through the recording command and the bounded subprocess boundary."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback._errors import TapebackError
from tapeback.audio import convert_to_mono16k, merge_channels
from tapeback.cli import cli

SESSION = "2026-12-21_10-30-00"


def test_failed_merge_reports_the_reason_and_keeps_both_recordings(
    runner, vault_env, tmp_path, monkeypatch, fake_parecord, ctrl_c_while_recording
):
    # The stand-in sees the real arguments and exits at the same subprocess boundary.
    # No quota manipulation, actual device, model or extra audio copy is involved.
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write(f'Error writing {sys.argv[-1]}: Disk quota exceeded\\n')\n"
        "sys.stderr.write('unrelated ffmpeg detail\\n')\n"
        "sys.exit(134)\n"
    )
    ffmpeg.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    log_dir = tmp_path / "run-records"
    monkeypatch.setenv("TAPEBACK_RUN_LOG_DIR", str(log_dir))

    result = runner.invoke(cli, ["start", SESSION, "--no-live", "--no-diarize", "--no-summarize"])

    session = Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions" / SESSION
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    detail = (
        "ffmpeg failed to merge audio (exit 134): Error writing stereo output: Disk quota exceeded"
    )
    assert (
        result.stderr.splitlines()[-1]
        == f"Error: Processing failed: {detail}. The recording is kept. To make its note, run "
        f"`tapeback process {session}`."
    )
    assert sorted(p.name for p in session.glob("*.wav")) == ["mic.wav", "monitor.wav"]
    assert [path for path in vault_env.rglob("*") if path.is_file()] == []
    [log] = log_dir.glob("*.json")
    raw_log = log.read_text()
    record = json.loads(raw_log)
    assert record["outcome"] == "failed"
    assert record["error"] == f"TapebackError: {detail}"
    for value in (str(session / "stereo.wav"), "unrelated ffmpeg detail", "-filter_complex"):
        assert value not in result.output + raw_log


@pytest.mark.parametrize(
    ("stderr", "detail"),
    [
        (None, ""),
        (b"", ""),
        (b"\r\n\t ", ""),
        (
            b"Decoder reported an invalid \xff sample\nConversion failed!\n",
            ": Decoder reported an invalid � sample",
        ),
        (b"X" * 500, ": " + "X" * 500),
        (b"X" * 501, ": " + "X" * 500),
    ],
    ids=["absent", "empty", "whitespace", "invalid-utf8", "at-limit", "over-limit"],
)
def test_merge_error_uses_stderr_without_guessing_from_status(tmp_path, stderr, detail):
    failure = subprocess.CalledProcessError(134, ["ffmpeg", "hidden-command"], stderr=stderr)

    with (
        patch("tapeback.audio.shutil.which", return_value="ffmpeg"),
        patch("tapeback.audio.subprocess.run", side_effect=failure),
        pytest.raises(TapebackError) as raised,
    ):
        merge_channels(tmp_path / "monitor.wav", tmp_path / "mic.wav", tmp_path, 48000)

    assert str(raised.value) == f"ffmpeg failed to merge audio (exit 134){detail}"
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_a_file_is_called_by_its_name_and_not_by_its_place(tmp_path):
    """As ffmpeg 4 and 5 report it: the first line begins with the path they were given."""
    meeting = tmp_path / "meeting.mp3"
    meeting.write_text("not a sound")
    stderr = f"{meeting}: Invalid data found when processing input\n".encode()
    failure = subprocess.CalledProcessError(1, ["ffmpeg"], stderr=stderr)

    with (
        patch("tapeback.audio.shutil.which", return_value="ffmpeg"),
        patch("tapeback.audio.subprocess.run", side_effect=failure),
        pytest.raises(TapebackError) as raised,
    ):
        convert_to_mono16k(meeting, tmp_path)

    assert str(raised.value) == (
        "ffmpeg failed to convert meeting.mp3 (exit 1): "
        "meeting.mp3: Invalid data found when processing input"
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_real_ffmpeg_explains_invalid_input(tmp_path):
    mic = tmp_path / "synthetic-invalid-input.wav"
    mic.write_bytes(b"not a WAV file")

    with pytest.raises(TapebackError) as raised:
        merge_channels(tmp_path / "unused.wav", mic, tmp_path, 48000)

    message = str(raised.value)
    assert message.startswith("ffmpeg failed to merge audio (exit ")
    assert "Invalid data found when processing input" in message
    assert str(mic) not in message
