"""The directory a recording lies in: whose it is, what is taken from it and what becomes of it
(ADR-022). What a stop leaves in tapeback's own: tests/test_kept_recording.py."""

import shutil
from pathlib import Path

import pytest

from tapeback.recorder import Recorder
from tests.calls import LOUD, SESSION, lines
from tests.fake_engine.tones import record
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


def _folder(name: str = SESSION) -> Path:
    return session_file().parent / "sessions" / name


@pytest.mark.usefixtures("recorded_call")
def test_an_older_tapeback_left_the_two_sides_alone(vault_env, recording_started, run):
    recording_started("daily")
    Recorder().stop()
    (_folder("daily") / "session.json").unlink()

    run("process", _folder("daily"), "--no-diarize")

    assert lines(vault_env, "daily") == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Other:** The report is ready.",
    ]
    assert not _folder("daily").exists()


@pytest.mark.usefixtures("recorded_call")
@pytest.mark.parametrize("there", [[], ["mic.wav"], ["mic.wav", "monitor.1.wav", "monitor.wav"]])
def test_a_directory_that_does_not_say_enough_is_refused(refused, vault_env, tmp_path, there):
    """A recorder that was restarted began nobody knows when."""
    for name in there:
        record(tmp_path / name, 2.0, [(0.0, 2.0, "Me", LOUD)])

    assert refused("process", tmp_path) == (
        f"Error: {tmp_path} does not say enough of a recording to make a note of it. "
        "If there is a stereo.wav in it, give that file."
    )
    assert sorted(path.name for path in tmp_path.glob("*.wav")) == there


NONE_YET = "no note yet: `tapeback status` names the command."
