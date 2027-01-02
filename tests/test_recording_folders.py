"""The directory a recording lies in: whose it is, what is taken from it and what becomes of it
(ADR-022). What a stop leaves in tapeback's own: tests/test_kept_recording.py."""

import errno
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tapeback.cli import cli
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


@pytest.mark.usefixtures("recorded_call")
@pytest.mark.parametrize("told", [True, False], ids=["moved here", "of an older version"])
def test_it_is_taken_from_anywhere_and_a_folder_of_ones_own_stays_as_it_was(
    run, vault_env, recording_started, tmp_path, monkeypatch, told
):
    """The folder went with the recording, and everything else in it."""
    make, worked_in = tempfile.mkdtemp, []
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *at: worked_in.append(at[2]) or make(*at))
    recording_started(SESSION)
    Recorder().stop()
    mine = tmp_path / "another disk" / "acme"
    shutil.copytree(_folder(), mine)
    shutil.rmtree(_folder())
    if not told:
        (mine / "session.json").unlink()
    (mine / "photos").mkdir()
    (mine / "stereo.wav").write_bytes(b"another one of mine")
    killed = bytearray((mine / "monitor.wav").read_bytes())
    killed[40:44] = bytes(4)  # the length in the header of a recorder that was killed
    (mine / "monitor.wav").write_bytes(killed)
    before = {path: path.stat().st_mtime_ns for path in mine.rglob("*")}

    made = run("process", mine, "--no-diarize")

    assert {path: path.stat().st_mtime_ns for path in mine.rglob("*")} == before
    assert f"The files in {mine} are as they were.\n" in made.output
    assert worked_in == [_folder().parent]  # on the disk: an hour takes 1.6 GB, and /tmp is small
    assert not any(_folder().parent.iterdir())
    assert lines(vault_env, SESSION if told else "acme")[1].endswith(" The report is ready.")


def test_a_slip_in_a_folder_of_ones_own_stays_there(refused, tmp_path):
    for name in ("mic.wav", "monitor.wav"):
        record(tmp_path / name, 0.5, [(0.0, 0.5, "Me", LOUD)])

    assert refused("process", tmp_path).endswith(f"Its audio stays in {tmp_path}.")


@pytest.mark.usefixtures("recorded_call")
@pytest.mark.parametrize("way", ["a dot", "a link", "renamed"])
def test_the_folder_of_an_older_version_however_it_is_named(
    run, vault_env, recording_started, monkeypatch, tmp_path, way
):
    """It was transcribed to the end, and then its name was refused."""
    recording_started(SESSION)
    Recorder().stop()
    (_folder() / "session.json").unlink()
    given = {"a dot": Path("."), "a link": tmp_path / "link", "renamed": _folder("call with Anna")}
    if way == "a dot":
        monkeypatch.chdir(_folder())
    elif way == "a link":
        given[way].symlink_to(_folder())
    else:
        _folder().rename(given[way])

    run("process", given[way], "--no-diarize")

    assert len(lines(vault_env, "call-with-Anna" if way == "renamed" else SESSION)) == 2
    assert not any((session_file().parent / "sessions").iterdir())


def test_a_session_of_another_program_is_no_recording(refused, tmp_path):
    (tmp_path / "session.json").write_text('{"tabs": []}')

    assert refused("process", tmp_path) == (
        f"Error: {tmp_path} does not say enough of a recording to make a note of it. "
        "If there is a stereo.wav in it, give that file."
    )


@pytest.mark.usefixtures("recorded_call")
def test_the_folder_of_the_recording_in_progress_is_its_own(refused, recording_started):
    """Its session.json lies above the directory with the sound."""
    recording_started(SESSION)

    state = session_file().parent

    assert refused("process", state) == (
        f"Error: {state} is being recorded: `tapeback stop` makes its note."
    )


@pytest.mark.usefixtures("recorded_call")
@pytest.mark.parametrize("whose", ["an older tapeback's", "my own"])
def test_ctrl_c_names_the_command_wherever_the_folder_is(
    runner, recording_started, tmp_path, pressed_at, vault_env, whose
):
    """It ended without a word and with success, and there was no note."""
    recording_started(SESSION)
    Recorder().stop()
    (_folder() / "session.json").unlink()
    folder = _folder()
    if whose == "my own":
        folder = tmp_path / "acme"
        _folder().rename(folder)
    pressed_at("Splitting channels...")

    result = runner.invoke(cli, ["process", str(folder)])

    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        f"Stopped. The recording is kept. To make its note, run `tapeback process {folder}`."
    )
    assert {"mic.wav", "monitor.wav"} <= set(os.listdir(folder))


@pytest.mark.usefixtures("recorded_call")
def test_only_what_tapeback_has_put_into_the_folder_goes_with_it(run, recording_started):
    """TAPEBACK_SESSIONS_DIR may be where somebody keeps more than recordings. And a terminal killed
    with its live note leaves the piece it was hearing."""
    recording_started(SESSION)
    (_folder() / "photos").mkdir()
    (_folder() / "stereo.wav.txt").write_text("mine")
    for side in ("mic", "monitor"):
        (_folder() / f"chunk_{side}.4242.wav").write_bytes(b"a minute of the call")

    run("stop")

    assert sorted(os.listdir(_folder())) == ["photos", "stereo.wav.txt"]


@pytest.mark.usefixtures("recorded_call")
def test_a_folder_gone_by_half_is_no_recording_without_a_note(run, recording_started, monkeypatch):
    """A terminal closed while the files were being removed."""
    recording_started(SESSION)
    unlink = Path.unlink

    def closed(path: Path, **options) -> None:
        if path.suffix == ".wav":
            raise OSError(errno.EIO, "closed")
        unlink(path, **options)

    monkeypatch.setattr(Path, "unlink", closed)
    run("stop")

    assert "mic.wav" in os.listdir(_folder())
    assert "Recordings without a note" not in run("status").output
