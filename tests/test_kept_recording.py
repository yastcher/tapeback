"""A recording that was stopped and got no note, and the one command that makes it (ADR-022).

Scenarios: docs/spec/2027-01-02-what-a-stop-leaves.md. People are tones and everything inside
tapeback is real, its engine's processes included.
"""

import errno
import fcntl
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tapeback import _session
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.calls import LOUD, SESSION, lines, note
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_parecord import process_state, wait_until
from tests.fixtures import mock_whisper_by_channel, wav_samples
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
WITH_ANNA = [
    "[00:00:00] **Vera:** Shall we start?",
    "[00:00:02] **Anna:** The report is ready.",
]


def _folder(name: str = SESSION) -> Path:
    return session_file().parent / "sessions" / name


def _audio(vault: Path) -> list[str]:
    return sorted(path.name for path in (vault / "attachments" / "audio").iterdir())


@pytest.fixture
def call(fake_audio, fake_parecord, monkeypatch):
    record(fake_audio / "fake.mic.wav", 5.5, [(0.0, 2.0, "Me", LOUD)])
    record(fake_audio / "fake.monitor.wav", 5.5, [(2.0, 5.0, "Ann", LOUD)])
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")


@pytest.fixture
def run(runner):
    def invoke(*args: str | Path):
        result = runner.invoke(cli, list(map(str, args)))
        assert result.exit_code == 0, result.output + repr(result.exception)
        return result

    return invoke


@pytest.fixture
def refused(runner):
    """The last line of a command that could not do it."""

    def invoke(*args: str | Path) -> str:
        result = runner.invoke(cli, list(map(str, args)))
        assert result.exit_code == 1, result.output
        return result.output.splitlines()[-1]

    return invoke


@pytest.mark.usefixtures("call")
@pytest.mark.parametrize("trouble", [OSError("disk full"), KeyboardInterrupt()], ids=type)
@pytest.mark.parametrize("step", ["merge_takes", "process_stereo_file", "save_note"])
def test_the_line_about_it_ends_with_the_command(
    runner, vault_env, recording_started, run, step, trouble
):
    """What the start was told need not be said again, and nothing waits for it to be found."""
    recording_started(SESSION, other_name="Anna", your_name="Vera", diarize=False)

    with patch(f"tapeback._stopped.{step}", side_effect=trouble):
        stopped = runner.invoke(cli, ["stop"])

    failed = "Error: Processing failed: disk full."
    said = "Stopped." if isinstance(trouble, KeyboardInterrupt) else failed
    command = f"tapeback process {_folder()}"
    assert stopped.exit_code == 1
    assert stopped.output.splitlines()[-1] == (
        f"{said} The recording is kept. To make its note, run `{command}`."
    )

    run(*shlex.split(command)[1:])

    assert lines(vault_env) == WITH_ANNA
    assert os.listdir(vault_env / "meetings") == [f"{SESSION}.md"]
    assert not _folder().exists()


@pytest.mark.usefixtures("call")
def test_a_run_without_a_note_leaves_nothing_in_the_vault(runner, vault_env, recording_started):
    """Each try left a copy of the sound there, an hour of it 690 MB."""
    recording_started(SESSION)

    with patch("tapeback._stopped.process_stereo_file", side_effect=OSError("disk full")):
        runner.invoke(cli, ["stop"])
        runner.invoke(cli, ["process", str(_folder())])

    assert [path for path in vault_env.rglob("*") if path.is_file()] == []


@pytest.mark.usefixtures("call")
def test_a_tapeback_that_was_killed_leaves_it_too(vault_env, recording_started, run):
    """Nobody has said a line then, and what was refused at the start stays refused."""
    recording_started(SESSION, other_name="Anna", your_name="Vera", diarize=False)
    Recorder().stop()

    made = run("process", _folder())

    assert "As told where the recording started: no diarization." in made.output.splitlines()
    assert lines(vault_env) == WITH_ANNA
    assert _audio(vault_env) == [f"{SESSION}.wav"]


@pytest.mark.parametrize(
    ("troubles", "gap"),
    [
        ({"dies": {"mic": [2]}}, "00:00:02 to 00:00:04: its recorder stopped and was restarted"),
        ({"lost": {"mic": range(2, 6)}}, "00:00:02 to 00:00:06: no sound reached its recorder"),
    ],
    ids=["a recorder that died", "one without sound up to the stop"],
)
def test_the_note_still_tells_what_was_not_recorded(recorded, run, troubles, gap):
    """The merged file does not say it."""
    said = {"mic": [(0, 2, "I will send it."), (4, 6, "One more.")], "monitor": [(2, 6, "Yes.")]}
    with patch("tapeback._stopped.save_note", side_effect=OSError("disk full")):
        call = recorded(said, 6, **troubles)
    assert call.result.exit_code == 1
    heard = mock_whisper_by_channel(call.words("mic"), call.words("monitor"))

    with patch("tapeback._whisper.WhisperModel", return_value=heard):
        made = run("process", _folder(call.NAME))

    path = Path(made.output.splitlines()[-1].removeprefix("Saved: "))
    assert f"\n> [!warning] The microphone was not recorded from {gap}.\n" in path.read_text()
    stereo = wav_samples(path.parents[1] / "attachments" / "audio" / f"{call.NAME}.wav")
    assert np.array_equal(stereo[::2], call.heard["mic"])


@pytest.mark.usefixtures("call")
def test_its_directory_does_not_wait_for_the_summary(recording_started, run, monkeypatch):
    """That takes many minutes on one's own machine, and needs the note alone."""
    recording_started(SESSION)
    there = []
    monkeypatch.setattr(
        "tapeback._stopped.add_summary", lambda note, *_: there.extend([note, _folder().exists()])
    )

    run("stop")

    note_written, kept = there
    assert note_written.exists()
    assert kept is False


@pytest.mark.usefixtures("call")
def test_the_command_takes_its_usual_options(vault_env, recording_started, run, monkeypatch):
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "true")
    recording_started(SESSION, other_name="Anna", your_name="Vera")
    Recorder().stop()
    options = ["--name", "weekly standup", "--with", "Anna Smith", "--no-diarize", "--no-summarize"]

    made = run("process", _folder(), *options)

    assert "Diarizing speakers..." not in made.output
    assert "Summarizing..." not in made.output
    assert lines(vault_env, "weekly-standup") == [
        "[00:00:00] **Vera:** Shall we start?",
        "[00:00:02] **Anna Smith:** The report is ready.",
    ]
    assert _audio(vault_env) == ["weekly-standup.wav"]


@pytest.mark.usefixtures("call")
def test_it_is_taken_wherever_the_directory_is_by_now(vault_env, recording_started, run, tmp_path):
    recording_started(SESSION)
    Recorder().stop()
    moved = tmp_path / "another disk" / "old call"
    shutil.copytree(_folder(), moved)
    shutil.rmtree(_folder())

    run("process", moved, "--no-diarize")

    assert lines(vault_env)[1] == "[00:00:02] **Other:** The report is ready."
    assert not moved.exists()


@pytest.mark.usefixtures("call")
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


@pytest.mark.usefixtures("call")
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


@pytest.mark.usefixtures("call")
def test_one_that_is_still_recorded_is_left_alone(refused, recording_started, fake_parecord):
    """An older one looks the same: two growing files. Its directory would have gone."""
    recording_started(SESSION)

    assert refused("process", _folder()) == (
        f"Error: {_folder()} is being recorded: `tapeback stop` makes its note."
    )
    assert [process_state(recorder.pid) for recorder in fake_parecord()] == ["S", "S"]
    assert {"mic.wav", "monitor.wav"} <= set(os.listdir(_folder()))


@pytest.mark.usefixtures("call")
def test_two_do_not_make_one_note(refused, run, vault_env, recording_started):
    """The first to finish would take the sound from under the other."""
    recording_started(SESSION)
    Recorder().stop()
    there = sorted(os.listdir(_folder()))
    another = os.open(_folder(), os.O_RDONLY)
    fcntl.flock(another, fcntl.LOCK_EX)

    said = refused("process", _folder())

    assert said == f"Error: The note of {_folder()} is being made already."
    assert sorted(os.listdir(_folder())) == there
    os.close(another)
    run("process", _folder(), "--no-diarize")
    assert len(lines(vault_env)) == 2


@pytest.mark.usefixtures("call")
def test_a_vault_that_cannot_be_written_is_found_before_the_work(
    refused, vault_env, recording_started
):
    recording_started(SESSION)
    (vault_env / "attachments" / "audio").mkdir(parents=True)
    (vault_env / "meetings").mkdir(mode=0o500)

    with patch("tapeback._stopped.merge_takes") as merged:
        said = refused("stop")

    merged.assert_not_called()
    assert said == (
        f"Error: Processing failed: [Errno 13] Permission denied: '{vault_env}/meetings'. "
        f"The recording is kept. To make its note, run `tapeback process {_folder()}`."
    )


@pytest.mark.usefixtures("call")
def test_a_recording_deleted_while_it_ran_is_over_all_the_same(
    refused, recording_started, fake_parecord
):
    """It would have to be stopped for ever, and no other could begin."""
    recording_started(SESSION)
    shutil.rmtree(_folder())

    assert refused("stop") == f"Error: No such file or directory: {_folder()}"
    assert [process_state(recorder.pid) for recorder in fake_parecord()] == [None, None]
    assert not session_file().exists()


@pytest.mark.usefixtures("call")
def test_a_full_disk_leaves_the_stop_to_be_repeated(refused, run, vault_env, recording_started):
    """Not a word of the recording fits beside its sound, so it stays known where it was."""
    recording_started(SESSION)
    full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), "session.json")
    gone = subprocess.Popen(["true"])
    gone.wait()
    with patch.object(_session, "keep", side_effect=full), patch("os.getpid", lambda: gone.pid):
        assert refused("stop") == "Error: No space left on device: session.json"

    run("stop")

    assert len(lines(vault_env)) == 2


@pytest.mark.usefixtures("call")
def test_what_is_kept_is_as_private_as_the_sound(recording_started):
    """The names of a call, and the words to mask in it."""
    recording_started(SESSION, other_name="Anna", mask_terms="Zoltan")
    Recorder().stop()

    kept = _folder() / "session.json"
    assert json.loads(kept.read_text())["other_name"] == "Anna"
    assert kept.stat().st_mode & 0o777 == 0o600
    assert "stopping" not in json.loads(kept.read_text())


@pytest.mark.usefixtures("call")
def test_a_second_trouble_names_the_command_again(refused, run, recording_started, vault_env):
    recording_started(SESSION)
    Recorder().stop()

    with patch("tapeback._stopped.save_note", side_effect=KeyboardInterrupt):
        said = refused("process", _folder())

    assert said == (
        f"Stopped. The recording is kept. To make its note, run `tapeback process {_folder()}`."
    )
    run("process", _folder())
    assert "partial" not in note(vault_env)


NONE_YET = "no note yet: `tapeback status` names the command."


@pytest.fixture
def left(recording_started, fake_parecord):
    """Recordings whose stop was killed right after they had ended, one after the other."""

    def leave(*names: str) -> None:
        for name in names:
            heard = len(fake_parecord()) + 2
            recording_started(name)
            assert wait_until(lambda heard=heard: len(fake_parecord()) == heard)
            Recorder().stop()

    return leave


@pytest.mark.usefixtures("call")
def test_whoever_missed_the_line_hears_of_it_from_the_next_command(left, run, refused, ctrl_c):
    left("daily", "review")

    status = run("status").output.splitlines()

    begins = status.index("Recordings without a note:")
    assert status[begins : begins + 4] == [
        "Recordings without a note:",
        f"  1 MiB: tapeback process {_folder('daily')}",
        f"  1 MiB: tapeback process {_folder('review')}",
        "",
    ]
    assert refused("stop") == f"Error: No recording in progress. 2 recordings have {NONE_YET}"

    run("process", _folder("review"), "--no-diarize")
    ctrl_c(after_recorders=6)
    started = run("start", "planning", "--no-diarize", "--no-live").output.splitlines()

    assert started.index(f"1 recording has {NONE_YET}") < started.index("Stopping...")

    run("process", _folder("daily"), "--no-diarize")
    assert "Recordings without a note:" not in run("status").output
    assert refused("stop") == "Error: No recording in progress."


@pytest.mark.usefixtures("call")
def test_one_that_has_nothing_to_wait_for_is_not_told_of(left, refused, run, fake_audio, tmp_path):
    """Its note is being made; an older tapeback left it, and its note may have been made by hand;
    there is no second of sound in it."""
    left("now", "older")
    (_folder("older") / "session.json").unlink()
    for side in ("mic", "monitor"):
        record(fake_audio / f"fake.{side}.wav", 0.5, [(0.0, 0.5, "Me", LOUD)])
    left("slip")
    another = os.open(_folder("now"), os.O_RDONLY)
    fcntl.flock(another, fcntl.LOCK_EX)
    assert refused("stop") == f"Error: No recording in progress. 1 recording has {NONE_YET}"

    assert refused("process", _folder("slip")).startswith("Error: Less than a second of sound")

    assert refused("stop") == "Error: No recording in progress."
    assert "Recordings without a note:" not in run("status").output
    os.close(another)


@pytest.mark.usefixtures("call")
def test_a_stop_where_a_setting_is_refused_says_there_is_nothing_to_stop(
    left, refused, monkeypatch
):
    left("daily")
    monkeypatch.setenv("TAPEBACK_TIMEZONE", "Mars/Olympus")

    assert refused("stop") == "Error: No recording in progress."
