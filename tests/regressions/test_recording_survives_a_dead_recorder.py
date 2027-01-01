"""Regression: one dead recorder ended a recording silently (ADR-022).

A recorder that died mid-meeting made `is_recording()` remove session.json: `tapeback
start` returned with no note and no message, the other `parecord` kept recording, and
a later `tapeback stop` found no session. A real Ctrl+C reaches the recorders as well
and ends them first, so the same silent exit followed a plain Ctrl+C. Spec:
docs/spec/2026-12-09-recording-survives-a-dead-recorder.md.

Faked, as in tests/test_recording_flow.py: `parecord` (a script on PATH), the Whisper
model and the user's Ctrl+C. Everything inside tapeback is real.
"""

import os
import shlex
import signal
import threading
import time
from pathlib import Path
from shutil import which
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tapeback import cli as cli_module
from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.fake_parecord import WAIT_SECONDS, gone, process_state, wait_until
from tests.fixtures import (
    create_mono_wav_segments,
    mock_whisper_by_channel,
    requires_dbus_next,
)

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-12-14_15-16-23"
START = ["start", SESSION, "--no-diarize", "--no-summarize", "--no-live"]
# Bounds the peer stop's processing, done in seconds with the fake model; never asserted on.
PEER_STOP_SECONDS = 60.0
RATE = 48000

# The channel whose recorder dies, and what the person reads about it. It speaks before its
# recorder dies and after the restart, the other one in between, while it is down.
DEATHS = {
    "mic": SimpleNamespace(
        recorder="the microphone recorder",
        channel="The microphone",
        lines=[
            "[00:00:00] **You:** I will send the report.",
            "[00:00:02] **Other:** Thanks, see you Friday.",
            "[00:00:04] **You:** One more thing.",
        ],
    ),
    "monitor": SimpleNamespace(
        recorder="the system audio recorder",
        channel="The system audio",
        lines=[
            "[00:00:00] **Other:** I will send the report.",
            "[00:00:02] **You:** Thanks, see you Friday.",
            "[00:00:04] **Other:** One more thing.",
        ],
    ),
}


def _sessions_root() -> Path:
    return Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions"


def _session_file() -> Path:
    return Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "session.json"


def _meeting_where_a_recorder_dies(recorded, dying: str):
    """Six seconds: the recorder dies after two, and the next one records the last two."""
    survivor = "mic" if dying == "monitor" else "monitor"
    said = {
        dying: [(0, 2, "I will send the report."), (4, 6, "One more thing.")],
        survivor: [(2, 4, "Thanks, see you Friday.")],
    }
    call = recorded(said, 6, dies={dying: [2]})
    assert call.result.exit_code == 0, call.result.output + repr(call.result.exception)
    return call


@pytest.mark.parametrize("dying", DEATHS)
def test_a_recorder_that_dies_mid_meeting_is_restarted(recorded, fake_parecord, dying):
    call = _meeting_where_a_recorder_dies(recorded, dying)

    # The terminal said what happened while it happened.
    assert call.watch == [
        f"Warning: {DEATHS[dying].recorder} stopped at 23:10:48 "
        "(Stream error: Connection terminated). Restarting it.",
        f"{DEATHS[dying].channel} is being recorded again from 23:10:49.",
    ]
    # A second recorder took over the dead one's channel, and none is left running.
    recorders = [call.device for call in fake_parecord()]
    assert (len(recorders), recorders[-1]) == (3, f"fake.{dying}")
    assert [process_state(call.pid) for call in fake_parecord()] == [None, None, None]
    assert not _session_file().exists()


@pytest.mark.parametrize("dying", DEATHS)
def test_the_note_of_a_meeting_whose_recorder_died_names_the_gap(recorded, dying):
    call = _meeting_where_a_recorder_dies(recorded, dying)

    # The vault's audio keeps the whole meeting: the gap is silence where the channel was
    # down, and the restarted take sits where it was recorded, not after the first.
    assert np.array_equal(call.stereo[:, 0], call.heard["mic"])
    assert np.array_equal(call.stereo[:, 1], call.heard["monitor"])

    # The note covers the meeting and says where the channel is missing and why.
    assert 'duration: "00:00:06"\n' in call.note
    assert (
        f"\n> [!warning] {DEATHS[dying].channel} was not recorded from 00:00:02 to "
        "00:00:04: its recorder stopped and was restarted.\n"
    ) in call.note
    assert call.note.endswith("\n\n".join(DEATHS[dying].lines) + "\n")
    assert list(_sessions_root().iterdir()) == []


def test_a_ctrl_c_that_ends_the_recorders_first_still_gives_the_note(
    runner, vault_env, fake_parecord, ctrl_c
):
    """The terminal's SIGINT reaches parecord too, and it exits within milliseconds:
    before `tapeback start` looks at it. Recorders found dead at a stop are not a gap."""
    ctrl_c(ends_recorders=True)
    model = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert "[!warning]" not in note
    assert note.endswith(
        "[00:00:00] **You:** I will send the report.\n\n"
        "[00:00:02] **Other:** Thanks, see you Friday.\n"
    )
    assert len(fake_parecord()) == 2
    assert not _session_file().exists()


def test_when_both_recorders_die_both_are_restarted_and_the_note_names_both_gaps(
    recorded, fake_parecord
):
    """A sound server restart ends both recorders at once: the common real case."""
    said = {"mic": [(0, 2, "I will send the report.")], "monitor": [(4, 6, "See you Friday.")]}

    call = recorded(said, 6, dies={"mic": [2], "monitor": [2]})

    assert call.result.exit_code == 0, call.result.output + repr(call.result.exception)
    why = "(Stream error: Connection terminated). Restarting it."
    assert call.watch == [
        f"Warning: the system audio recorder stopped at 23:10:48 {why}",
        f"Warning: the microphone recorder stopped at 23:10:48 {why}",
        "The system audio is being recorded again from 23:10:49.",
        "The microphone is being recorded again from 23:10:49.",
    ]
    assert sorted(it.device for it in fake_parecord()) == [
        "fake.mic",
        "fake.mic",
        "fake.monitor",
        "fake.monitor",
    ]
    assert np.array_equal(call.stereo[:, 0], call.heard["mic"])
    assert np.array_equal(call.stereo[:, 1], call.heard["monitor"])
    for channel in ("The microphone", "The system audio"):
        assert (
            f"> [!warning] {channel} was not recorded from 00:00:02 to 00:00:04: "
            "its recorder stopped and was restarted."
        ) in call.note.splitlines()


def test_the_silence_warning_reads_the_take_a_restarted_monitor_recorder_writes(
    runner, vault_env, fake_audio, ctrl_c, monkeypatch
):
    """The first monitor take had sound; the restarted recorder records silence. Watching
    the first file only, `tapeback start` would never have warned."""
    create_mono_wav_segments(fake_audio / "fake.monitor.wav", RATE, [(2, 0.8)])
    create_mono_wav_segments(fake_audio / "fake.monitor.1.wav", RATE, [(2, 0)])
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.monitor.0")
    monkeypatch.setenv("TAPEBACK_MONITOR_SILENCE_CHECK_SECONDS", "0")
    monkeypatch.setenv("TAPEBACK_MONITOR_SILENCE_WARN_SECONDS", "1.5")
    ctrl_c(after_recorders=3, polls_after=1)
    model = mock_whisper_by_channel(mic_segments=[(0.0, 2.0, "Hello?")], monitor_segments=[])

    with (
        patch("tapeback._whisper.WhisperModel", return_value=model),
        # No pactl to ask which output is recorded: the warning names none.
        patch("shutil.which", lambda name: None if name == "pactl" else which(name)),
    ):
        result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert (
        "Warning: the monitor has recorded nothing for 0 min. If the other side is talking, "
        "the meeting app plays to an output tapeback does not record."
    ) in result.output.splitlines()


def test_status_leaves_a_recording_with_a_dead_recorder_alone(
    runner, recording_started, monkeypatch
):
    """`tapeback status` only asks, yet it removed the session it was asked about."""
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    recording_started(SESSION)
    session = _session_file().read_bytes()

    result = runner.invoke(cli, ["status"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert result.output.startswith(f"Recording in progress: {SESSION}\n")
    assert _session_file().read_bytes() == session


@requires_dbus_next
def test_the_tray_status_leaves_a_recording_with_a_dead_recorder_alone(
    tray_app, recording_started, monkeypatch
):
    monkeypatch.setenv("FAKE_PARECORD_DIE", "fake.mic.0")
    recording_started(SESSION)
    session = _session_file().read_bytes()
    tray_app._recorder = Recorder()

    tray_app._on_status()

    assert _session_file().read_bytes() == session


def test_a_stop_from_another_terminal_while_a_recorder_is_down_gives_one_note(
    runner, vault_env, fake_parecord, monkeypatch
):
    """The mic dies, and `tapeback stop` claims the session before `tapeback start` looks
    again: start must neither restart the mic under the stop nor take the session from
    it. Before ADR-022 start removed session.json under the stop, which then failed with
    FileNotFoundError and wrote no note."""
    real_sleep = time.sleep
    peer: dict = {}

    def _peer_stop() -> None:
        try:
            cli.main(["stop"], standalone_mode=False)
        except Exception as error:  # the assertion below names it
            peer["error"] = error

    def _sleep(_seconds: float) -> None:
        if "thread" in peer:
            if time.monotonic() > peer["deadline"]:
                raise KeyboardInterrupt
            real_sleep(0.01)
            return
        wait_until(lambda: len(fake_parecord()) == 2)
        mic, monitor = sorted(fake_parecord(), key=lambda call: call.device)
        os.kill(mic.pid, signal.SIGKILL)
        wait_until(lambda: gone(mic.pid))
        peer["thread"] = threading.Thread(target=_peer_stop)
        peer["thread"].start()
        # The stop has claimed the session and signalled the recorders.
        wait_until(lambda: gone(monitor.pid))
        peer["deadline"] = time.monotonic() + WAIT_SECONDS

    monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=_sleep))
    model = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, START)
        # Inside the patch: start returns once the stop has claimed the session, while
        # the stop is still processing with the fake model.
        thread = peer.get("thread")
        if thread is not None:
            thread.join(PEER_STOP_SECONDS)
            assert not thread.is_alive()

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert thread is not None
    assert peer.get("error") is None
    assert [p.name for p in (vault_env / "meetings").iterdir()] == [f"{SESSION}.md"]
    recorders = fake_parecord()
    assert sorted(call.device for call in recorders) == ["fake.mic", "fake.monitor"]
    assert [process_state(call.pid) for call in recorders] == [None, None]
    assert not _session_file().exists()


def _says_it_is_too_short(result) -> None:
    session = _sessions_root() / SESSION
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.output.splitlines()[-1] == (
        "Error: Less than a second of sound was recorded: nothing to transcribe. "
        f"Its audio stays in {session}."
    )
    assert sorted(p.name for p in session.iterdir() if p.suffix == ".wav") == [
        "mic.wav",
        "monitor.wav",
    ]


def test_a_recording_stopped_within_its_first_second_says_so(
    runner, vault_env, fake_audio, fake_parecord, ctrl_c_while_recording
):
    """It failed with a traceback blaming the devices: the recorders had written less
    than a second, which is what a stop that early leaves."""
    for device in ("fake.mic", "fake.monitor"):
        create_mono_wav_segments(fake_audio / f"{device}.wav", RATE, [(0.5, 0.8)])

    result = runner.invoke(cli, START)

    _says_it_is_too_short(result)


def test_a_stop_within_the_first_second_says_so_too(runner, fake_audio, recording_started):
    """`tapeback stop` processes the recording itself, so it must say the same."""
    for device in ("fake.mic", "fake.monitor"):
        create_mono_wav_segments(fake_audio / f"{device}.wav", RATE, [(0.5, 0.8)])
    recording_started(SESSION)

    result = runner.invoke(cli, ["stop"])

    _says_it_is_too_short(result)


@pytest.mark.parametrize(
    ("told", "again"),
    [
        ({}, "`"),
        ({"summarize": False}, " --no-summarize` where the recording started"),
        ({"mask_pii": True}, "` where the recording started"),
    ],
    ids=["nothing else", "no summary", "what no option says"],
)
def test_a_stop_whose_processing_fails_says_where_the_audio_stays(
    runner, vault_env, recording_started, told, again
):
    """And what the recording was started with: neither the file keeps it nor this terminal."""
    recording_started(SESSION, other_name="Anna Smith", diarize_mic=True, **told)
    model = MagicMock()
    model.transcribe.side_effect = RuntimeError("decoder exploded")

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.output.splitlines()[-1] == (
        "Error: Processing failed: decoder exploded. "
        f"Its audio stays in {_sessions_root() / SESSION}. "
        f"To make its note, run `tapeback process {vault_env}/attachments/audio/{SESSION}.wav "
        f"--with 'Anna Smith' --diarize-mic{again}."
    )


def test_a_vault_that_cannot_be_written_costs_no_note(runner, vault_env, recording_started):
    """A disk that is not mounted, or a full one: the command waits for it in the last line."""
    recording_started(SESSION, diarize=False, summarize=False)
    (vault_env / "attachments").touch()  # a file where the folder should be

    result = runner.invoke(cli, ["stop"])

    session = _sessions_root() / SESSION
    said, command = result.output.splitlines()[-1].split(" To make its note, run `tapeback ")
    assert said.startswith("Error: Processing failed: [Errno 20] Not a directory: ")
    assert said.endswith(f"Its audio stays in {session}.")
    assert command == (
        f"process {session}/stereo.wav --name {SESSION} --no-diarize --no-summarize` "
        "where the recording started."
    )

    (vault_env / "attachments").unlink()
    heard = mock_whisper_by_channel([(0.0, 2.0, "I will send it.")], [(2.0, 4.0, "Thanks.")])
    with patch("tapeback._whisper.WhisperModel", return_value=heard):
        result = runner.invoke(cli, shlex.split(command.split("`")[0]))

    assert result.exit_code == 0, result.output
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert f'audio: "[[attachments/audio/{SESSION}.wav]]"' in note
    assert "**You:** I will send it." in note
    assert "**Other:** Thanks." in note
