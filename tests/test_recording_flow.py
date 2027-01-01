"""A meeting recorded the way a user records one: `tapeback start`, Ctrl+C, a note.

Everything inside tapeback is real — the Recorder, the session directory and its
privacy check, the stop signals, ffmpeg, the pipeline, the vault. Only what sits
outside it is faked, at its boundary: `parecord` (a script on PATH writing real WAVs),
the Whisper model (answering per channel), and the user's Ctrl+C. The checks this
replaces mocked tapeback's own parts, so no test ever ran this path end to end.

Writing it exposed a stop that always waited out its five-second kill timeout. A flow
cannot see a wait — spawning ffmpeg afterwards reaps the leftover processes anyway —
so that check lives in tests/regressions/test_stop_reaps_recorders.py.
"""

import os
import shlex
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tapeback import pipeline
from tapeback.cli import cli
from tests.fake_pyannote import FakeAnnotation
from tests.fixtures import (
    mock_whisper_by_channel,
    process_state,
    requires_pyannote,
)

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-10-06_10-30-00"
START = ["start", SESSION, "--no-diarize", "--no-summarize", "--no-live"]


def _meeting():
    return mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )


def _sessions_root() -> Path:
    return Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions"


def test_start_then_ctrl_c_records_transcribes_and_cleans_up(
    runner, vault_env, fake_parecord, ctrl_c_while_recording
):
    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(cli, START)

    assert result.exit_code == 0, result.output + repr(result.exception)

    # Both channels were recorded into one private directory under the XDG state dir.
    recorders = fake_parecord()
    assert sorted(call.device for call in recorders) == ["fake.mic", "fake.monitor"]
    assert [call.dir_mode for call in recorders] == ["700", "700"]
    # Nothing is left recording once the meeting is processed.
    assert [process_state(call.pid) for call in recorders] == [None, None]

    # The note says who said what, and when.
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert "date: 2026-10-06\n" in note
    assert 'time: "10:30"\n' in note
    assert 'duration: "00:00:04"\n' in note
    assert note.endswith(
        "[00:00:00] **You:** I will send the report.\n\n"
        "[00:00:02] **Other:** Thanks, see you Friday.\n"
    )

    # The audio is in the vault once, as the stereo merge of both channels.
    assert [p.name for p in (vault_env / "attachments" / "audio").iterdir()] == [f"{SESSION}.wav"]
    with wave.open(str(vault_env / "attachments" / "audio" / f"{SESSION}.wav"), "rb") as wf:
        assert (wf.getnchannels(), wf.getframerate(), wf.getnframes()) == (2, 48000, 192000)

    # Processed, so nothing is left to recover and nothing is still recording.
    assert list(_sessions_root().iterdir()) == []
    assert not (Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "session.json").exists()


@requires_pyannote
def test_a_diarized_meeting_writes_its_transcript_once(
    runner, vault_env, fake_parecord, ctrl_c_while_recording, monkeypatch
):
    """The note holds the diarized transcript alone. It used to print the raw
    You/Other transcript first and the same text again with the speakers told apart."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    meeting = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[
            (
                2.0,
                4.0,
                "Thanks a lot. See you Friday.",
                [
                    (2.0, 2.4, "Thanks"),
                    (2.4, 2.6, "a"),
                    (2.6, 3.0, "lot."),
                    (3.0, 3.3, "See"),
                    (3.3, 3.6, "you"),
                    (3.6, 4.0, "Friday."),
                ],
            )
        ],
    )
    # A second each: a shorter turn would join the speech around it.
    turns = FakeAnnotation([(2.0, 3.0, "SPEAKER_00"), (3.0, 4.0, "SPEAKER_01")])

    with (
        patch("tapeback._whisper.WhisperModel", return_value=meeting),
        patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: turns),
    ):
        result = runner.invoke(cli, ["start", SESSION, "--no-summarize", "--no-live"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Diarization: pyannote/speaker-diarization-3.1 on cpu" in result.output
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert note.count("See you Friday.") == 1
    assert note.endswith(
        "---\n\n"
        "[00:00:00] **You:** I will send the report.\n\n"
        "[00:00:02] **Speaker 1:** Thanks a lot.\n\n"
        "[00:00:03] **Speaker 2:** See you Friday.\n"
    )


@requires_pyannote
def test_a_local_summary_loads_its_model_once_diarization_gives_the_gpu_back(
    runner, vault_env, fake_parecord, ctrl_c_while_recording, fake_llama_server, monkeypatch
):
    """Whisper, pyannote and the summary model never share the card: the server starts
    after the last GPU release and is gone when the command returns."""
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "local")
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_SERVER", str(fake_llama_server.binary))
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_MODEL", str(fake_llama_server.model))
    released: list[float] = []
    real_release = pipeline.free_gpu_memory

    def release() -> None:
        released.append(time.time())
        real_release()

    monkeypatch.setattr(pipeline, "free_gpu_memory", release)
    meeting = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.", [(2.0, 4.0, "Friday.")])],
    )
    turns = FakeAnnotation([(2.0, 4.0, "SPEAKER_00")])

    with (
        patch("tapeback._whisper.WhisperModel", return_value=meeting),
        patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: turns),
    ):
        result = runner.invoke(cli, ["start", SESSION, "--no-live"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert "Discussed the project plan and assigned tasks." in note
    assert "**Speaker 1:**" in note
    [start] = fake_llama_server.starts()
    assert len(released) == 2  # after transcription, after diarization
    assert released[-1] < start["time"]
    assert process_state(start["pid"]) is None


def test_failed_processing_keeps_the_recording_for_recovery(
    runner, vault_env, fake_parecord, ctrl_c_while_recording
):
    """Sessions outlive a reboot so that a meeting whose processing failed can still be
    processed. That promise is only worth something if a failure leaves the audio, and
    says where it is and what makes the note: one line, not a traceback (ADR-022)."""
    model = MagicMock()
    model.transcribe.side_effect = RuntimeError("decoder exploded")

    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(cli, START)

    session = _sessions_root() / SESSION
    audio = vault_env / "attachments" / "audio" / f"{SESSION}.wav"
    command = f"tapeback process {audio} --no-diarize --no-summarize"
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.output.splitlines()[-1] == (
        f"Error: Processing failed: decoder exploded. Its audio stays in {session}. "
        f"To make its note, run `{command}`."
    )
    assert sorted(p.name for p in session.iterdir() if p.name.endswith(".wav")) == [
        "mic.wav",
        "mic_16k.wav",
        "monitor.wav",
        "monitor_16k.wav",
        "stereo.wav",
    ]
    assert [process_state(call.pid) for call in fake_parecord()] == [None, None]
    assert not (vault_env / "meetings").exists()

    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        again = runner.invoke(cli, shlex.split(command)[1:])

    assert again.exit_code == 0, again.output + repr(again.exception)
    assert (
        (vault_env / "meetings" / f"{SESSION}.md")
        .read_text()
        .endswith(
            "[00:00:00] **You:** I will send the report.\n\n"
            "[00:00:02] **Other:** Thanks, see you Friday.\n"
        )
    )
    assert list(audio.parent.iterdir()) == [audio]


@pytest.mark.usefixtures("ctrl_c_while_recording")
@pytest.mark.parametrize("mode", [0o700, 0o755], ids=["private dir records", "shared dir refused"])
def test_start_records_only_into_a_directory_no_one_else_can_reach(
    runner, vault_env, fake_parecord, monkeypatch, tmp_path, mode
):
    """The same command on the same directory, one permission bit apart: the refusal is
    the privacy check and nothing else, and it happens before anything is recorded."""
    chosen = tmp_path / "sessions"
    chosen.mkdir()
    chosen.chmod(mode)
    monkeypatch.setenv("TAPEBACK_SESSIONS_DIR", str(chosen))

    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(cli, START)

    if mode == 0o700:
        assert result.exit_code == 0, result.output + repr(result.exception)
        assert [call.dir_mode for call in fake_parecord()] == ["700", "700"]
        assert (vault_env / "meetings" / f"{SESSION}.md").exists()
    else:
        assert result.exit_code == 1
        assert result.output == (
            f"Error: Refusing to use {chosen}: reachable by other users (mode 0755, expected "
            f"0700). If it is yours, run: chmod 700 {chosen}\n"
        )
        assert fake_parecord() == []
        assert list(chosen.iterdir()) == []
