"""Mic speaker labels through the real CLI, audio split, filter, and Markdown."""

import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tapeback.cli import cli
from tapeback.models import VoiceProfile, VoiceSample
from tapeback.voice_profiles import load_profiles, save_profiles
from tests.fake_parecord import wait_until
from tests.fake_pyannote import pyannote_output
from tests.fixtures import (
    create_mono_wav,
    create_mono_wav_segments,
    create_stereo_wav_segments,
    mock_whisper_by_channel,
    mock_whisper_transcribe,
    requires_pyannote,
)

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]

SESSION = "2026-12-21_10-30-00"
ROOM_1 = "[00:00:00] **Room 1:** Bring the red folder."
ROOM_2 = "[00:00:04] **Room 2:** Mark the blue page."
UNMATCHED = "[00:00:06] **Room:** Keep the spare copy."
OTHER = "[00:00:02] **Speaker 1:** Can you hear me?"
MIC = [
    (0.0, 2.0, "Bring the red folder."),
    (2.0, 4.0, "Duplicated monitor line.", [(2.0, 4.0, "Duplicated monitor line.")]),
    (
        4.0,
        8.0,
        "Mark the blue page. Keep the spare copy.",
        [(4.0, 6.0, "Mark the blue page."), (6.0, 6.8, "Keep the spare copy.")],
    ),
]
REMOTE = [(2.0, 4.0, "Can you hear me?")]
CHANNELS = [(2, 0.8, 0.0), (2, 0.12, 0.8), (4, 0.8, 0.0)]


def _note(vault: Path) -> Path:
    return vault / "meetings" / f"{SESSION}.md"


def _transcript(vault: Path) -> list[str]:
    return [line for line in _note(vault).read_text().splitlines() if line.startswith("[00:")]


def _model(audio, **_kwargs):
    if Path(audio).name == "mic_16k.wav":
        turns = [(0.0, 2.0, "SPEAKER_00"), (4.0, 6.0, "SPEAKER_01")]
        return pyannote_output(turns, {"SPEAKER_00": [1, 0], "SPEAKER_01": [0, 1]})
    # After the words, enough speech to learn a voice from.
    turns = [(2.0, 4.0, "SPEAKER_00"), (10.0, 30.0, "SPEAKER_00")]
    return pyannote_output(turns, {"SPEAKER_00": [1, 0]})


@contextmanager
def _local_models(diarize=_model, whisper=None):
    model = whisper if whisper is not None else mock_whisper_by_channel(MIC, REMOTE)
    with (
        patch("tapeback._whisper.WhisperModel", return_value=model),
        patch("pyannote.audio.Pipeline.from_pretrained", return_value=diarize) as load,
    ):
        yield load


def _stereo(tmp_path: Path, channels=CHANNELS) -> Path:
    audio = tmp_path / f"{SESSION}.wav"
    create_stereo_wav_segments(audio, 48000, channels)
    return audio


def _run(runner, *args):
    result = runner.invoke(cli, list(args))
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result


@requires_pyannote
@pytest.mark.parametrize("mode", ["default", "flag", "setting", "disabled", "global-off"])
def test_stereo_room_mode_is_opt_in(mode, runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    if mode in {"setting", "disabled"}:
        monkeypatch.setenv("TAPEBACK_DIARIZE_MIC", "true")
    if mode == "global-off":
        monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    audio = _stereo(tmp_path)
    args = ["process", str(audio), "--no-summarize"]
    if mode in {"flag", "disabled", "global-off"}:
        args.append("--diarize-mic")
    if mode == "disabled":
        args.append("--no-diarize")
    diarize = Mock(wraps=_model)
    with _local_models(diarize) as load:
        _run(runner, *args)
    calls = [Path(c.args[0]).name for c in diarize.call_args_list]
    assert load.call_count == len(calls)
    assert ("room_speakers: true\n" in _note(vault_env).read_text()) == (
        mode in {"flag", "setting"}
    )
    if mode in {"flag", "setting"}:
        assert calls == ["monitor_16k.wav", "mic_16k.wav"]
        assert _transcript(vault_env) == [ROOM_1, OTHER, ROOM_2, UNMATCHED]
    else:
        assert calls == (["monitor_16k.wav"] if mode == "default" else [])
        system_line = OTHER if mode == "default" else "[00:00:02] **Other:** Can you hear me?"
        assert _transcript(vault_env) == [
            "[00:00:00] **You:** Bring the red folder.",
            system_line,
            "[00:00:04] **You:** Mark the blue page. Keep the spare copy.",
        ]


@requires_pyannote
@pytest.mark.parametrize("side", ["mic", "monitor", "bleed"])
def test_one_side_does_not_require_the_other(side, runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    amplitudes = {
        "mic": [(2, 0.8, 0), (2, 0, 0), (4, 0.8, 0)],
        "monitor": [(2, 0, 0), (2, 0, 0.8), (4, 0, 0)],
        "bleed": [(2, 0, 0), (2, 0.12, 0.8), (4, 0, 0)],
    }
    audio, diarize = _stereo(tmp_path, amplitudes[side]), Mock(wraps=_model)
    with _local_models(diarize):
        result = _run(runner, "process", str(audio), "--diarize-mic", "--no-summarize")
    assert [Path(c.args[0]).name for c in diarize.call_args_list] == [
        "mic_16k.wav" if side == "mic" else "monitor_16k.wav"
    ]
    assert _transcript(vault_env) == ([ROOM_1, ROOM_2, UNMATCHED] if side == "mic" else [OTHER])
    if side == "mic":
        assert "Skipping system-audio diarization: the system audio is silent." in result.output


@requires_pyannote
def test_mic_flag_does_not_change_mono(runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    audio = tmp_path / f"{SESSION}.wav"
    create_mono_wav(audio, duration=4)
    turns = pyannote_output([(0, 2, "A"), (2, 4, "B")], {"A": [1, 0], "B": [0, 1]})
    model = mock_whisper_transcribe([(0, 2, "Red folder."), (2, 4, "Blue page.")])
    with _local_models(lambda *_a, **_k: turns, model) as load:
        _run(runner, "process", str(audio), "--diarize-mic", "--no-summarize")
    assert load.call_count == 1
    assert _transcript(vault_env) == [
        "[00:00:00] **Speaker 1:** Red folder.",
        "[00:00:02] **Speaker 2:** Blue page.",
    ]


@requires_pyannote
@pytest.mark.parametrize("mode", ["flag", "stop-setting", "disabled"])
def test_a_different_terminal_keeps_the_start_choice(
    runner, vault_env, fake_audio, fake_parecord, monkeypatch, mode
):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "large-v3-turbo")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")
    for i, device in enumerate(("mic", "monitor"), start=1):
        create_mono_wav_segments(
            fake_audio / f"fake.{device}.wav", 48000, [(s[0], s[i]) for s in CHANNELS]
        )
    command = [sys.executable, "-c", "from tapeback.cli import cli; cli()"]
    command += ["start", SESSION, "--no-live"]
    if mode != "stop-setting":
        command.append("--diarize-mic")
    if mode == "disabled":
        command.append("--no-diarize")
    # From a folder without settings: a developer's .env lies in the repository's root.
    with subprocess.Popen(
        command, cwd=vault_env, start_new_session=True, stderr=subprocess.PIPE
    ) as started:
        try:
            assert wait_until(lambda: len(fake_parecord()) == 2 or started.poll() is not None)
            assert started.poll() is None, started.communicate()
            if mode != "flag":
                monkeypatch.setenv("TAPEBACK_DIARIZE_MIC", "true")
            with _local_models() as load:
                _run(runner, "stop")
            assert load.call_count == (0 if mode == "disabled" else 2)
            assert ("room_speakers: true\n" in _note(vault_env).read_text()) == (mode != "disabled")
            if mode != "disabled":
                assert _transcript(vault_env) == [ROOM_1, OTHER, ROOM_2, UNMATCHED]
            else:
                assert _transcript(vault_env)[0] == "[00:00:00] **You:** Bring the red folder."
            started.communicate(timeout=5)
            assert started.returncode == 0
        finally:
            if started.poll() is None:
                os.killpg(started.pid, signal.SIGTERM)


@requires_pyannote
def test_room_labels_do_not_collide_with_old_profiles_or_remote_renames(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    audio = _stereo(tmp_path)
    sample = VoiceSample(vector=(1.0, 0.0), session="past", speaker="SPEAKER_00")
    save_profiles([VoiceProfile(id="legacy", name="Room 1", samples=(sample,))])
    with _local_models() as load:
        _run(runner, "process", str(audio), "--diarize-mic", "--no-summarize")
        assert _transcript(vault_env) == [ROOM_1, OTHER, ROOM_2, UNMATCHED]
        rejected = runner.invoke(cli, ["voices", "learn", str(_note(vault_env)), "Room 1=Pat"])
        assert rejected.exit_code == 1
        assert "Room labels cannot be learned" in rejected.output
        renamed = runner.invoke(cli, ["voices", "learn", str(_note(vault_env)), "Speaker 1=Room 2"])
        assert renamed.exit_code == 1
        assert "it is a room label" in renamed.output
        assert load.call_count == 2
        learned = _run(runner, "voices", "learn", str(_note(vault_env)), "Speaker 1=Ann")
    assert "Nobody is known as Room 1 now." in learned.output
    assert [(p.name, len(p.samples)) for p in load_profiles()] == [("Ann", 2)]
    assert _transcript(vault_env) == [
        ROOM_1,
        "[00:00:02] **Ann:** Can you hear me?",
        ROOM_2,
        UNMATCHED,
    ]


def test_room_mode_without_pyannotes_token_stays_anonymous(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "pyannote")
    audio = _stereo(tmp_path)
    model = mock_whisper_by_channel(MIC, REMOTE)
    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = _run(runner, "process", str(audio), "--diarize-mic", "--no-summarize")
    assert "speakers are not told apart: pyannote needs a Hugging Face token" in result.output
    assert _transcript(vault_env)[0] == "[00:00:00] **Room:** Bring the red folder."


@requires_pyannote
def test_a_remote_model_with_speaker_labels_skips_local_passes(
    runner, vault_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gpt-4o-transcribe-diarize")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    audio = _stereo(tmp_path)
    client = Mock()
    client.audio.transcriptions.create.return_value = SimpleNamespace(
        language="en",
        segments=[
            SimpleNamespace(speaker="A", start=0.0, end=2.0, text="Bring the red folder."),
            SimpleNamespace(speaker="B", start=2.0, end=4.0, text="Can you hear me?"),
        ],
    )
    with (
        patch("openai.OpenAI", return_value=client),
        patch("pyannote.audio.Pipeline.from_pretrained") as load,
    ):
        result = _run(runner, "process", str(audio), "--diarize-mic", "--no-summarize")
    assert load.call_count == 0
    assert client.audio.transcriptions.create.call_count == 2
    assert "Skipping local diarization" in result.output
    assert _transcript(vault_env) == [
        "[00:00:00] **Room:** Bring the red folder.",
        "[00:00:02] **Speaker 2:** Can you hear me?",
    ]
