"""Regression: `tapeback stop` asked for the settings first, and left the microphone recording when
they were refused.

They belong to the terminal the recording is stopped in: another folder's .env, a variable mistyped
during the call. The recording ends whatever they are, and its sound waits for a run that can make
the note (ADR-022).
"""

import shlex
import shutil

import pytest

from tapeback.cli import cli
from tests.calls import LOUD, SESSION, lines
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_parecord import process_state
from tests.simulated_call import session_file

pytestmark = [
    pytest.mark.default_model,
    pytest.mark.usefixtures("cpu_only", "nemotron", "call"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]

REFUSED = {
    "a language that is none": (
        {"TAPEBACK_LANGUAGE": "german"},
        "TAPEBACK_LANGUAGE=german is no language Whisper has a code for; take a code such as de "
        "or ja, or auto",
    ),
    "a language the model does not know": (
        {"TAPEBACK_LANGUAGE": "de", "TAPEBACK_STT_MODEL": "gigaam-v4"},
        "GigaAM v4 knows Russian and English, not TAPEBACK_LANGUAGE=de; take parakeet-ultra or "
        "large-v3-turbo in `tapeback setup`",
    ),
    "a time zone that is none": (
        {"TAPEBACK_TIMEZONE": "Mars/Olympus"},
        "TAPEBACK_TIMEZONE: unknown time zone 'Mars/Olympus'; use an IANA name such as "
        "Europe/Madrid or UTC",
    ),
    "a list that is none": (
        {"TAPEBACK_TEMPERATURE": "0.0,0.2"},
        "TAPEBACK_TEMPERATURE: Input should be a list in brackets, as [0.0, 0.2]",
    ),
}


@pytest.fixture
def call(fake_audio, fake_parecord, monkeypatch):
    record(fake_audio / "fake.mic.wav", 5.5, [(0.0, 2.0, "Me", LOUD)])
    record(fake_audio / "fake.monitor.wav", 5.5, [(2.0, 5.0, "Ann", LOUD)])
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])


@pytest.mark.parametrize("refusal", REFUSED.values(), ids=REFUSED)
def test_the_microphone_stops_and_the_line_makes_the_note_later(
    runner, vault_env, recording_started, fake_parecord, monkeypatch, refusal
):
    there, why = refusal
    recording_started(SESSION, other_name="Anna", summarize=False)
    with monkeypatch.context() as elsewhere:
        for name, value in there.items():
            elsewhere.setenv(name, value)
        stopped = runner.invoke(cli, ["stop"])

    assert [process_state(recorder.pid) for recorder in fake_parecord()] == [None, None]
    assert not session_file().exists()
    folder = session_file().parent / "sessions" / SESSION
    said, command, where = stopped.output.splitlines()[-1].rsplit("`", 2)
    assert stopped.exit_code == 1
    assert said == (
        f"Error: Processing failed: {why}. Its audio stays in {folder}. To make its note, run "
    )
    assert where == " where the recording started."
    assert not list(vault_env.iterdir())

    later = runner.invoke(cli, shlex.split(command)[1:])

    assert later.exit_code == 0, later.output + repr(later.exception)
    assert lines(vault_env) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Anna:** The report is ready.",
    ]
    assert "Summarizing..." not in later.output


@pytest.mark.parametrize("refusal", REFUSED.values(), ids=REFUSED)
def test_status_shows_the_recording_before_it_refuses(
    runner, recording_started, monkeypatch, refusal
):
    there, why = refusal
    recording_started(SESSION)
    for name, value in there.items():
        monkeypatch.setenv(name, value)

    shown = runner.invoke(cli, ["status"])

    assert shown.exit_code == 1
    assert shown.output.splitlines()[0] == f"Recording in progress: {SESSION}"
    assert shown.output.splitlines()[-1] == f"Error: {why}"
