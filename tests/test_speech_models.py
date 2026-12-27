"""A call transcribed by GigaAM or Parakeet (ADR-024).

Acceptance: docs/spec/2026-12-27-speech-models.md. Recordings go through the CLI, ffmpeg, the
engine's own processes and the vault for real; faked are the engine and the voice detector,
where tapeback ends (tests/fake_engine: people are tones, and each says the lines a test gives).
"""

import shutil

import pytest

from tapeback.cli import cli
from tests.calls import SESSION, TWO_PEOPLE, lines, note, two_people
from tests.fake_engine import they_say

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


@pytest.fixture(params=["gigaam-v4", "parakeet-ultra"])
def speech_model(request, monkeypatch) -> str:
    monkeypatch.setenv("TAPEBACK_STT_MODEL", request.param)
    return request.param


def process(runner, audio, *args: str):
    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION, "--no-summarize", *args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result


def test_the_note_has_the_words_and_who_said_them(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    """Scenario: the rest of the note does not notice which model it was."""
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )

    result = process(runner, two_people(tmp_path))

    assert lines(vault_env) == TWO_PEOPLE
    assert "*" not in note(vault_env).split("---")[-1].replace("**", "")
    assert "Warning" not in result.output
