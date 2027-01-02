"""Regression: a setting tapeback refused came as a traceback, and took the others with it.

A rule over the settings together fails with all of them as its input, and pydantic quotes the
first and the last of its input: an API key came out whole.
"""

import subprocess
import sys

import pytest

SECRETS = {"LLM_API_KEY": "sk-secret", "HF_TOKEN": "hf-secret"}


@pytest.mark.parametrize(
    ("refused", "why"),
    [
        (
            {"OTHER_NAME": "Room 1"},
            "TAPEBACK_OTHER_NAME cannot name the other side: it is a room label",
        ),
        (
            {"STT_BACKEND": "openai", "STT_MODEL": "whisper1"},
            "Unsupported OpenAI STT model 'whisper1'. Supported: whisper-1, gpt-transcribe, "
            "gpt-4o-transcribe-diarize",
        ),
        (
            {"LIVE": "true", "LIVE_INTERVAL": "5", "LIVE_MIN_CHUNK": "9"},
            "live_min_chunk (9.0s) must be <= live_interval (5s); otherwise cycles starve.",
        ),
        (
            {"BEAM_SIZE": "many", "TIMEZONE": "Mars"},
            "TAPEBACK_BEAM_SIZE: Input should be a valid integer, unable to parse string as an "
            "integer\nTAPEBACK_TIMEZONE: unknown time zone 'Mars'; use an IANA name such as "
            "Europe/Madrid or UTC",
        ),
        (
            {"TEMPERATURE": "0.0,0.2"},
            "TAPEBACK_TEMPERATURE: Input should be a list in brackets, as [0.0, 0.2]",
        ),
    ],
    ids=["a name", "a cloud model", "live chunks", "two at once", "no list"],
)
def test_a_refused_setting_is_a_line_that_says_why(tmp_path, monkeypatch, refused, why):
    for name, value in (refused | SECRETS).items():
        monkeypatch.setenv(f"TAPEBACK_{name}", value)

    run = subprocess.run(
        [sys.executable, "-c", "from tapeback.cli import cli; cli()", "status"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert (run.returncode, run.stdout, run.stderr) == (1, "Not recording.\n", f"Error: {why}\n")
