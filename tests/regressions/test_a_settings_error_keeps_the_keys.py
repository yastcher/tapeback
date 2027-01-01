"""Regression: a setting tapeback refused took the others with it into the terminal.

A rule over the settings together fails with all of them as its input, and pydantic quotes the
first and the last of its input: an API key came out whole.
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("refused", "why"),
    [
        ({"OTHER_NAME": "Room 1"}, "it is a room label"),
        ({"STT_BACKEND": "openai", "STT_MODEL": "whisper1"}, "Unsupported OpenAI STT model"),
        ({"LIVE": "true", "LIVE_INTERVAL": "5", "LIVE_MIN_CHUNK": "9"}, "cycles starve"),
    ],
    ids=["a name", "a cloud model", "live chunks"],
)
def test_a_refused_setting_says_why_and_shows_no_key(tmp_path, monkeypatch, refused, why):
    secrets = {"LLM_API_KEY": "sk-secret", "HF_TOKEN": "hf-secret"}
    for name, value in (refused | secrets).items():
        monkeypatch.setenv(f"TAPEBACK_{name}", value)

    run = subprocess.run(
        [sys.executable, "-c", "from tapeback.cli import cli; cli()", "status"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert run.returncode == 1
    assert why in run.stderr
    assert "secret" not in run.stdout + run.stderr
