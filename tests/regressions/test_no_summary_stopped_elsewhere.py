"""Regression: `--no-summarize` held only in the process it was given to.

A recording begun with `tapeback start --no-summarize` and ended by `tapeback stop` in another
terminal, or from the tray, was summarized all the same: what was said went to the LLM.
"""

import os
import signal
import subprocess
import sys
from unittest.mock import patch

import pytest

from tapeback.cli import cli
from tests.fake_parecord import wait_until
from tests.fixtures import mock_whisper_by_channel

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-10-06_10-30-00"


@pytest.mark.parametrize("refusal", [["--no-summarize"], []], ids=["refused", "not refused"])
def test_what_start_was_told_of_the_summary_holds_for_a_stop_elsewhere(
    runner, vault_env, fake_parecord, llm_endpoint, monkeypatch, refusal
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "large-v3-turbo")
    monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen3.5-4b")
    heard = mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "Keep it between us.")],
        monitor_segments=[(2.0, 4.0, "The offer is ready.")],
    )
    start = [sys.executable, "-c", "from tapeback.cli import cli; cli()", "start", SESSION]
    # From a folder without settings: a developer's .env lies in the repository's root.
    with subprocess.Popen(
        [*start, "--no-live", *refusal],
        cwd=vault_env,
        start_new_session=True,
        stderr=subprocess.PIPE,
    ) as started:
        try:
            assert wait_until(lambda: len(fake_parecord()) == 2 or started.poll() is not None)
            assert started.poll() is None, started.communicate()
            with patch("tapeback._whisper.WhisperModel", return_value=heard):
                result = runner.invoke(cli, ["stop"])
            started.communicate(timeout=5)
        finally:
            if started.poll() is None:
                os.killpg(started.pid, signal.SIGTERM)

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "The offer is ready." in (vault_env / "meetings" / f"{SESSION}.md").read_text()
    assert len(llm_endpoint.requests) == (0 if refusal else 1)
    assert ("Summarizing..." in result.stderr.splitlines()) is not bool(refusal)
