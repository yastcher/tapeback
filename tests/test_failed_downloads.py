"""A model that did not come: whose fault it was, and what to do. Whisper's own downloader and the
one for the pinned files say it alike. Downloads that come: tests/test_pinned_models.py."""

import errno
import logging
from unittest.mock import patch

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from tapeback._whisper import fetch
from tapeback.cli import cli
from tapeback.settings import Settings
from tapeback.transcriber import Transcriber
from tests.fake_hub import hub

NOT_IN_THE_CACHE = LocalEntryNotFoundError("not in the cache")


def test_a_full_disk_is_not_the_hubs_fault(runner, real_env_files):
    full = OSError(errno.ENOSPC, "No space left on device", "model.bin")

    with patch("tapeback._whisper.download_model", side_effect=[NOT_IN_THE_CACHE, full]):
        result = runner.invoke(cli, ["setup", "--model", "tiny"])

    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        "Error: the speech model tiny could not be downloaded from huggingface.co (No space left "
        "on device); the next recording will try again"
    )


def test_a_file_that_is_not_the_model_is_for_a_person_to_delete(
    runner, real_env_files, nemotron, tmp_path, monkeypatch
):
    """No recording mends it: the file is in the cache, and is taken from there."""
    broken = tmp_path / "hub" / "model.gguf"
    broken.write_bytes(b"weig")
    hub(monkeypatch, broken, cached=True)

    result = runner.invoke(cli, ["setup", "--model", "gigaam-v4"])

    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        f"Error: {broken} has 4 bytes, not the 7 pinned; delete it and retry"
    )


@pytest.mark.parametrize(
    "begin",
    [
        lambda: fetch("tiny", lambda _line: None),
        lambda: Transcriber(Settings(stt_model="tiny", device="cpu")),
    ],
    ids=["setup", "a recording"],
)
def test_a_whisper_comes_without_talk_of_an_account(begin, monkeypatch, caplog):
    """The Hub advises one at every anonymous download, as if tapeback needed it."""
    hub_log = logging.getLogger("huggingface_hub.utils._http")
    monkeypatch.setattr(hub_log, "filters", [])  # an earlier test may have silenced it

    with (
        patch("tapeback._whisper.download_model", side_effect=[NOT_IN_THE_CACHE, "folder"]),
        patch("tapeback._whisper.WhisperModel"),
    ):
        begin()
    hub_log.warning("You are sending unauthenticated requests to the HF Hub.")

    assert caplog.records == []
