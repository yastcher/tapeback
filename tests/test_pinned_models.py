"""Model files pinned by revision and checksum: the Hub is faked, the files are real."""

import errno
import hashlib
import logging
import socket
import time
from dataclasses import replace

import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import LocalEntryNotFoundError

from tapeback import _models
from tapeback._models import ModelUnavailable, pinned_file
from tests.fake_hub import REVISION, hub, pinned_weights


def test_a_model_is_downloaded_once_at_its_revision(tmp_path, monkeypatch):
    blob, pin = pinned_weights(tmp_path)
    weights = bytes(3 * 2**20)
    blob.write_bytes(weights)
    pin = replace(pin, size=len(weights), sha256=hashlib.sha256(weights).hexdigest())
    calls = hub(monkeypatch, blob, cached=False)
    said: list[str] = []

    assert pinned_file(pin, said.append) == blob

    assert calls == [
        ("org/model-GGUF", "model.gguf", REVISION, True),
        ("org/model-GGUF", "model.gguf", REVISION, False),
    ]
    assert said == ["Downloading the summary model model.gguf (3 MiB), once..."]


def test_a_cached_model_is_not_downloaded_again(tmp_path, monkeypatch):
    blob, pin = pinned_weights(tmp_path)
    calls = hub(monkeypatch, blob, cached=True)
    said: list[str] = []

    assert pinned_file(pin, said.append) == blob

    assert [call[3] for call in calls] == [True]
    assert said == []


@pytest.mark.parametrize("linked", [True, False], ids=["a link to its bytes", "a file"])
def test_a_download_that_fails_its_checksum_is_refused_and_not_kept(tmp_path, monkeypatch, linked):
    """A later start checks the size alone: left in the cache, the file would pass then. The
    Hub's cache keeps a link to the bytes, and where links cannot be made, the file itself."""
    blob, pin = pinned_weights(tmp_path)
    blob.write_bytes(b"weighed")  # the size it should have, other bytes
    snapshot = blob
    if linked:
        snapshot = tmp_path / "model.gguf"
        snapshot.symlink_to(blob)
    hub(monkeypatch, snapshot, cached=False)

    with pytest.raises(ModelUnavailable) as refused:
        pinned_file(pin, lambda _: None)

    assert str(refused.value) == (
        "the summary model from huggingface.co does not match its pinned checksum"
    )
    assert not blob.exists()
    assert not snapshot.is_symlink()


def test_a_cached_model_of_the_wrong_size_is_refused(tmp_path, monkeypatch):
    blob, pin = pinned_weights(tmp_path)
    blob.write_bytes(b"weig")  # an interrupted copy
    hub(monkeypatch, blob, cached=True)

    with pytest.raises(ModelUnavailable) as refused:
        pinned_file(pin, lambda _: None)

    # The cache has links to its files, and to delete a link mends nothing.
    assert str(refused.value) == f"{blob} has 4 bytes, not the 7 pinned; delete it and retry"


def test_a_network_that_swallows_packets_costs_one_request(tmp_path, monkeypatch):
    """A firewall that answers nothing. The Hub's own download made seven attempts, six and a
    half minutes, and so did every note after it."""
    monkeypatch.setattr(_models, "REACH_SECONDS", 0.3)
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    pin = replace(pinned_weights(tmp_path)[1], repo="org/never-cached")
    with socket.create_server(("127.0.0.1", 0)) as silent:
        silent.settimeout(5)
        address = f"http://127.0.0.1:{silent.getsockname()[1]}"
        monkeypatch.setattr(hub_constants, "ENDPOINT", address)
        monkeypatch.setattr(
            hub_constants, "HUGGINGFACE_CO_URL_TEMPLATE", f"{address}/{{repo_id}}/{{filename}}"
        )
        started = time.monotonic()

        with pytest.raises(ModelUnavailable) as refused:
            pinned_file(pin, lambda _: None)

        waited = time.monotonic() - started
        silent.accept()[0].close()
        silent.settimeout(0.2)
        with pytest.raises(TimeoutError):  # nobody knocked a second time
            silent.accept()
    assert str(refused.value) == (
        "the summary model could not be downloaded from huggingface.co (ReadTimeout)"
    )
    assert waited < 3.0


@pytest.mark.parametrize(
    ("full", "why"),
    [
        (OSError(errno.ENOSPC, "No space left", "/home/ann/x"), "No space left"),
        (OSError("a transport of the Hub's own"), "OSError"),
    ],
    ids=["the system says", "nobody says"],
)
def test_a_model_that_cannot_be_downloaded_is_named_with_the_reason(
    tmp_path, monkeypatch, full, why
):
    """The Hub answered, and the disk did not take the file."""
    blob, pin = pinned_weights(tmp_path)
    hub(monkeypatch, blob, cached=False)

    def download(*_args, local_files_only=False, **_kwargs):
        raise LocalEntryNotFoundError("not in the cache") if local_files_only else full

    monkeypatch.setattr(_models, "hf_hub_download", download)

    with pytest.raises(ModelUnavailable) as refused:
        pinned_file(pin, lambda _: None)

    assert str(refused.value) == (
        f"the summary model could not be downloaded from huggingface.co ({why})"
    )
    assert refused.value.__cause__ is full


def test_a_download_does_not_ask_for_an_account(tmp_path, monkeypatch, caplog):
    """The Hub sends this advice with every anonymous download; its other words still show."""
    blob, pin = pinned_weights(tmp_path)
    hub(monkeypatch, blob, cached=False)
    pinned_file(pin, lambda _: None)

    hub_log = logging.getLogger("huggingface_hub.utils._http")
    hub_log.warning(
        "Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN "
        "to enable higher rate limits and faster downloads."
    )
    hub_log.warning("Rate limited. Waiting 3s before retry [Retry 1/5].")

    assert [record.getMessage() for record in caplog.records] == [
        "Rate limited. Waiting 3s before retry [Retry 1/5]."
    ]
