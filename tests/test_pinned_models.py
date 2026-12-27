"""Model files pinned by revision and checksum: the Hub is faked, the files are real."""

import hashlib
from dataclasses import replace

import pytest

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


def test_a_download_that_fails_its_checksum_is_refused(tmp_path, monkeypatch):
    blob, pin = pinned_weights(tmp_path)
    blob.write_bytes(b"weighed")  # the size it should have, other bytes
    hub(monkeypatch, blob, cached=False)

    with pytest.raises(ModelUnavailable, match="does not match its pinned checksum"):
        pinned_file(pin, lambda _: None)


def test_a_cached_model_of_the_wrong_size_is_refused(tmp_path, monkeypatch):
    blob, pin = pinned_weights(tmp_path)
    blob.write_bytes(b"weig")  # an interrupted copy
    hub(monkeypatch, blob, cached=True)

    with pytest.raises(ModelUnavailable, match="has 4 bytes, not the 7 pinned"):
        pinned_file(pin, lambda _: None)
