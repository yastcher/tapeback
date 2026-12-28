"""The Hugging Face Hub, faked at the two calls that reach it."""

import hashlib
from pathlib import Path

import httpx
from huggingface_hub import constants, hf_hub_url
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from tapeback import _models
from tapeback._models import PinnedModel

REVISION = "0123456789abcdef0123456789abcdef01234567"


def pinned_weights(tmp_path: Path) -> tuple[Path, PinnedModel]:
    """A seven-byte stand-in for a model file, and its pin."""
    blob = tmp_path / "hub" / "model.gguf"
    blob.parent.mkdir()
    blob.write_bytes(b"weights")
    pin = PinnedModel(
        what="summary model",
        repo="org/model-GGUF",
        filename="model.gguf",
        revision=REVISION,
        sha256=hashlib.sha256(b"weights").hexdigest(),
        size=7,
    )
    return blob, pin


def whisper_in_cache(monkeypatch, cache: Path, *files: str) -> None:
    """Whisper tiny in the Hub's cache, or what a download that was cut off left of it."""
    model = cache / "models--Systran--faster-whisper-tiny"
    snapshot = model / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    for file in files:
        (snapshot / file).touch()
    (model / "refs").mkdir()
    (model / "refs" / "main").write_text(REVISION)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))


def no_such_file() -> RemoteEntryNotFoundError:
    """The Hub's answer about a repository that has no file of that name."""
    asked = httpx.Request("HEAD", "https://huggingface.co")
    return RemoteEntryNotFoundError("404", response=httpx.Response(404, request=asked))


def hub(monkeypatch, blob: Path, *, cached: bool, down: Exception | None = None) -> list[tuple]:
    """Serve `blob`, from the cache or by a download. With `down` the Hub does not answer, and
    a download would try for minutes. Returns the calls hf_hub_download gets: (repo, filename,
    revision, from the cache only)."""
    calls: list[tuple[str, str, str, bool]] = []
    asked: list[str] = []

    def metadata(url: str, *, timeout: float):
        assert timeout == 10.0
        asked.append(url)
        if down is not None:
            raise down

    def download(repo: str, filename: str, *, revision: str, local_files_only: bool = False):
        calls.append((repo, filename, revision, local_files_only))
        if local_files_only and not cached:
            raise LocalEntryNotFoundError("not in the cache")
        # A download is begun only after the Hub answered about the same file.
        assert local_files_only or asked[-1:] == [hf_hub_url(repo, filename, revision=revision)]
        return str(blob)

    monkeypatch.setattr(_models, "get_hf_file_metadata", metadata)
    monkeypatch.setattr(_models, "hf_hub_download", download)
    return calls
