"""The Hugging Face Hub, faked at hf_hub_download, the network boundary."""

import hashlib
from pathlib import Path

from huggingface_hub.errors import LocalEntryNotFoundError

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


def hub(monkeypatch, blob: Path, *, cached: bool) -> list[tuple]:
    """Serve `blob`, from the cache or by a download. Returns the calls hf_hub_download gets:
    (repo, filename, revision, from the cache only)."""
    calls: list[tuple[str, str, str, bool]] = []

    def download(repo: str, filename: str, *, revision: str, local_files_only: bool = False):
        calls.append((repo, filename, revision, local_files_only))
        if local_files_only and not cached:
            raise LocalEntryNotFoundError("not in the cache")
        return str(blob)

    monkeypatch.setattr(_models, "hf_hub_download", download)
    return calls
