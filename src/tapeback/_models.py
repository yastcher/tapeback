"""Model files fixed by revision and checksum, kept in the Hugging Face cache (ADR-012)."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError


@dataclass(frozen=True)
class PinnedModel:
    """A file fixed by revision and checksum, so every install works with the same weights."""

    what: str  # as a status line names it: "summary model"
    repo: str
    filename: str
    revision: str
    sha256: str
    size: int


class ModelUnavailable(RuntimeError):
    """A pinned file cannot be used: it is another file than the one pinned."""


def pinned_file(model: PinnedModel, report: Callable[[str], None]) -> Path:
    """The file from the Hugging Face cache, downloaded the first time.

    The checksum is computed once, after the download; a later start checks the size,
    which an interrupted copy gets wrong, without reading gigabytes again.
    """
    try:
        cached = hf_hub_download(
            model.repo, model.filename, revision=model.revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        cached = None
    path = Path(cached) if cached else _download(model, report)
    size = path.stat().st_size
    if size != model.size:
        raise ModelUnavailable(
            f"{path} has {size} bytes, not the {model.size} pinned; delete it and retry."
        )
    return path


def _download(model: PinnedModel, report: Callable[[str], None]) -> Path:
    report(f"Downloading the {model.what} {model.filename} ({model.size / 2**20:.0f} MiB), once...")
    path = Path(hf_hub_download(model.repo, model.filename, revision=model.revision))
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != model.sha256:
        raise ModelUnavailable(f"{path} does not match its pinned checksum; delete it and retry.")
    return path
