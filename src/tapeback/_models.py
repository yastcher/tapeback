"""Model files fixed by revision and checksum, kept in the Hugging Face cache (ADR-012)."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import (
    get_hf_file_metadata,
    hf_hub_download,
    hf_hub_url,
    try_to_load_from_cache,
)
from huggingface_hub.errors import (
    EntryNotFoundError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from tapeback._errors import TapebackError

# How long the Hub may take to answer before a download is given up.
REACH_SECONDS = 10.0


class _NoAccountNeeded(logging.Filter):
    """Drops the Hub's advice to set HF_TOKEN, sent with every anonymous download. The files
    are public, and the line reads as if tapeback needed an account."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "unauthenticated requests" not in record.getMessage()


_NO_ACCOUNT_NEEDED = _NoAccountNeeded()


def expect_no_account() -> None:
    """Call before a download from the Hub, Whisper's included."""
    logging.getLogger("huggingface_hub.utils._http").addFilter(_NO_ACCOUNT_NEEDED)


def lacks(repo: str, filename: str) -> bool:
    """Whether the Hub says that a repository has no such file, or that there is no such
    repository. A Hub that cannot be reached has said nothing, and it is not asked about a file
    that is here already."""
    if isinstance(try_to_load_from_cache(repo, filename), str):
        return False
    try:
        get_hf_file_metadata(hf_hub_url(repo, filename), timeout=REACH_SECONDS)
    except (EntryNotFoundError, RepositoryNotFoundError):
        return True
    except Exception:  # each layer below fails with a class of its own, see _download
        return False
    return False


@dataclass(frozen=True)
class PinnedModel:
    """A file fixed by revision and checksum, so every install works with the same weights."""

    what: str  # as a status line names it: "summary model"
    repo: str
    filename: str
    revision: str
    sha256: str
    size: int


class ModelUnavailable(TapebackError):
    """A model is not in the cache, and cannot be downloaded now."""


class WrongFile(ModelUnavailable):
    """Another file is in its place, and will be there the next time too."""


def not_downloaded(what: str, error: Exception) -> ModelUnavailable:
    """The network, the Hub, its CDN and the disk each fail with a class of their own. The system
    has words for it, without the path that a note would quote."""
    why = error.strerror if isinstance(error, OSError) else None
    return ModelUnavailable(
        f"the {what} could not be downloaded from huggingface.co ({why or type(error).__name__})"
    )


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
        raise WrongFile(
            f"{path} has {size} bytes, not the {model.size} pinned; delete it and retry"
        )
    return path


def _download(model: PinnedModel, report: Callable[[str], None]) -> Path:
    report(f"Downloading the {model.what} {model.filename} ({model.size / 2**20:.0f} MiB), once...")
    expect_no_account()
    url = hf_hub_url(model.repo, model.filename, revision=model.revision)
    try:
        # One question first. Behind a firewall that swallows packets the download itself makes
        # seven attempts, six and a half minutes, and would for every note.
        get_hf_file_metadata(url, timeout=REACH_SECONDS)
        path = Path(hf_hub_download(model.repo, model.filename, revision=model.revision))
    except Exception as exc:
        raise not_downloaded(model.what, exc) from exc
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != model.sha256:
        # A later start checks the size alone, and would take it. The cache holds a link to it.
        for copy in {path, path.resolve()}:
            copy.unlink()
        raise ModelUnavailable(
            f"the {model.what} from huggingface.co does not match its pinned checksum"
        )
    return path
