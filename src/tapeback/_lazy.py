"""Lazy loaders for heavy ML dependencies, and what can be asked about them without loading.

Loading `tapeback.transcriber` drags in `faster_whisper` and `torch`
(~10 seconds cold-start). Keep the import inside the call so that
`tapeback --help` and `tapeback status` stay fast. Remote STT backends
(see ``remote_stt``) only need their vendor SDK, so they stay on a
separate branch.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Protocol

from tapeback.models import Segment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tapeback.settings import Settings


class TranscriberLike(Protocol):
    """Shared surface used by pipeline / live for local and remote STT backends."""

    def describe(self) -> str: ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str = "transcribe",
        on_status: Callable[[str], None] = ...,
        language_override: str | None = None,
    ) -> tuple[list[Segment], dict[str, str | float | bool]]: ...

    def transcribe_stereo(
        self,
        mic_16k: Path,
        monitor_16k: Path,
        *,
        on_status: Callable[[str], None] = ...,
    ) -> tuple[list[Segment], list[Segment], dict[str, str | float | bool]]: ...


def load_transcriber(settings: Settings) -> TranscriberLike:
    """Import and instantiate the configured STT backend on demand."""
    if settings.stt_backend != "local":
        from tapeback.remote_stt import load_remote_transcriber  # noqa: PLC0415

        return load_remote_transcriber(settings)

    from tapeback.transcriber import Transcriber  # noqa: PLC0415 — 10s ML import, must stay lazy

    return Transcriber(settings)


def engine_lacks(settings: Settings) -> str | None:
    """What the chosen diarizer needs and does not have, for a person to read; None when it can
    run. Nemotron comes with tapeback and needs nothing."""
    if settings.diarize_engine == "nemotron":
        return None
    if not settings.hf_token.get_secret_value():
        return "pyannote needs a Hugging Face token in TAPEBACK_HF_TOKEN"
    if not _pyannote_installed():
        return "pyannote needs its package: tapeback-diarize, or tapeback[diarize] with pip or uv"
    return None


def _pyannote_installed() -> bool:
    """Asked without importing it: the import loads torch, hundreds of megabytes."""
    try:
        return find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:  # no `pyannote` package at all
        return False
