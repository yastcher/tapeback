"""The transcription backend, loaded on demand, and what can be asked about heavy packages
without loading them: `tapeback --help` and `tapeback status` must stay fast."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Protocol

from tapeback._stt_caps import NO_CLOUD_PACKAGE
from tapeback._stt_models import no_whisper_in, whisper_not_here
from tapeback.models import Segment
from tapeback.settings import env_name
from tapeback.transcriber import Transcriber

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tapeback.settings import Settings


# Left in a user's .env from before Nemotron, they would seem to be obeyed.
PYANNOTE_SETTINGS = frozenset({"clustering_threshold", "max_speakers"})


class TranscriberLike(Protocol):
    """Shared surface used by pipeline / live for local and remote STT backends."""

    def describe(self) -> str: ...

    def give_up(self) -> None: ...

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
    """The configured STT backend. A remote one imports its vendor's SDK."""
    if settings.stt_backend != "local":
        from tapeback.remote_stt import load_remote_transcriber  # noqa: PLC0415

        return load_remote_transcriber(settings)
    return Transcriber(settings)


def speech_model_lacks(settings: Settings, *, ask_the_hub: bool = True) -> str | None:
    """Why no transcript can come of the speech model set, for a person to read, as far as the disk
    and the Hub say. The Hub may take seconds to answer."""
    if settings.stt_backend != "local":
        return None if find_spec("openai") else NO_CLOUD_PACKAGE
    return (no_whisper_in if ask_the_hub else whisper_not_here)(settings.stt_model)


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


def engine_ignores(settings: Settings) -> str | None:
    """The settings of pyannote that are set and do nothing, for a person to read."""
    ignored = sorted(settings.model_fields_set & PYANNOTE_SETTINGS)
    if settings.diarize_engine == "pyannote" or not ignored:
        return None
    return "Nemotron-3-Diarization does not take pyannote's settings: " + ", ".join(
        map(env_name, ignored)
    )


def _pyannote_installed() -> bool:
    """Asked without importing it: the import loads torch, hundreds of megabytes."""
    try:
        return find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:  # no `pyannote` package at all
        return False
