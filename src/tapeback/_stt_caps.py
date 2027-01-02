"""Remote STT model capabilities — behaviour derived from backend + model id.

Local transcription always allows local diarization afterward. Remote backends declare
what their models provide (timestamps, remote speaker labels, duration caps, …).
Today only the OpenAI backend is implemented; its model ids drive the matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._stt_models import ENGINE_MODELS

# OpenAI Audio model ids (TAPEBACK_STT_BACKEND=openai).
OPENAI_MODEL_WHISPER_1 = "whisper-1"
OPENAI_MODEL_GPT_TRANSCRIBE = "gpt-transcribe"
OPENAI_MODEL_GPT_DIARIZE = "gpt-4o-transcribe-diarize"
OPENAI_LEGACY_STT_MODELS = frozenset({OPENAI_MODEL_WHISPER_1, OPENAI_MODEL_GPT_DIARIZE})
_OPENAI_LEGACY_SHUTDOWN = "2027-02-26"

_OPENAI_SUPPORTED_MODELS = (
    OPENAI_MODEL_WHISPER_1,
    OPENAI_MODEL_GPT_TRANSCRIBE,
    OPENAI_MODEL_GPT_DIARIZE,
)


NO_CLOUD_PACKAGE = (
    "transcription in the cloud needs its package: tapeback-llm, or tapeback[stt] with pip or uv"
)

# What a model is given, and so what its text rests on: the sound of a channel, over whose silence
# Whisper makes words up; the speech a detector found there, and nothing else; or uploads, whose
# text has no times inside them.
type Given = Literal["sound", "speech", "uploads"]


class OpenAITranscriptionError(TapebackError):
    """A safe public message, without the SDK response or its exception chain."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LegacyOpenAIModelUnavailable(OpenAITranscriptionError):
    """OpenAI no longer offers the legacy model the user pinned."""

    def __init__(self, model: str) -> None:
        super().__init__(
            f"OpenAI STT model {model!r} is unavailable. "
            "Set TAPEBACK_STT_MODEL=gpt-transcribe for cloud text. "
            "For word timings and local diarization, set TAPEBACK_STT_BACKEND=local "
            "and remove the cloud TAPEBACK_STT_MODEL override."
        )


def openai_stt_deprecation_notice(model: str) -> str | None:
    if model not in OPENAI_LEGACY_STT_MODELS:
        return None
    return (
        f"Warning: OpenAI STT model {model!r} is scheduled to shut down on "
        f"{_OPENAI_LEGACY_SHUTDOWN}."
    )


@dataclass(frozen=True, slots=True)
class RemoteSttCapabilities:
    """What a remote STT model can do for tapeback's pipeline."""

    # Word/segment timings (pause splits, assign_speakers overlap).
    word_timestamps: bool
    # Backend returns speaker-labeled segments.
    remote_diarize: bool
    # Max seconds per upload the API accepts (None = size limit only).
    max_upload_seconds: float | None

    @property
    def allows_local_diarize(self) -> bool:
        """Whether local diarization should run after this model.

        Remote diarize already labels speakers. Text-only models lack timings, so
        laying its turns over one blob per chunk is not useful — skip it.
        """
        if self.remote_diarize:
            return False
        return self.word_timestamps


def openai_capabilities_for(model: str) -> RemoteSttCapabilities:
    """Derive capabilities from an OpenAI Audio Transcriptions model id.

    Only the model ids documented in the README are accepted, matched exactly: the id
    goes to OpenAI as written, so `Whisper-1` must fail here rather than pass and be
    sent on. Anything else raises ValueError listing the supported ids.
    """
    name = model.strip()
    if name == OPENAI_MODEL_WHISPER_1:
        return RemoteSttCapabilities(
            word_timestamps=True,
            remote_diarize=False,
            max_upload_seconds=None,
        )
    if name == OPENAI_MODEL_GPT_DIARIZE:
        return RemoteSttCapabilities(
            word_timestamps=False,
            remote_diarize=True,
            max_upload_seconds=const.OPENAI_DIARIZE_MAX_UPLOAD_SECONDS,
        )
    if name == OPENAI_MODEL_GPT_TRANSCRIBE:
        return RemoteSttCapabilities(
            word_timestamps=False,
            remote_diarize=False,
            max_upload_seconds=const.OPENAI_GPT_TRANSCRIBE_MAX_UPLOAD_SECONDS,
        )
    supported = ", ".join(_OPENAI_SUPPORTED_MODELS)
    raise ValueError(f"Unsupported OpenAI STT model {model!r}. Supported: {supported}")


def labels_speakers(stt_backend: str, stt_model: str) -> bool:
    """Whether the STT model tells the speakers apart itself. Its labels start anew in every
    upload: the A of one and the A of the next may be two people."""
    return stt_backend == "openai" and openai_capabilities_for(stt_model).remote_diarize


def given_to(stt_backend: str, stt_model: str) -> Given:
    if stt_backend == "openai" and stt_model == OPENAI_MODEL_GPT_TRANSCRIBE:
        return "uploads"
    return "speech" if stt_model in ENGINE_MODELS else "sound"


def allows_local_diarize(stt_backend: str, stt_model: str) -> bool:
    """Whether the pipeline should attempt local diarization after transcription."""
    if stt_backend == "local":
        return True
    if stt_backend == "openai":
        return openai_capabilities_for(stt_model).allows_local_diarize
    # Unknown remote backend: do not assume local diarize is useful.
    return False


def speakers_elsewhere(stt_backend: str, stt_model: str) -> str | None:
    """Why local diarization does not run with this model, for a person to read; None if it does."""
    if allows_local_diarize(stt_backend, stt_model):
        return None
    if labels_speakers(stt_backend, stt_model):
        return f"speakers come from the STT model {stt_model}"
    return f"the STT model {stt_model} gives no timings to tell speakers apart"
