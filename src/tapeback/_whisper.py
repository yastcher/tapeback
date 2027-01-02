"""faster-whisper: OpenAI's Whisper on ctranslate2, on the CPU or an NVIDIA card (ADR-001)."""

import locale
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from faster_whisper import BatchedInferencePipeline, WhisperModel, download_model
from huggingface_hub.errors import LocalEntryNotFoundError

from tapeback._device import resolve_compute_type, resolve_device
from tapeback._gpu import free_gpu_memory, is_cuda_error, preload_cuda_libs
from tapeback._models import ModelUnavailable, expect_no_account
from tapeback._stt_models import WHISPER_WEIGHTS
from tapeback._timing import ProgressReporter
from tapeback.models import Segment, Word
from tapeback.settings import Settings

# Work around PyAV bug: Cython directive c_string_encoding=ascii cannot handle
# non-ASCII error messages from strerror_r() on non-English locales (e.g. Russian).
# glibc's strerror_r() uses dcgettext() which respects LANGUAGE env var for fallback
# translations. Setting both env var AND C locale is required — env var alone does not
# change the already-initialized C locale after Python startup.
# See: https://github.com/PyAV-Org/PyAV — setup.py c_string_encoding directive.
os.environ["LC_MESSAGES"] = "C"
locale.setlocale(locale.LC_MESSAGES, "C")


DOWNLOADING = "Downloading the speech model {}, once..."

type Info = dict[str, str | float | bool]  # of a channel: its language, its duration in seconds


def _to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


def _in_cache(model: str) -> bool:
    """Whether the whole model is on this machine. The cache gives the folder of a download that
    was cut off as if it were whole, so its weights are looked for, the last file to come."""
    if Path(model).is_dir():
        return True
    try:
        return (Path(download_model(model, local_files_only=True)) / WHISPER_WEIGHTS).exists()
    except LocalEntryNotFoundError:
        return False


def fetch(model: str, report: Callable[[str], None]) -> None:
    """Have the whole model on this machine. Raises ModelUnavailable."""
    if _in_cache(model):
        return
    report(DOWNLOADING.format(model))
    expect_no_account()
    try:
        download_model(model)
    except Exception as exc:
        # The network, the Hub, its CDN and the disk each fail with a class of their own.
        raise _not_downloaded(model, exc) from exc


def _not_downloaded(model: str, error: Exception) -> ModelUnavailable:
    return ModelUnavailable(
        f"the speech model {model} could not be downloaded from huggingface.co "
        f"({type(error).__name__})"
    )


# Parameters tapeback configures that BatchedInferencePipeline silently drops.
# Verified against faster-whisper 1.2.1's own "Unused Arguments" docstring; the
# temperature entry is separate because it is not ignored outright — only the
# first value of the ladder is used, which disables the anti-hallucination retries.
BATCHED_IGNORED_SETTINGS = (
    "no_speech_threshold",
    "condition_on_previous_text",
    "hallucination_silence_threshold",
)


def _batched_warning(settings: Settings) -> str | None:
    """Warn if batching would silently drop anti-hallucination settings.

    Enabling batching quietly reverts several deliberate choices, and the run
    otherwise looks identical — so the user must be told which ones, rather than
    discovering it in a transcript full of repeats.
    """
    dropped = [name for name in BATCHED_IGNORED_SETTINGS if getattr(settings, name) is not None]
    if len(settings.temperature) > 1:
        dropped.append("temperature (only the first value is used)")
    if not dropped:
        return None
    return (
        f"Warning: TAPEBACK_BATCH_SIZE={settings.batch_size} enables batched inference, "
        f"which ignores: {', '.join(dropped)}. "
        "These are anti-hallucination settings; expect more repeats on quiet channels."
    )


class Whisper:
    def __init__(self, settings: Settings) -> None:
        """Load the model, on the CPU when CUDA is not available. The first run downloads it."""
        self._settings = settings
        self._given_up = False
        self.device = resolve_device(
            settings,
            work="transcription",
            vram_floor_mib=settings.min_free_vram_mib,
            report=_to_stderr,
        )
        if self.device == "cuda":
            # Make ctranslate2 (CUDA 12) find cuBLAS/cuDNN on CUDA 13 systems.
            preload_cuda_libs()
        self._compute_type = resolve_compute_type(settings.compute_type, self.device)
        self._model = self._load_model(self.device, self._compute_type)
        self._batched = self._wrap_batched(self._model)
        if self._batched is not None:
            warning = _batched_warning(settings)
            if warning is not None:
                print(warning, file=sys.stderr)

    def describe(self) -> str:
        """Human-readable record of where the model actually landed.

        Until now the only device-related output was a warning on CPU fallback,
        which scrolls past between other status lines — so a run that silently
        dropped to CPU (roughly an order of magnitude slower) looked exactly like
        a healthy one. Reporting the resolved device positively makes that
        distinguishable without reproducing the run.
        """
        batched = f", batch_size={self._settings.batch_size}" if self._batched else ""
        return f"Whisper: {self._settings.stt_model} on {self.device}/{self._compute_type}{batched}"

    def _wrap_batched(self, model: WhisperModel) -> BatchedInferencePipeline | None:
        """Wrap the model for batched inference when batch_size > 0 (faster on GPU)."""
        if self._settings.batch_size > 0:
            return BatchedInferencePipeline(model=model)
        return None

    def _new_model(self, device: str, compute_type: str) -> WhisperModel:
        """Instantiate WhisperModel, preferring the local cache.

        faster-whisper otherwise queries HuggingFace for model metadata on every
        start, adding latency and hanging when offline.
        """
        name = self._settings.stt_model
        cached = _in_cache(name)
        if not cached:
            _to_stderr(DOWNLOADING.format(name))
            expect_no_account()
        try:
            return WhisperModel(
                name, device=device, compute_type=compute_type, local_files_only=cached
            )
        except LocalEntryNotFoundError as exc:
            raise _not_downloaded(name, exc) from exc

    def _release_gpu_model(self) -> None:
        """Drop every reference to the GPU model, then ask for the memory back.

        Order matters. Assigning the replacement over `self._model` would keep the
        failed GPU model alive for as long as the new one takes to build, and after an
        out-of-memory failure there is by definition no room for both. Observed without
        this: free VRAM went 3674 MiB -> 95 MiB and stayed there, so the diarizer's own
        VRAM check then sent it to CPU as well — one failure degraded the whole run.
        """
        self._model = None
        self._batched = None
        free_gpu_memory()

    def _load_model(self, device: str, compute_type: str) -> WhisperModel:
        """Load WhisperModel, falling back to CPU on CUDA errors."""
        try:
            return self._new_model(device, compute_type)
        except RuntimeError as exc:
            if device != "cuda" or not is_cuda_error(exc):
                raise
            message = str(exc)
            # The exception's traceback holds the frame the failed model was built in,
            # which keeps its allocation reachable. Break that before retrying, or the
            # CPU model is constructed while the dead GPU one still occupies VRAM.
            exc.__traceback__ = None
            free_gpu_memory()
            print(
                f"Warning: CUDA not available at load time, falling back to CPU: {message}",
                file=sys.stderr,
            )
            self.device = "cpu"
            self._compute_type = "int8"
            return self._new_model("cpu", "int8")

    def _fallback_to_cpu(self, exc: Exception) -> None:
        """Recreate model on CPU after a CUDA runtime failure.

        The real error is printed (not just "CUDA runtime error") so the user can
        tell an out-of-memory failure from a cuDNN/driver problem.
        """
        print(
            f"Warning: CUDA runtime error, falling back to CPU: {exc}",
            file=sys.stderr,
        )
        exc.__traceback__ = None
        self._release_gpu_model()
        self.device = "cpu"
        self._compute_type = "int8"
        self._model = self._new_model("cpu", "int8")
        self._batched = self._wrap_batched(self._model)

    def give_up(self) -> None:
        """No more phrases: another thread says that nobody waits for them."""
        self._given_up = True

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str,
        on_status: Callable[[str], None],
        language_override: str | None = None,
    ) -> tuple[list[Segment], Info]:
        """The words of one channel, and what is known of it: language, duration, and whether it is
        only a part.

        Ctrl+C is not raised again: what was heard by then is returned, since transcription can run
        for hours. A later one still stops the process.
        """
        segments: list[Segment] = []
        info: Info = {}
        try:
            for said in self.hear(
                audio_path, stage=stage, on_status=on_status, language_override=language_override
            ):
                if isinstance(said, Segment):
                    segments.append(said)
                else:
                    segments, info = [], said
        except KeyboardInterrupt:
            on_status(
                f"Interrupted during '{stage}' — keeping the {len(segments)} "
                "segments decoded so far."
            )
            return segments, info | {"partial": True, "interrupted": True}
        return segments, info | {"partial": False}

    def hear(
        self,
        audio_path: Path,
        *,
        stage: str,
        on_status: Callable[[str], None],
        language_override: str | None = None,
    ) -> Iterator[Info | Segment]:
        """What the model says of one channel, its language and duration, and then its segments,
        each as soon as it is decoded. All of it comes once more when CUDA fails, in the first
        call or half-way, and the CPU begins from the start."""
        # "auto" → None lets faster-whisper auto-detect language. An override wins over
        # "auto" but never over an explicitly configured language.
        configured = self._settings.language
        language = configured if configured != "auto" else language_override or None
        try:
            yield from self._decode(audio_path, language, stage, on_status)
        except RuntimeError as exc:
            if self.device != "cuda" or not is_cuda_error(exc):
                raise
            self._fallback_to_cpu(exc)
            yield from self._decode(audio_path, language, stage, on_status)

    def _decode(
        self, audio_path: Path, language: str | None, stage: str, on_status: Callable[[str], None]
    ) -> Iterator[Info | Segment]:
        segments, info = self._invoke_transcribe(audio_path, language)
        yield {
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
        }
        # faster-whisper's own log_progress writes a bar straight to the terminal, past on_status,
        # and would never reach the tray's log.
        progress = ProgressReporter(stage, info.duration, on_status)
        for segment in segments:
            if self._given_up:
                return
            progress.update(segment.end)
            words = [
                Word(start=w.start, end=w.end, word=w.word, probability=w.probability)
                for w in segment.words or ()
            ]
            yield Segment(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                words=words or None,
            )

    def _invoke_transcribe(self, audio_path: Path, language: str | None) -> tuple[Any, Any]:
        """Single point that calls into faster-whisper with the configured args.

        Uses the batched pipeline when batch_size > 0, otherwise the plain model.
        """
        kwargs: dict[str, Any] = {
            "language": language,
            "beam_size": self._settings.beam_size,
            "temperature": self._settings.temperature,
            "vad_filter": self._settings.vad_filter,
            "chunk_length": self._settings.chunk_length,
            "word_timestamps": True,
            "condition_on_previous_text": self._settings.condition_on_previous_text,
            "no_speech_threshold": self._settings.no_speech_threshold,
            "multilingual": self._settings.multilingual,
            "language_detection_segments": self._settings.language_detection_segments,
            "hallucination_silence_threshold": self._settings.hallucination_silence_threshold,
        }
        # Only pass hotwords when set: faster-whisper tokenises the string into a
        # decoder bias, and an empty one would still cost that work per window.
        if self._settings.hotwords:
            kwargs["hotwords"] = self._settings.hotwords
        if self._batched is not None:
            kwargs["batch_size"] = self._settings.batch_size
            return self._batched.transcribe(str(audio_path), **kwargs)
        if self._model is None:
            # Only reachable if a CPU fallback itself failed after the GPU model was
            # released. Say so plainly rather than raising AttributeError on None.
            raise RuntimeError("No Whisper model is loaded — the CPU fallback failed")
        return self._model.transcribe(str(audio_path), **kwargs)
