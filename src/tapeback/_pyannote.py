"""pyannote's pipeline: who speaks when, for more people on one side than Nemotron tells apart.

An option (ADR-023): `TAPEBACK_DIARIZE_ENGINE=pyannote`, with the `diarize` extra installed
and a Hugging Face token whose account accepted the model's terms. diarizer.py imports this
module only when it is chosen.
"""

import os
import sys
import wave
from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from tapeback import const
from tapeback._device import resolve_device
from tapeback._gpu import is_cuda_error
from tapeback._timing import ProgressReporter
from tapeback.models import Diarization, DiarizationSegment
from tapeback.settings import Settings
from tapeback.speaker_merge import guessed_share, merge_speakers_by_voice

# pyannote segmentation + embedding models need ~1-1.5 GB VRAM during inference
DIARIZATION_VRAM_MIN_MIB = 1500
# The first pyannote.audio whose output carries the speakers' embeddings unasked.
PYANNOTE_OUTPUT_WITH_EMBEDDINGS = 4
# pyannote's embeddings: one row per speaker, one column per dimension.
EMBEDDING_MATRIX_NDIM = 2

# pyannote posts statistics of its use, the length of every recording among them, unless told not
# to before it is imported (ADR-010).
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")


def diarize(settings: Settings, audio_path: Path, on_status: Callable[[str], None]) -> Diarization:
    """The speakers of a recording, pyannote's clusters made people by voice (ADR-020)."""
    found = Diarizer(settings, on_status).diarize(audio_path)
    return replace(found, segments=merge_speakers_by_voice(found), unsure=guessed_share(found))


def _to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


def _wav_seconds(path: Path) -> float:
    """The recording's length, for progress lines; 0, and so no lines, if unreadable."""
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (OSError, EOFError, wave.Error):
        return 0.0


class _Progress:
    """pyannote's progress hook, reported as each step's position in the recording.

    pyannote counts batches per step (segmentation, then embeddings), and a batch is a
    stretch of the recording, so completed/total reads as how far into it the step
    is. Lines go through the stage's status callback, throttled as Whisper's are.
    """

    def __init__(self, duration: float, report: Callable[[str], None]) -> None:
        self._duration = duration
        self._report = report
        self._steps: dict[str, ProgressReporter] = {}

    def __call__(
        self,
        step: str,
        _artifact: object = None,
        *,
        file: object = None,
        total: int | None = None,
        completed: int | None = None,
    ) -> None:
        if not total or completed is None:
            return
        if step not in self._steps:
            self._steps[step] = ProgressReporter(f"diarize {step}", self._duration, self._report)
        self._steps[step].update(completed / total * self._duration)


def _unwrap_diarization(result: Any) -> tuple[Any, Any]:
    """The Annotation in pyannote's output, and its speakers' embeddings if it has them.

    pyannote 4.x returns DiarizeOutput (.speaker_diarization, .speaker_embeddings); 3.x,
    asked for embeddings, an (Annotation, embeddings) pair; a bare Annotation has none.
    """
    if isinstance(result, tuple):
        return result
    if hasattr(result, "itertracks"):
        return result, None
    return result.speaker_diarization, result.speaker_embeddings


def _asks_for_embeddings() -> bool:
    """pyannote 3.x returns embeddings only when asked; 4.x always does, and warns about
    the argument."""
    return int(version("pyannote.audio").split(".")[0]) < PYANNOTE_OUTPUT_WITH_EMBEDDINGS


class Diarizer:
    def __init__(self, settings: Settings, on_status: Callable[[str], None] = _to_stderr) -> None:
        """Initialize pyannote pipeline on the device `resolve_device` picks: the CPU
        when the GPU is thermally clamped or short of VRAM, as for Whisper.

        Raises RuntimeError if hf_token is empty.
        """
        hf_token = settings.hf_token.get_secret_value()
        if not hf_token:
            raise RuntimeError(
                "HuggingFace token required for diarization. "
                "Set TAPEBACK_HF_TOKEN in your .env file."
            )

        from pyannote.audio import Pipeline

        self._settings = settings
        self._report = on_status
        pipeline = Pipeline.from_pretrained(
            const.PYANNOTE_MODEL,
            token=hf_token,
        )
        if pipeline is None:
            raise RuntimeError("Failed to load pyannote diarization pipeline")
        self._pipeline = pipeline
        self._run_kwargs = {"return_embeddings": True} if _asks_for_embeddings() else {}

        if settings.clustering_threshold is not None:
            params = self._pipeline.parameters(instantiated=True)
            params["clustering"]["threshold"] = settings.clustering_threshold
            self._pipeline.instantiate(params)

        device = resolve_device(
            settings,
            work="diarization",
            vram_floor_mib=DIARIZATION_VRAM_MIN_MIB,
            report=on_status,
        )
        if device == "cuda":
            try:
                import torch

                self._pipeline.to(torch.device("cuda"))
            except RuntimeError:
                on_status("Warning: CUDA not available for diarization, using CPU")
                device = "cpu"
        on_status(f"Diarization: {const.PYANNOTE_MODEL} on {device}")

    def _run_pipeline(self, audio_path: Path) -> Any:
        """Run pyannote pipeline with optional max_speakers, reporting progress."""
        progress = _Progress(_wav_seconds(audio_path), self._report)
        if self._settings.max_speakers is not None:
            return self._pipeline(
                audio_path,
                max_speakers=self._settings.max_speakers,
                hook=progress,
                **self._run_kwargs,
            )
        return self._pipeline(audio_path, hook=progress, **self._run_kwargs)

    def diarize(self, audio_path: Path) -> Diarization:
        """Run diarization on audio file: the speakers' turns, and their voices.

        Falls back to CPU if CUDA runs out of memory during inference.
        """
        try:
            diarization = self._run_pipeline(audio_path)
        except RuntimeError as exc:
            if not is_cuda_error(exc):
                raise
            self._report(
                f"Warning: CUDA out of memory during diarization, falling back to CPU: {exc}"
            )
            self._fallback_to_cpu()
            diarization = self._run_pipeline(audio_path)

        annotation, embeddings = _unwrap_diarization(diarization)

        segments: list[DiarizationSegment] = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(
                DiarizationSegment(
                    speaker=speaker,
                    start=turn.start,
                    end=turn.end,
                )
            )

        return Diarization(segments, self._voices(annotation, embeddings), "pyannote")

    def _voices(self, annotation: Any, embeddings: Any) -> dict[str, tuple[float, ...]]:
        """Each speaker's embedding, in the order pyannote lists its speakers; an all-zero
        row, pyannote's stand-in for a speaker it has no centroid for, is left out."""
        if embeddings is None:
            return {}
        labels = list(annotation.labels())
        rows = np.asarray(embeddings, dtype=float)
        if rows.ndim != EMBEDDING_MATRIX_NDIM or len(rows) != len(labels):
            self._report(
                f"Warning: pyannote gave {len(rows)} voice embeddings for {len(labels)} "
                "speakers; speakers are not merged by voice."
            )
            return {}
        return {
            label: tuple(row.tolist()) for label, row in zip(labels, rows, strict=True) if row.any()
        }

    def _fallback_to_cpu(self) -> None:
        """Move pipeline to CPU and free CUDA memory."""
        import torch

        self._pipeline.to(torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
