"""Chunk planning, resume, and sequential/parallel upload for OpenAI STT."""

from __future__ import annotations

import contextlib
import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tapeback import _resume
from tapeback._stt_media import _ChunkPlan, _slice_wav, _UploadJob
from tapeback._stt_openai_fmt import _detected_language_hint
from tapeback.models import Segment

if TYPE_CHECKING:
    from tapeback._stt_openai import OpenAITranscriber

# Internal info key: raw API speaker ids in first-seen order across diarize chunks.
SPEAKER_ORDER_KEY = "remote_speaker_order"


def threadsafe_status(
    on_status: Callable[[str], None], lock: threading.Lock, over: threading.Event
) -> Callable[[str], None]:
    """Wrap a status sink so concurrent chunk uploads do not interleave prints, and say nothing
    of a request still on its way once it is over."""

    def _report(message: str) -> None:
        with lock:
            if not over.is_set():
                on_status(message)

    return _report


def build_chunk_jobs(audio_path: Path, tmp_dir: Path, plan: _ChunkPlan) -> list[_UploadJob]:
    n_chunks = int(plan.duration // plan.chunk_limit) + (
        1 if plan.duration % plan.chunk_limit else 0
    )
    jobs: list[_UploadJob] = []
    for i in range(n_chunks):
        start = i * plan.chunk_limit
        piece_dur = min(plan.chunk_limit, plan.duration - start)
        if piece_dur <= 0:
            break
        slice_path = tmp_dir / f"slice_{i}.wav"
        mp3_path = tmp_dir / f"slice_{i}.mp3"
        _slice_wav(audio_path, slice_path, start, piece_dur, timeout=plan.ffmpeg_timeout)
        jobs.append(
            _UploadJob(
                wav_path=slice_path,
                mp3_path=mp3_path,
                time_offset=start,
                duration=piece_dur,
                language=plan.language,
                stage=plan.stage,
                chunk_label=f"{i + 1}/{n_chunks}",
                chunk_index=i,
                source_audio=audio_path,
            )
        )
    return jobs


def load_chunk(
    tx: OpenAITranscriber,
    job: _UploadJob,
    on_status: Callable[[str], None],
) -> tuple[list[Segment], dict[str, Any]] | None:
    key = tx._chunk_key(job)
    if key is None:
        return None
    cached = _resume.load(key, _resume.resume_dir(tx._settings))
    if cached is None:
        return None
    label = f" chunk {job.chunk_label}" if job.chunk_label else ""
    on_status(f"OpenAI STT ({tx._model}): reusing {job.stage}{label} from an earlier run.")
    return cached


def store_chunk(
    tx: OpenAITranscriber,
    job: _UploadJob,
    segments: list[Segment],
    info: dict[str, Any],
) -> None:
    key = tx._chunk_key(job)
    if key is None or info.get("partial") or not segments:
        return
    _resume.store(key, _resume.resume_dir(tx._settings), segments, info)


def apply_speaker_order(speaker_order: list[str], info: dict[str, Any]) -> None:
    raw = info.get(SPEAKER_ORDER_KEY)
    if not isinstance(raw, list):
        return
    speaker_order.clear()
    speaker_order.extend(str(item) for item in raw)


def upload_or_resume(
    tx: OpenAITranscriber,
    job: _UploadJob,
    on_status: Callable[[str], None],
) -> tuple[list[Segment], dict[str, Any]]:
    cached = load_chunk(tx, job, on_status)
    if cached is not None:
        return cached
    piece_segs, piece_info = tx._transcribe_one_upload(job, on_status)
    store_chunk(tx, job, piece_segs, piece_info)
    return piece_segs, piece_info


def transcribe_chunks_sequential(
    tx: OpenAITranscriber,
    jobs: list[_UploadJob],
    *,
    duration: float,
    on_status: Callable[[str], None],
) -> tuple[list[Segment], dict[str, Any]]:
    """Upload slices one-by-one, sharing speaker-label order across chunks."""
    if not jobs:
        return [], {
            "language": "unknown",
            "language_probability": 0.0,
            "duration": duration,
            "partial": False,
        }
    on_status(
        f"OpenAI STT ({tx._model}): uploading {len(jobs)} chunk(s) sequentially (remote diarize)..."
    )
    speaker_order: list[str] = []
    segments: list[Segment] = []
    info: dict[str, Any] = {
        "language": jobs[0].language or "unknown",
        "language_probability": 1.0,
        "duration": duration,
        "partial": False,
    }
    language = jobs[0].language
    cut = False
    try:
        for job in jobs:
            if language is not None and job.language is None:
                job = job._replace(language=language)
            cached = load_chunk(tx, job, on_status)
            if cached is not None:
                piece_segs, piece_info = cached
                apply_speaker_order(speaker_order, piece_info)
            else:
                piece_segs, piece_info = tx._transcribe_one_upload(
                    job, on_status, speaker_order=speaker_order
                )
                piece_info = dict(piece_info)
                piece_info[SPEAKER_ORDER_KEY] = list(speaker_order)
                store_chunk(tx, job, piece_segs, piece_info)
            segments.extend(piece_segs)
            info = piece_info
            if language is None:
                language = _detected_language_hint(piece_info)
    except KeyboardInterrupt:
        cut = True
    return segments, _of_all(info, duration, cut=cut)


def transcribe_chunks_parallel(
    tx: OpenAITranscriber,
    jobs: list[_UploadJob],
    *,
    duration: float,
    on_status: Callable[[str], None],
) -> tuple[list[Segment], dict[str, Any]]:
    if not jobs:
        return [], {
            "language": "unknown",
            "language_probability": 0.0,
            "duration": duration,
            "partial": False,
        }

    leading: list[tuple[float, list[Segment], dict[str, Any]]] = []
    remaining = jobs
    if jobs[0].language is None and len(jobs) > 1:
        on_status(f"OpenAI STT ({tx._model}): detecting language on chunk 1/{len(jobs)}...")
        first_segs, first_info = upload_or_resume(tx, jobs[0], on_status)
        language = _detected_language_hint(first_info)
        leading.append((jobs[0].time_offset, first_segs, first_info))
        remaining = [job._replace(language=language) for job in jobs[1:]]

    if not remaining:
        info = dict(leading[0][2])
        info["duration"] = duration
        return list(leading[0][1]), info

    workers = min(tx._settings.stt_concurrency, len(remaining))
    on_status(
        f"OpenAI STT ({tx._model}): uploading {len(remaining)} chunk(s) "
        f"(up to {workers} in parallel)..."
    )
    report = threadsafe_status(on_status, threading.Lock(), tx.given_up)
    results: list[tuple[float, list[Segment], dict[str, Any]]] = list(leading)
    cut = False
    try:
        for job, piece_segs, piece_info in _as_they_come(tx, remaining, workers, report):
            results.append((job.time_offset, piece_segs, piece_info))
    except KeyboardInterrupt:
        cut = True

    results.sort(key=lambda item: item[0])
    segments: list[Segment] = []
    for _offset, piece_segs, _piece_info in results:
        segments.extend(piece_segs)
    return segments, _of_all(results[-1][2] if results else {}, duration, cut=cut)


def _of_all(piece: dict[str, Any], duration: float, *, cut: bool) -> dict[str, Any]:
    """What is known of the channel, by its last piece that came back."""
    unknown = {"language": "unknown", "language_probability": 0.0}
    return unknown | piece | {"duration": duration, "partial": cut, "interrupted": cut}


def _as_they_come(
    tx: OpenAITranscriber, jobs: list[_UploadJob], workers: int, report: Callable[[str], None]
) -> Iterator[tuple[_UploadJob, list[Segment], dict[str, Any]]]:
    """The pieces in the order they come back. Nothing ends a request on its way, and a pool's
    threads would hold the process until its answer: these do not."""
    waiting = deque(jobs)
    back: queue.SimpleQueue[Any] = queue.SimpleQueue()

    def upload() -> None:
        with contextlib.suppress(IndexError):  # none is left
            while not tx.given_up.is_set():
                job = waiting.popleft()
                try:
                    back.put((job, *upload_or_resume(tx, job, report)))
                except Exception as error:
                    back.put(error)

    for _ in range(workers):
        threading.Thread(target=upload, name="stt-upload", daemon=True).start()
    try:
        for _ in jobs:
            piece = back.get()
            if isinstance(piece, Exception):
                raise piece
            yield piece
    except BaseException:  # a piece that failed, or Ctrl+C
        tx.give_up()
        raise
