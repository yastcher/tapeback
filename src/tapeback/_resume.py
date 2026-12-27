"""Reuse completed transcription work so a re-run does not start from zero.

Local Whisper caches a **whole channel** (see below). Remote OpenAI STT also
caches **per upload chunk** via ``chunk_resume_key`` so a timeout mid-meeting
does not discard slices that already succeeded.

**Local granularity is a whole channel, deliberately.** Resuming part-way through
one Whisper pass would mean handing faster-whisper the remaining span via
`clip_timestamps`, and its own documentation says "vad_filter will be ignored if
clip_timestamps is used". VAD is load bearing here — it is half of why
hallucinations on silence went away — so trading it for a faster resume is a bad
deal. That leaves the honest limitation for local: an interrupt during the first
channel has nothing to reuse, while one during the second saves the first.

A cached entry is only valid for the exact audio and the exact settings that
produced it, so the key covers both. Anything that changes what the model outputs
invalidates it.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from tapeback.models import Segment, Word
from tapeback.settings import Settings

# Settings that change what Whisper / remote STT produces. A cached channel is only
# reusable when every one of these matches, so adding a knob that affects output
# means adding it here.
OUTPUT_AFFECTING_SETTINGS = (
    "stt_backend",
    "stt_model",
    "device",
    "compute_type",
    "language",
    "beam_size",
    "temperature",
    "batch_size",
    "hotwords",
    "vad_filter",
    "chunk_length",
    "condition_on_previous_text",
    "no_speech_threshold",
    "language_detection_segments",
    "multilingual",
    "hallucination_silence_threshold",
)

# Keep the directory bounded; remote chunk resume creates more entries than
# whole-channel cache alone.
MAX_RESUME_ENTRIES = 200


def default_resume_dir() -> Path:
    """XDG data directory for resumable channel results."""
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
    return base / "tapeback" / "resume"


@dataclass(frozen=True)
class ResumeKey:
    """Identifies one (audio, settings, channel) combination."""

    digest: str

    @property
    def filename(self) -> str:
        return f"{self.digest}.json"


def resume_key(audio_path: Path, settings: Settings, stage: str) -> ResumeKey | None:
    """Fingerprint the inputs. None when the audio cannot be read.

    A recording is known by its sound. Every run writes its 16 kHz copy anew into a folder of
    its own, so a key made of the file's path and time matched no run but its own.
    """
    try:
        sound = _digest(audio_path, audio_path.stat().st_mtime_ns)
    except OSError:
        return None
    parts = [sound, stage]
    parts += [f"{name}={getattr(settings, name)!r}" for name in OUTPUT_AFFECTING_SETTINGS]
    return ResumeKey(hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:32])


@lru_cache(maxsize=4)
def _digest(path: Path, _mtime_ns: int) -> str:
    """The file's checksum, read once while it stays as it is: a cloud upload asks for the key
    of every chunk."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def chunk_resume_key(
    audio_path: Path,
    settings: Settings,
    stage: str,
    *,
    chunk_index: int,
    time_offset: float,
    piece_duration: float,
) -> ResumeKey | None:
    """Fingerprint one remote STT upload slice of a channel."""
    base = resume_key(audio_path, settings, stage)
    if base is None:
        return None
    parts = [
        base.digest,
        f"chunk={chunk_index}",
        f"offset={time_offset:.3f}",
        f"dur={piece_duration:.3f}",
    ]
    return ResumeKey(hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:32])


def _to_payload(segments: list[Segment], info: dict[str, Any]) -> dict[str, Any]:
    return {
        "info": info,
        "segments": [
            {
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "speaker": s.speaker,
                "words": None
                if s.words is None
                else [
                    {"start": w.start, "end": w.end, "word": w.word, "probability": w.probability}
                    for w in s.words
                ],
            }
            for s in segments
        ],
    }


def _from_payload(payload: dict[str, Any]) -> tuple[list[Segment], dict[str, Any]]:
    segments = [
        Segment(
            start=s["start"],
            end=s["end"],
            text=s["text"],
            speaker=s.get("speaker"),
            words=None
            if s.get("words") is None
            else [
                Word(start=w["start"], end=w["end"], word=w["word"], probability=w["probability"])
                for w in s["words"]
            ],
        )
        for s in payload["segments"]
    ]
    return segments, payload["info"]


def load(key: ResumeKey, directory: Path) -> tuple[list[Segment], dict[str, Any]] | None:
    """Return a previously stored channel, or None. Never raises on bad cache data."""
    path = directory / key.filename
    try:
        payload = json.loads(path.read_text())
        return _from_payload(payload)
    except (OSError, ValueError, KeyError, TypeError):
        # A corrupt or half-written entry is not worth a failed run; redo the work.
        return None


def store(
    key: ResumeKey,
    directory: Path,
    segments: list[Segment],
    info: dict[str, Any],
) -> Path | None:
    """Persist a completed channel. Returns the path, or None if it could not be written.

    Failing to write a cache entry must never fail the run that produced it.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / key.filename
        # ASCII JSON, the rest escaped: no locale's encoding can fail to write it.
        path.write_text(json.dumps(_to_payload(segments, info)))
        _prune(directory)
    except OSError:
        return None
    return path


def _prune(directory: Path, keep: int = MAX_RESUME_ENTRIES) -> None:
    """Drop the least recently modified entries so the directory stays bounded."""
    entries = sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime)
    for stale in entries[: max(0, len(entries) - keep)]:
        stale.unlink(missing_ok=True)


def resume_dir(settings: Settings) -> Path:
    return settings.resume_cache_dir or default_resume_dir()
