"""Live transcription — background thread that transcribes audio during recording."""

from __future__ import annotations

import struct
import sys
import threading
import traceback
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tapeback import _session, const
from tapeback._errors import TapebackError
from tapeback._gpu import free_gpu_memory
from tapeback._lazy import TranscriberLike, load_transcriber
from tapeback._other_side import whole_side
from tapeback._timing import is_stage_progress
from tapeback.formatter import format_live_markdown
from tapeback.models import Segment, Word
from tapeback.settings import Settings
from tapeback.vault import save_live_markdown

# Tolerance for deduplication: segments within this many seconds are considered duplicates
DEDUP_TOLERANCE_SEC = 0.5

# The terminal's Ctrl+C ends the model's process too, this long before stop() at most: `start` has
# the pipeline to import in between.
CTRL_C_SECONDS = 5.0


def find_data_offset(path: Path) -> int:
    """Find the byte offset where PCM data starts in a WAV file.

    Scans RIFF chunks to locate the 'data' chunk. Returns the byte position
    immediately after the data chunk header (i.e. where raw PCM bytes begin).

    Falls back to the standard 44-byte offset if parsing fails.
    """
    try:
        with open(path, "rb") as f:
            riff = f.read(4)
            if riff != b"RIFF":
                return const.WAV_HEADER_FALLBACK
            f.read(4)  # file size (unreliable for growing files)
            wave_id = f.read(4)
            if wave_id != b"WAVE":
                return const.WAV_HEADER_FALLBACK
            # Scan sub-chunks until we find "data"
            while True:
                chunk_id = f.read(const.WAV_CHUNK_HEADER_BYTES)
                if len(chunk_id) < const.WAV_CHUNK_HEADER_BYTES:
                    return const.WAV_HEADER_FALLBACK
                chunk_size_bytes = f.read(const.WAV_CHUNK_HEADER_BYTES)
                if len(chunk_size_bytes) < const.WAV_CHUNK_HEADER_BYTES:
                    return const.WAV_HEADER_FALLBACK
                if chunk_id == b"data":
                    return f.tell()
                (chunk_size,) = struct.unpack("<I", chunk_size_bytes)
                f.seek(chunk_size, 1)
    except OSError:
        return const.WAV_HEADER_FALLBACK


def resample_48k_to_16k(pcm_bytes: bytes) -> np.ndarray:
    """Downsample raw s16le PCM from 48 kHz to 16 kHz.

    Simple decimation by factor 3 (no anti-aliasing filter).
    Adequate quality for a live preview — the final pipeline uses ffmpeg with loudnorm.
    """
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    return samples[:: const.RESAMPLE_FACTOR]


def adjust_timestamps(segments: list[Segment], offset_seconds: float) -> list[Segment]:
    """Shift all segment and word timestamps by offset_seconds."""
    result: list[Segment] = []
    for seg in segments:
        words: list[Word] | None = None
        if seg.words:
            words = [
                Word(
                    start=w.start + offset_seconds,
                    end=w.end + offset_seconds,
                    word=w.word,
                    probability=w.probability,
                )
                for w in seg.words
            ]
        result.append(
            Segment(
                start=seg.start + offset_seconds,
                end=seg.end + offset_seconds,
                text=seg.text,
                words=words,
                speaker=seg.speaker,
            )
        )
    return result


def deduplicate_overlap(
    existing: list[Segment],
    new_segments: list[Segment],
    overlap_start: float,
) -> list[Segment]:
    """Remove segments from new_segments that duplicate existing ones in the overlap zone.

    A new segment is considered a duplicate if its start time is within
    DEDUP_TOLERANCE_SEC of any existing segment's start time AND it falls
    within the overlap region (before overlap_start + tolerance).
    """
    if not existing or overlap_start <= 0:
        return new_segments

    existing_starts = {s.start for s in existing}

    kept: list[Segment] = []
    for seg in new_segments:
        # Segments clearly past the overlap zone — always keep
        if seg.start >= overlap_start + DEDUP_TOLERANCE_SEC:
            kept.append(seg)
            continue
        # Check if this segment duplicates an existing one
        is_dup = any(abs(seg.start - es) < DEDUP_TOLERANCE_SEC for es in existing_starts)
        if not is_dup:
            kept.append(seg)
    return kept


def _unheard(_line: str) -> None:
    pass


@dataclass
class _Reader:
    """One channel's take as the live transcript reads it."""

    path: Path
    # When its sound was heard, as the recording loop knows it (ADR-022).
    heard: _session.Heard = field(default_factory=lambda: [(0, 0.0)])
    data_offset: int | None = None  # parsed lazily on the first read
    byte_offset: int = 0  # bytes of PCM data already transcribed


class LiveTranscriber:
    """Background transcription thread that runs during recording.

    Periodically reads new audio from growing WAV files written by parecord,
    transcribes both channels (mic -> "You", monitor -> "Other", or the names
    given), and writes a live markdown transcript to the Obsidian vault.
    """

    def __init__(
        self,
        settings: Settings,
        session_name: str,
        mic_path: Path,
        monitor_path: Path,
    ) -> None:
        self._settings = settings
        self._session_name = session_name
        # Each channel's takes in order; all but the last have stopped growing (ADR-022).
        self._readers: dict[_session.Channel, list[_Reader]] = {
            "mic": [_Reader(mic_path)],
            "monitor": [_Reader(monitor_path)],
        }
        # The takes as the recording loop last saw them; read by this thread.
        self._takes: dict[_session.Channel, list[_session.Take]] = {}
        self._takes_lock = threading.Lock()
        self._segments: list[Segment] = []

        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._transcription_loop,
            name="live-transcriber",
            daemon=True,
        )

        self._live_md_path = (
            settings.vault_path
            / settings.meetings_dir
            / f"{session_name}{const.FILE_LIVE_SUFFIX}.md"
        )

        # Backend is created lazily on the first chunk to avoid blocking
        # the main thread with a model / SDK load.
        self._transcriber: TranscriberLike | None = None
        self._said = {const.NO_SPEECH}

    @property
    def live_md_path(self) -> Path:
        return self._live_md_path

    def follow(self, takes: dict[_session.Channel, list[_session.Take]]) -> None:
        """Read each channel's takes in order: a restarted recorder adds one."""
        with self._takes_lock:
            self._takes = takes

    def start(self) -> None:
        """Start the background transcription thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread, process final chunk, free GPU memory."""
        self._stop_event.set()
        self._thread.join(timeout=120)

        # Free GPU memory so the full pipeline can use it (no-op for remote STT).
        if self._transcriber is not None:
            del self._transcriber
            self._transcriber = None
            free_gpu_memory()

    def _ensure_transcriber(self) -> TranscriberLike:
        """Lazily create the configured transcription backend."""
        if self._transcriber is None:
            # Nobody asks for a piece again, and a long call has more of them than the cache holds.
            uncached = self._settings.model_copy(update={"resume_cache": False})
            self._transcriber = load_transcriber(uncached)
        return self._transcriber

    def _say(self, line: str) -> None:
        """To the terminal, once: with every piece it would be the same. How far a piece has got is
        nobody's business while the call goes on."""
        if line not in self._said and not is_stage_progress(line):
            self._said.add(line)
            print(line, file=sys.stderr)

    def _transcription_loop(self) -> None:
        """Main loop: wait for interval, then process a chunk."""
        # Write initial "waiting" markdown
        self._write_live_markdown()

        while not self._stop_event.wait(timeout=self._settings.live_interval):
            self._try_chunk()
        self._try_chunk()  # what was said since the last one

    def _try_chunk(self) -> None:
        """One that fails is read again with the next, and the recording goes on. A failure at the
        stop is no news: the finished note comes next, and says what is wrong if it cannot."""
        try:
            self._process_chunk()
        except TapebackError as exc:
            if not self._stop_event.wait(CTRL_C_SECONDS):
                self._say(f"Warning: the live note gets no words: {exc}")
        except Exception:
            self._say(f"Warning: Live transcription error:\n{traceback.format_exc()}")

    def _process_chunk(self) -> None:
        """Read new audio from both channels, transcribe, update markdown."""
        bytes_per_second = self._settings.sample_rate * const.BYTES_PER_SAMPLE
        min_bytes = int(self._settings.live_min_chunk * bytes_per_second)
        overlap_bytes = int(self._settings.live_overlap * bytes_per_second)

        with self._takes_lock:
            for channel, takes in self._takes.items():
                readers = self._readers[channel]
                readers += [_Reader(Path(t["path"])) for t in takes[len(readers) :]]
                for reader, take in zip(readers, takes, strict=True):
                    reader.heard = _session.heard(take)

        chunks = []
        for channel, readers in self._readers.items():
            for reader in readers:
                # A take a restart has replaced is read to its end, however little is left.
                least = min_bytes if reader is readers[-1] else const.BYTES_PER_SAMPLE
                chunks.append((channel, reader, *self._read_new_pcm(reader, least, overlap_bytes)))
        if all(pcm is None for _channel, _reader, pcm, _offset in chunks):
            return

        # The first piece may wait for a download; those after it have nothing new to say.
        report = self._say if self._transcriber is None else _unheard
        transcriber = self._ensure_transcriber()
        new_segments: list[Segment] = []
        for channel, reader, pcm, new_offset in chunks:
            if pcm is None:
                continue
            new_segments.extend(
                self._transcribe_chunk(
                    transcriber, pcm, reader, overlap_bytes, report, is_mic=channel == "mic"
                )
            )
            reader.byte_offset = new_offset

        if new_segments:
            self._segments.extend(new_segments)
            self._segments.sort(key=lambda s: s.start)

        self._write_live_markdown()

    def _read_new_pcm(
        self, reader: _Reader, min_bytes: int, overlap_bytes: int
    ) -> tuple[bytes | None, int]:
        """Read new raw PCM bytes from a growing WAV file.

        Returns (pcm_bytes_including_overlap, new_byte_offset) or (None, byte_offset)
        if not enough new data.
        """
        if not reader.path.exists():
            return None, reader.byte_offset

        if reader.data_offset is None:
            data_offset = find_data_offset(reader.path)
            # A take just spawned may have no header yet: its offset is not known.
            if reader.path.stat().st_size <= data_offset:
                return None, reader.byte_offset
            reader.data_offset = data_offset

        available_pcm = reader.path.stat().st_size - reader.data_offset
        if available_pcm - reader.byte_offset < min_bytes:
            return None, reader.byte_offset

        # Include overlap from previous chunk
        read_start = max(0, reader.byte_offset - overlap_bytes)
        with open(reader.path, "rb") as f:
            f.seek(reader.data_offset + read_start)
            pcm_bytes = f.read(available_pcm - read_start)

        # Ensure even number of bytes (s16le = 2 bytes per sample)
        if len(pcm_bytes) % const.BYTES_PER_SAMPLE != 0:
            pcm_bytes = pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % const.BYTES_PER_SAMPLE)]

        return pcm_bytes, available_pcm

    def _transcribe_chunk(
        self,
        transcriber: TranscriberLike,
        pcm_bytes: bytes,
        reader: _Reader,
        overlap_bytes: int,
        report: Callable[[str], None],
        *,
        is_mic: bool,
    ) -> list[Segment]:
        """Resample, write temp WAV, transcribe, adjust timestamps, deduplicate."""
        samples_16k = resample_48k_to_16k(pcm_bytes)
        if len(samples_16k) == 0:
            return []

        # Write temp WAV for faster-whisper
        suffix = "mic" if is_mic else "monitor"
        chunk_path = reader.path.parent / f"chunk_{suffix}.wav"
        self._write_chunk_wav(samples_16k, chunk_path)

        segments, _info = transcriber.transcribe(chunk_path, on_status=report)

        # Clean up temp file
        chunk_path.unlink(missing_ok=True)

        read_start = max(0, reader.byte_offset - overlap_bytes)
        segments = adjust_timestamps(segments, self._heard_at(reader, read_start))

        # Assign speaker
        speaker = self._settings.your_name if is_mic else whole_side(self._settings)
        segments = [
            Segment(
                start=s.start,
                end=s.end,
                text=s.text,
                words=s.words,
                speaker=speaker,
            )
            for s in segments
        ]

        if not reader.byte_offset:
            return segments  # the take's first chunk: no overlap was read
        overlap_boundary = self._heard_at(reader, reader.byte_offset)
        return deduplicate_overlap(self._segments, segments, overlap_boundary)

    def _heard_at(self, reader: _Reader, byte: int) -> float:
        bytes_per_second = self._settings.sample_rate * const.BYTES_PER_SAMPLE
        return _session.heard_at(reader.heard, byte, bytes_per_second)

    @staticmethod
    def _write_chunk_wav(samples_16k: np.ndarray, path: Path) -> None:
        """Write a valid 16 kHz mono WAV file from int16 samples."""
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(const.SAMPLE_RATE_16K)
            wf.writeframes(samples_16k.tobytes())

    def _write_live_markdown(self) -> None:
        """Write (or overwrite) the live markdown file in the vault."""
        markdown = format_live_markdown(
            self._segments,
            self._session_name,
            self._settings.language,
            self._settings.stt_model,
        )
        save_live_markdown(markdown, self._settings, self._session_name)
