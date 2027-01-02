"""Live transcription — background thread that transcribes audio during recording."""

from __future__ import annotations

import math
import os
import struct
import sys
import threading
import traceback
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from tapeback import _session, const
from tapeback._errors import TapebackError
from tapeback._gpu import free_gpu_memory
from tapeback._lazy import TranscriberLike, load_transcriber
from tapeback._other_side import whole_side
from tapeback._stt_models import ENGINE_MODELS
from tapeback._timing import is_stage_progress
from tapeback.formatter import IN_PROGRESS, format_live_markdown
from tapeback.models import Segment, Word
from tapeback.settings import Settings
from tapeback.vault import save_live_markdown

# A word heard twice, with other sound around it, does not begin at the same moment.
SAME_WORD_SECONDS = 0.3
# No more of a take is read at once: with no model for it, an hour of a call was 1.2 GB of memory.
MOST_OF_A_PIECE_SECONDS = 300
# The thread is waited for so long once its model has ended. One that downloads the model goes on,
# and the note waits for the same file.
_ENDS_IN_SECONDS = 5.0
# A Whisper in this process cannot be ended, and two of them do not fit a small card.
_PIECE_SECONDS = 120.0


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


def splice(heard: list[Segment], again: list[Segment], middle: float) -> list[Segment]:
    """One side's phrases out of two pieces of its sound that share some. A word at the end of the
    first may be cut, and so may one at the beginning of the second, so the second takes over at
    its first word past the middle of what they share, or past the last one the first has heard.
    A phrase that came without its words stays when it goes on past what was heard."""
    last = max((phrase.end for phrase in heard), default=-math.inf)
    line = min(middle, last + SAME_WORD_SECONDS)
    turn = min(
        (word.start for phrase in again for word in phrase.words or () if word.start >= line),
        default=math.inf,
    )
    said = [left for one in heard for left in _where(one, lambda w: (w.start + w.end) / 2 < turn)]
    for phrase in again:
        if not phrase.words and phrase.end <= last:
            continue
        for rest in _where(phrase, lambda w: w.start >= turn):
            if said and rest is not phrase and said[-1].end > phrase.start:  # one, in two goes
                said[-1] = said[-1].cut_to([*(said[-1].words or ()), *(rest.words or ())])
            else:
                said.append(rest)
    return said


def _where(phrase: Segment, stays: Callable[[Word], bool]) -> Iterator[Segment]:
    """The phrase with the words that stay, if any do; one without words is left as it is."""
    words = [word for word in phrase.words or () if stays(word)]
    if len(words) == len(phrase.words or ()):
        yield phrase
    elif words:
        yield phrase.cut_to(words)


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
        is_recording: Callable[[], bool] = lambda: True,
    ) -> None:
        self._settings = settings
        self._session_name = session_name
        # What is at the paths of a recording stopped elsewhere may be the next one's (ADR-022).
        self._is_recording = is_recording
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
        """End the background thread and its model: the finished note needs no more of the draft.
        Free GPU memory."""
        self._stop_event.set()
        if self._transcriber is not None:
            self._transcriber.give_up()
        if self._settings.stt_backend == "local":
            self._thread.join(
                timeout=_ENDS_IN_SECONDS if self._model_is_apart() else _PIECE_SECONDS
            )
        self._try(lambda: self._write_live_markdown("recorded, no note yet"))

        # Free GPU memory so the full pipeline can use it (no-op for remote STT).
        if self._transcriber is not None:
            del self._transcriber
            self._transcriber = None
            free_gpu_memory()

    def _model_is_apart(self) -> bool:
        """In a process of its own, which has ended by now."""
        return self._settings.stt_model in ENGINE_MODELS or self._settings.isolate_transcription

    def _ensure_transcriber(self) -> TranscriberLike:
        """Lazily create the configured transcription backend."""
        if self._transcriber is None:
            # Nobody asks for a piece again, and a long call has more of them than the cache holds.
            uncached = self._settings.model_copy(update={"resume_cache": False})
            self._transcriber = load_transcriber(uncached)
        return self._transcriber

    def _say(self, line: str) -> None:
        """To the terminal, once: with every piece it would be the same. How far a piece has got is
        nobody's business while the call goes on, nor anything of the draft after it."""
        if line not in self._said and not is_stage_progress(line) and not self._is_over():
            self._said.add(line)
            print(line, file=sys.stderr)

    def _is_over(self) -> bool:
        return self._stop_event.is_set() or not self._is_recording()

    def _transcription_loop(self) -> None:
        """Main loop: wait for interval, then process a chunk."""
        self._try(self._write_live_markdown)  # with nothing in it yet
        while not self._stop_event.wait(timeout=self._settings.live_interval):
            self._try(self._process_chunk)

    def _try(self, step: Callable[[], None]) -> None:
        """A piece that fails is read again with the next, and the recording goes on."""
        try:
            step()
        except TapebackError as exc:
            self._say(f"Warning: the live note gets no words: {exc}")
        except OSError as exc:
            self._say(f"Warning: the live note is not written: {exc}")
        except Exception:
            self._say(f"Warning: Live transcription error:\n{traceback.format_exc()}")

    def _process_chunk(self) -> None:
        """Read new audio from both channels, transcribe, update markdown."""
        if not self._is_recording():
            self._stop_event.set()
            return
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
                chunks.append((channel, reader, self._read_new_pcm(reader, least, overlap_bytes)))
        if all(pcm is None for _channel, _reader, pcm in chunks):
            return

        # The first piece may wait for a download; those after it have nothing new to say.
        report = self._say if self._transcriber is None else _unheard
        transcriber = self._ensure_transcriber()
        for channel, reader, pcm in chunks:
            if pcm is None or self._is_over():
                continue
            heard, heard_to = self._transcribe_chunk(
                transcriber, pcm, reader, overlap_bytes, report, is_mic=channel == "mic"
            )
            self._take_in(heard, reader, overlap_bytes, is_mic=channel == "mic")
            reader.byte_offset = max(reader.byte_offset, heard_to)
            self._write_live_markdown()  # before the other side, which may fail

    def _read_new_pcm(self, reader: _Reader, min_bytes: int, overlap_bytes: int) -> bytes | None:
        """Read new raw PCM bytes from a growing WAV file, and the overlap before them; None when
        there is not enough new data."""
        if not reader.path.exists():
            return None

        if reader.data_offset is None:
            data_offset = find_data_offset(reader.path)
            # A take just spawned may have no header yet: its offset is not known.
            if reader.path.stat().st_size <= data_offset:
                return None
            reader.data_offset = data_offset

        available_pcm = reader.path.stat().st_size - reader.data_offset
        if available_pcm - reader.byte_offset < min_bytes:
            return None

        # Include overlap from previous chunk
        read_start = max(0, reader.byte_offset - overlap_bytes)
        most = MOST_OF_A_PIECE_SECONDS * self._settings.sample_rate * const.BYTES_PER_SAMPLE
        with open(reader.path, "rb") as f:
            f.seek(reader.data_offset + read_start)
            pcm_bytes = f.read(min(available_pcm - read_start, most))

        # Ensure even number of bytes (s16le = 2 bytes per sample)
        if len(pcm_bytes) % const.BYTES_PER_SAMPLE != 0:
            pcm_bytes = pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % const.BYTES_PER_SAMPLE)]

        return pcm_bytes

    def _transcribe_chunk(
        self,
        transcriber: TranscriberLike,
        pcm_bytes: bytes,
        reader: _Reader,
        overlap_bytes: int,
        report: Callable[[str], None],
        *,
        is_mic: bool,
    ) -> tuple[list[Segment], int]:
        """What was said in the piece, on the recording's time, and to which byte of the take it
        was heard."""
        samples_16k = resample_48k_to_16k(pcm_bytes)
        read_start = max(0, reader.byte_offset - overlap_bytes)
        heard_to = read_start + len(pcm_bytes)
        if len(samples_16k) == 0:
            return [], heard_to

        # Under a name no other process writes: the next recording may have the same directory.
        suffix = "mic" if is_mic else "monitor"
        chunk_path = reader.path.parent / f"chunk_{suffix}.{os.getpid()}.wav"
        try:
            self._write_chunk_wav(samples_16k, chunk_path)
            segments, info = transcriber.transcribe(chunk_path, on_status=report)
        finally:
            chunk_path.unlink(missing_ok=True)

        if info.get("partial"):  # the engine died after these, and the rest is for the next piece
            samples = int(segments[-1].end * self._settings.sample_rate) if segments else 0
            heard_to = read_start + samples * const.BYTES_PER_SAMPLE
        return adjust_timestamps(segments, self._heard_at(reader, read_start)), heard_to

    def _take_in(
        self, heard: list[Segment], reader: _Reader, overlap_bytes: int, *, is_mic: bool
    ) -> None:
        """Add the piece to what its side has said by now."""
        speaker = self._settings.your_name if is_mic else whole_side(self._settings)
        heard = [replace(segment, speaker=speaker) for segment in heard]
        said = [s for s in self._segments if s.speaker == speaker]
        others = [s for s in self._segments if s.speaker != speaker]
        if reader.byte_offset:
            shared = min(reader.byte_offset, overlap_bytes)
            said = splice(said, heard, self._heard_at(reader, reader.byte_offset - shared // 2))
        else:  # the take's first piece, which shares nothing
            said += heard
        self._segments = sorted(others + said, key=lambda s: s.start)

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

    def _write_live_markdown(self, status: str = IN_PROGRESS) -> None:
        """Write (or overwrite) the live markdown file in the vault, until the finished note takes
        its place."""
        if not self._is_recording():
            return
        markdown = format_live_markdown(
            self._segments,
            self._session_name,
            self._settings.language,
            self._settings.stt_model,
            status,
        )
        save_live_markdown(markdown, self._settings, self._session_name)
