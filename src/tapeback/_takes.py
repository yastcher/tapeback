"""A recording's takes laid on one timeline and merged into its stereo file (ADR-022).

Sound stands where it was heard: the watch wrote down when it came to each recorder, and when
it came again after a break (the spec of 2026-12-31). Where nothing was heard the timeline is
silent, and the note tells of every gap long enough to miss words in.
"""

import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from tapeback import _session, audio
from tapeback.models import Gap, GapCause
from tapeback.recorder import RecordingTooShort

# A take is mono 16-bit PCM, as `_session.spawn_take` records it.
_FRAME_BYTES = 2
# Bytes copied at a time when a channel is written out: an hour never sits in memory.
_CHUNK_BYTES = 1 << 20
# Two channels whose first sound came closer together than this began as one: when it came is
# known to a buffer or so.
_TOGETHER_SECONDS = 0.2
# A device takes a second or two to wake up: a recorder that hears nothing until then is no news.
_WAKES_UP_SECONDS = 3.0
_WAV_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
_RIFF_BYTES = 12
_CHUNK_HEADER_BYTES = 8


@dataclass(frozen=True)
class _Take:
    path: Path
    data_offset: int
    # Counted from the bytes on disk: a killed recorder leaves 0 in its header.
    frames: int
    header_frames: int
    # From which frame on its sound goes without a break, and when that frame was heard.
    heard: tuple[tuple[int, float], ...]
    # When its recorder ran. An older tapeback did not say until when.
    start: float
    until: float | None
    died: bool


@dataclass(frozen=True)
class _Stretch:
    """Sound without a break: these frames of a take, the first of them heard at `second`."""

    take: _Take
    first: int
    frames: int
    second: float


# Each stretch of a channel, with the frame of the timeline it starts at.
type _Placed = list[tuple[_Stretch, int]]


def _read_take(take: _session.Take) -> _Take:
    """A take's data, found past a header that may be wrong, or missing altogether when
    its recorder died before writing one."""
    path = Path(take["path"])
    data_offset = header_bytes = 0
    if path.exists():
        with open(path, "rb") as f:
            if f.read(_RIFF_BYTES).endswith(b"WAVE"):
                while len(chunk := f.read(_CHUNK_HEADER_BYTES)) == _CHUNK_HEADER_BYTES:
                    length = int.from_bytes(chunk[4:], "little")
                    if chunk[:4] == b"data":
                        data_offset, header_bytes = f.tell(), length
                        break
                    f.seek(length + length % 2, 1)
    frames = (path.stat().st_size - data_offset) // _FRAME_BYTES if data_offset else 0
    until = take.get("ended", take.get("until"))
    # Sound that came after the watch's last look was heard up to the end, if that is known.
    heard = take.get("heard") or [(0, take["start"] if until is None else math.inf)]
    return _Take(
        path,
        data_offset,
        frames,
        header_bytes // _FRAME_BYTES,
        heard=tuple((byte // _FRAME_BYTES, second) for byte, second in heard),
        start=take["start"],
        until=until,
        died="ended" in take,
    )


def _stretches(row: list[_Take], rate: int) -> list[_Stretch]:
    found = []
    for take in row:
        # The power may have gone before all that was heard was on the disk.
        kept = [mark for mark in take.heard if mark[0] < take.frames]
        for (first, second), (end, _) in pairwise([*kept, (take.frames, 0.0)]):
            latest = second
            if end == take.frames and take.until is not None:
                # No sound is heard after its recorder has ended: the watch took it for lost
                # while it was late, and the stop came first.
                latest = max(take.start, take.until - (end - first) / rate)
            found.append(_Stretch(take, first, end - first, min(second, latest)))
    return found


def _counted_from(zero: float, take: _Take) -> _Take:
    return replace(
        take,
        heard=tuple((first, second - zero) for first, second in take.heard),
        start=take.start - zero,
        until=None if take.until is None else take.until - zero,
    )


def _lay_out(
    takes: dict[_session.Channel, list[_Take]], rate: int, stopped: float
) -> tuple[dict[_session.Channel, _Placed], int, list[Gap]]:
    """Where each channel's sound stands on the timeline; its length in frames; the gaps, up
    to the stop."""
    came = min(stretch.second for row in takes.values() for stretch in _stretches(row, rate)[:1])
    # The timeline starts with the sound, unless the recording waited long for it.
    zero = came if came < _WAKES_UP_SECONDS else 0.0
    takes = {channel: [_counted_from(zero, take) for take in row] for channel, row in takes.items()}
    placed = {channel: _place(_stretches(row, rate), rate) for channel, row in takes.items()}
    total = max(at + last.frames for row in placed.values() for last, at in row[-1:])
    gaps = [
        gap
        for channel, row in takes.items()
        for gap in _gaps(channel, row, placed[channel], rate, total / rate, stopped - zero)
    ]
    return placed, total, sorted(gaps, key=lambda gap: (gap.start, gap.channel))


def _place(row: list[_Stretch], rate: int) -> _Placed:
    placed: _Placed = []
    cursor = 0
    for stretch in row:
        at = round(stretch.second * rate)
        if not placed and at < _TOGETHER_SECONDS * rate:
            at = 0
        # Never before the sound ahead of it ends: when it came is known to a buffer or so.
        at = max(at, cursor)
        placed.append((stretch, at))
        cursor = at + stretch.frames
    return placed


def _gaps(
    channel: str, row: list[_Take], placed: _Placed, rate: int, total: float, stopped: float
) -> Iterator[Gap]:
    """What the note tells of: a recorder that ran and heard nothing for long, or died."""
    heard_to, before = 0.0, None
    for stretch, at in placed:
        begins = at / rate
        if begins > heard_to:
            died = before is not None and stretch.take is not before
            if cause := _deaf(row, heard_to, begins) or ("restarted" if died else None):
                yield Gap(channel, heard_to, begins, cause)
        heard_to, before = (at + stretch.frames) / rate, stretch.take
    last = row[-1]
    ends = max(total, stopped if last.died else last.until or 0.0)
    if ends > heard_to:
        # Dead at the stop and not seen to die: with a Ctrl+C at the end of it, or long ago,
        # when nobody watched.
        unseen = last.until is not None and ends - heard_to >= _WAKES_UP_SECONDS
        died = last.died or unseen
        if cause := _deaf(row, heard_to, ends) or ("not restarted" if died else None):
            yield Gap(channel, heard_to, ends, cause)


def _deaf(row: list[_Take], begins: float, ends: float) -> GapCause | None:
    """Whether one of the channel's recorders ran for long in this gap."""
    ran = (
        min(ends, take.until) - max(begins, take.start) for take in row if take.until is not None
    )
    return "no sound" if max(ran, default=0.0) >= _WAKES_UP_SECONDS else None


def _channel_file(channel: str, row: list[_Take], placed: _Placed, rate: int) -> Path:
    """The channel as one WAV from the timeline's start. A whole take that starts there and has
    a sound header is used as it is: ffmpeg pads its end."""
    if len(placed) == 1:
        (stretch, at) = placed[0]
        take = stretch.take
        if at == 0 and take.frames == take.header_frames:
            return take.path
    out = row[0].path.with_name(f"{channel}.timeline.wav")
    data = max((at + stretch.frames for stretch, at in placed), default=0) * _FRAME_BYTES
    fmt = (1, 1, rate, rate * _FRAME_BYTES, _FRAME_BYTES, 8 * _FRAME_BYTES)
    header = _WAV_HEADER.pack(b"RIFF", 36 + data, b"WAVE", b"fmt ", 16, *fmt, b"data", data)
    with open(out, "wb") as f:
        f.write(header)
        cursor = 0
        for stretch, at in placed:
            _silence(f, (at - cursor) * _FRAME_BYTES)
            _copy(f, stretch)
            cursor = at + stretch.frames
    return out


def _silence(out, size: int) -> None:
    while size > 0:
        out.write(bytes(min(size, _CHUNK_BYTES)))
        size -= _CHUNK_BYTES


def _copy(out, stretch: _Stretch) -> None:
    size = stretch.frames * _FRAME_BYTES
    with open(stretch.take.path, "rb") as source:
        source.seek(stretch.take.data_offset + stretch.first * _FRAME_BYTES)
        while size > 0:
            chunk = source.read(min(size, _CHUNK_BYTES))
            if not chunk:
                raise OSError(f"{stretch.take.path} ended before its data did")
            out.write(chunk)
            size -= len(chunk)


def merge_takes(
    session: _session.SessionData, output_dir: Path, sample_rate: int
) -> tuple[Path, list[Gap]]:
    """The session's stereo file, every channel padded to the longest, and its gaps.
    `sample_rate` stands in for a session written before it kept its own. Raises
    RecordingTooShort when neither channel holds a second of audio."""
    takes = {
        channel: [_read_take(take) for take in session["takes"][channel]]
        for channel in _session.CHANNELS
    }
    rate = session["rate"] or sample_rate
    if all(sum(take.frames for take in row) < rate for row in takes.values()):
        raise RecordingTooShort(output_dir)
    placed, total, gaps = _lay_out(takes, rate, session.get("stopped", 0.0))
    files = {
        channel: _channel_file(channel, takes[channel], placed[channel], rate)
        for channel in _session.CHANNELS
    }
    return audio.merge_channels(files["monitor"], files["mic"], output_dir, total), gaps
