"""A recording's takes laid on one timeline and merged into its stereo file (ADR-022).

A stop ends every recorder still recording at once, so the takes that ran until the stop
end together: a channel that never died is one such take, from the start, and a restarted
channel's take that ran until the stop ends where it does. Every other take starts where
the clock saw it start (the spec of 2026-12-09, "Alignment measured"). What lies between
a channel's takes, or after one that died and could not be restarted, is silence and a gap.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

from tapeback import _session, audio
from tapeback.models import Gap
from tapeback.recorder import RecordingTooShort

# A take is mono 16-bit PCM, as `_session.spawn_take` records it.
_FRAME_BYTES = 2
# Bytes copied at a time when a channel is written out: an hour never sits in memory.
_CHUNK_BYTES = 1 << 20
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
    # Seconds after the session's clock.
    start: float
    # The watch saw its recorder die, so it did not run until the stop.
    ended: bool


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
    return _Take(
        path,
        data_offset,
        frames,
        header_bytes // _FRAME_BYTES,
        take["start"],
        take.get("ended", False),
    )


def _lay_out(
    takes: dict[_session.Channel, list[_Take]], rate: int
) -> tuple[dict[_session.Channel, list[int]], int, list[Gap]]:
    """Where each take starts on the timeline, in frames; the timeline's length; the gaps."""
    to_stop = {channel: row[-1] for channel, row in takes.items() if not row[-1].ended}
    whole = [take.frames for channel, take in to_stop.items() if len(takes[channel]) == 1]
    if whole:
        stop: int | None = max(whole)
    elif to_stop:
        stop = max(round(take.start * rate) + take.frames for take in to_stop.values())
    else:
        stop = None
    starts: dict[_session.Channel, list[int]] = {}
    ends: dict[_session.Channel, int] = {}
    gaps: list[Gap] = []
    for channel, row in takes.items():
        cursor, starts[channel] = 0, []
        for index, take in enumerate(row):
            if index == 0:
                at = 0
            elif stop is not None and take is to_stop.get(channel):
                at = stop - take.frames
            else:
                at = round(take.start * rate)
            # Never before the take ahead ends: the clock is off by up to a second and a
            # half (the spec, "Alignment measured").
            at = max(at, cursor)
            starts[channel].append(at)
            if not take.frames:
                continue  # it recorded nothing: the gap runs on to the next take
            if at > cursor:
                gaps.append(Gap(channel, cursor / rate, at / rate, restarted=True))
            cursor = at + take.frames
        ends[channel] = cursor
    total = max(ends.values())
    for channel, row in takes.items():
        if row[-1].ended and ends[channel] < total:
            gaps.append(Gap(channel, ends[channel] / rate, total / rate, restarted=False))
    gaps.sort(key=lambda gap: (gap.start, gap.channel))
    return starts, total, gaps


def _channel_file(channel: str, row: list[_Take], starts: list[int], rate: int) -> Path:
    """The channel as one WAV from the timeline's start. A take that is the whole channel
    with a sound header is used as it is: ffmpeg pads its end."""
    first = row[0]
    if len(row) == 1 and first.data_offset and first.frames == first.header_frames:
        return first.path
    out = first.path.with_name(f"{channel}.timeline.wav")
    recorded = [(take, at) for take, at in zip(row, starts, strict=True) if take.frames]
    data = max((at + take.frames for take, at in recorded), default=0) * _FRAME_BYTES
    fmt = (1, 1, rate, rate * _FRAME_BYTES, _FRAME_BYTES, 8 * _FRAME_BYTES)
    header = _WAV_HEADER.pack(b"RIFF", 36 + data, b"WAVE", b"fmt ", 16, *fmt, b"data", data)
    with open(out, "wb") as f:
        f.write(header)
        cursor = 0
        for take, at in recorded:
            _silence(f, (at - cursor) * _FRAME_BYTES)
            _copy(f, take, take.frames * _FRAME_BYTES)
            cursor = at + take.frames
    return out


def _silence(out, size: int) -> None:
    while size > 0:
        out.write(bytes(min(size, _CHUNK_BYTES)))
        size -= _CHUNK_BYTES


def _copy(out, take: _Take, size: int) -> None:
    with open(take.path, "rb") as source:
        source.seek(take.data_offset)
        while size > 0:
            chunk = source.read(min(size, _CHUNK_BYTES))
            if not chunk:
                raise OSError(f"{take.path} ended before its data did")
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
    starts, total, gaps = _lay_out(takes, rate)
    files = {ch: _channel_file(ch, takes[ch], starts[ch], rate) for ch in _session.CHANNELS}
    return audio.merge_channels(files["monitor"], files["mic"], output_dir, total), gaps
