"""Watches the recorders while they record (ADR-022): restarts one that died, says when one
gets no sound, and notes when the sound of each was heard.

`tapeback start` and the tray poll it. Only the process that started the session does any
of this: a tray that adopted a session only shows it.
"""

import datetime
import os
from dataclasses import dataclass, field
from pathlib import Path

from tapeback import _session, const
from tapeback._monitor_watch import restart_command
from tapeback.recorder import Recorder, meeting_time
from tapeback.settings import Settings

# The wait before a restart, doubling while restarts keep dying (spec of 2026-12-09).
_FIRST_DELAY_SECONDS = 1.0
_MAX_DELAY_SECONDS = 30.0
# How long a running recorder may get nothing, not even silence, before the person is told
# (spec of 2026-12-31).
_NO_SOUND_SECONDS = 10.0
# Sound this far behind the clock was lost; less than that may be on its way (the same spec).
_LOST_SECONDS = 1.0

# How the person reads about each channel: its recorder, and the channel itself.
_NAMES = {
    channel: (f"{const.CHANNEL_NAMES[channel]} recorder", const.CHANNEL_NAMES[channel].capitalize())
    for channel in _session.CHANNELS
}


@dataclass
class _Heard:
    """When the sound of a take was heard, read off the growth of its file: parecord writes
    no times. Sound that comes late is all there in the end and moves nothing."""

    path: str
    spawned: float
    bytes_per_second: int
    size: int = 0
    marks: _session.Heard = field(default_factory=list)
    # Where the file stood when it first fell behind the clock.
    _stood_at: int | None = None

    def look(self, size: int, second: float) -> float | None:
        """Take in that the file holds `size` bytes of sound at `second`. When what is new
        since the last look began to be heard; None when nothing is."""
        before, self.size = self.size, size
        if size <= before:
            self._stood_at = before if self._stood_at is None else self._stood_at
            return None
        if not self.marks:
            self.marks, self._stood_at = [(0, self._latest(0, second))], None
        byte, heard = self.marks[-1]
        if self._latest(byte, second) - heard < _LOST_SECONDS:
            self._stood_at = None
            self._settle(second)
        elif self._stood_at is None:
            self._stood_at = size  # late or lost: the next look tells
        else:
            self.marks.append((self._stood_at, self._latest(self._stood_at, second)))
            self._stood_at = None
        return _session.heard_at(self.marks, before, self.bytes_per_second)

    def _latest(self, byte: int, second: float) -> float:
        """When this byte was heard at the latest, by all that has come after it."""
        return max(self.spawned, second - (self.size - byte) / self.bytes_per_second)

    def _settle(self, second: float) -> None:
        """Move the last mark to where the sound since then puts it, or drop it: what
        seemed lost was late."""
        byte, heard = self.marks.pop()
        heard = min(heard, self._latest(byte, second))
        if self.marks:
            before, then = self.marks[-1]
            if heard - then - (byte - before) / self.bytes_per_second < _LOST_SECONDS:
                return self._settle(second)
        self.marks.append((byte, heard))
        return None


class RecorderWatch:
    def __init__(self, recorder: Recorder, settings: Settings) -> None:
        self._recorder = recorder
        self._settings = settings
        # A dead channel's next restart attempt, by the recorder's ticks.
        self._retry_at: dict[_session.Channel, float] = {}
        self._delays: dict[_session.Channel, float] = {}
        self._takes: dict[_session.Channel, list[_session.Take]] = {}
        self._heard: dict[_session.Channel, _Heard] = {}
        # When sound last came to each channel, in epoch seconds, and for how long none has.
        self._last: dict[_session.Channel, float] = {}
        self._quiet: dict[_session.Channel, float] = {}
        # The channels nothing is recorded on, as the person was told.
        self._lost: set[_session.Channel] = set()
        self._polled_at = recorder.ticks()
        # Asked while it answers: one that hangs later gives no sound and no name.
        self._restarts_the_server = restart_command()

    @property
    def takes(self) -> dict[_session.Channel, list[_session.Take]]:
        """Each channel's takes in order as of the last poll, the last one recording."""
        return {channel: list(row) for channel, row in self._takes.items()}

    @property
    def lost(self) -> list[str]:
        """The channels nothing is recorded on now, as the person reads them."""
        return [const.CHANNEL_NAMES[ch] for ch in _session.CHANNELS if ch in self._lost]

    def poll(self) -> list[str]:
        """Check each channel's recorder once; returns what to tell the person."""
        session = self._recorder.get_session_info()
        if session is None:
            # Stopped, from here or elsewhere: nothing is waiting for a restart any more.
            self._retry_at.clear()
            self._lost.clear()
            return []
        self._takes = session["takes"]
        if session["owner"] != os.getpid():
            return []
        ticks = self._recorder.ticks()
        # A poll that came late counts for one: a machine that froze gave the recorders no
        # time either.
        waited = min(ticks - self._polled_at, const.RECORDER_POLL_SECONDS)
        self._polled_at = ticks
        lines, deaf = [], False
        for channel in _session.CHANNELS:
            take = session["takes"][channel][-1]
            retry_at = self._retry_at.get(channel)
            if retry_at is not None:
                if ticks >= retry_at:
                    lines.extend(self._restart(channel))
            elif not _session.process_running(take["pid"]):
                lines.append(self._died(channel, session, take))
            elif (since := self._hears(channel, session, take)) is not None:
                lines.extend(self._back(channel, session, since))
            elif said := self._deaf(channel, session, waited):
                lines.append(said)
                deaf = True
        if deaf:
            lines.append(self._what_helps())
        return lines

    def _hears(
        self, channel: _session.Channel, session: _session.SessionData, take: _session.Take
    ) -> float | None:
        """When the sound that has come to a channel since the last poll began to be heard,
        None when none has. The session keeps it."""
        heard = self._heard.get(channel)
        if heard is None or heard.path != take["path"]:
            bytes_per_second = session["rate"] * const.BYTES_PER_SAMPLE
            heard = _Heard(take["path"], take["start"], bytes_per_second)
            self._heard[channel] = heard
            self._quiet[channel] = 0.0
        size = _session.sound_bytes(take)
        # The clock after the size: what came between the two is then late, not early.
        since = heard.look(size, self._recorder.ticks() - session["ticks"])
        marks = [(byte, round(second, 2)) for byte, second in heard.marks]
        if marks != [tuple(mark) for mark in take.get("heard", [])]:
            self._recorder.note_take(channel, heard=marks)
        return since

    def _back(
        self, channel: _session.Channel, session: _session.SessionData, since: float
    ) -> list[str]:
        """Say that a lost channel is recorded again, once sound has come to it."""
        now = self._recorder.now()
        self._last[channel], self._quiet[channel] = now, 0.0
        if channel not in self._lost:
            return []
        self._lost.remove(channel)
        ago = self._recorder.ticks() - session["ticks"] - since
        return [f"{_NAMES[channel][1]} is being recorded again from {self._clock_time(now - ago)}."]

    def _deaf(
        self, channel: _session.Channel, session: _session.SessionData, waited: float
    ) -> str | None:
        """Say once of a recorder that runs and gets no sound that nothing is recorded."""
        before = self._quiet[channel]
        self._quiet[channel] = before + waited
        if not before < _NO_SOUND_SECONDS <= before + waited:
            return None
        self._lost.add(channel)
        since = self._clock_time(self._last.get(channel, session["clock"]))
        return (
            f"Warning: {const.CHANNEL_NAMES[channel]} is not being recorded: no sound has come "
            f"to its recorder since {since}."
        )

    def _what_helps(self) -> str:
        command = self._restarts_the_server
        return (
            f"  Restarting the sound server may help{f': {command}' if command else ''}\n"
            "  (every app loses sound for a moment; the recording goes on by itself)"
        )

    def _died(
        self, channel: _session.Channel, session: _session.SessionData, take: _session.Take
    ) -> str:
        second = self._recorder.ticks() - session["ticks"]
        self._lost.add(channel)
        self._recorder.note_take(channel, ended=second)
        self._wait(channel, ran=second - take["start"])
        reason = _last_line(_session.log_path(take["path"]))
        because = f" ({reason})" if reason else ""
        stopped = f"{_NAMES[channel][0]} stopped at {self._clock_time(self._recorder.now())}"
        return f"Warning: {stopped}{because}. Restarting it."

    def _restart(self, channel: _session.Channel) -> list[str]:
        """Start the next recorder; that its channel is recorded again is said once sound
        has come to it."""
        try:
            take = self._recorder.restart(channel)
        except OSError as error:
            # parecord gone after an upgrade, no file descriptors, a full disk: an
            # attempt that failed, retried like a recorder that died at once.
            self._wait(channel, ran=0.0)
            return [f"Warning: {_NAMES[channel][0]} could not be restarted ({error}). Retrying."]
        del self._retry_at[channel]
        if take is not None:
            self._takes.setdefault(channel, []).append(take)
        return []

    def _wait(self, channel: _session.Channel, ran: float) -> None:
        """Schedule the next attempt: the first wait again once a take ran for the
        longest one, else twice the last wait, up to the longest."""
        previous = self._delays.get(channel)
        if previous is None or ran >= _MAX_DELAY_SECONDS:
            delay = _FIRST_DELAY_SECONDS
        else:
            delay = min(previous * 2, _MAX_DELAY_SECONDS)
        self._delays[channel] = delay
        self._retry_at[channel] = self._recorder.ticks() + delay

    def _clock_time(self, epoch: float) -> str:
        instant = datetime.datetime.fromtimestamp(epoch, datetime.UTC)
        return meeting_time(self._settings, instant).strftime("%H:%M:%S")


def _last_line(log: Path) -> str:
    """The recorder's last word on why it stopped, from its stderr."""
    try:
        lines = log.read_text(errors="replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1].strip() if lines else ""
