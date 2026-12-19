"""Brings back a recorder that died while recording (ADR-022).

`tapeback start` and the tray poll it while they record. Only the process that started
the session restarts its recorders: a tray that adopted a session only shows it.
"""

import datetime
import os
from pathlib import Path

from tapeback import _session, const
from tapeback.recorder import Recorder, meeting_time
from tapeback.settings import Settings

# The wait before a restart, doubling while restarts keep dying (spec of 2026-12-09).
_FIRST_DELAY_SECONDS = 1.0
_MAX_DELAY_SECONDS = 30.0

# How the person reads about each channel: its recorder, and the channel itself.
_NAMES = {
    channel: (f"{const.CHANNEL_NAMES[channel]} recorder", const.CHANNEL_NAMES[channel].capitalize())
    for channel in _session.CHANNELS
}


class RecorderWatch:
    def __init__(self, recorder: Recorder, settings: Settings) -> None:
        self._recorder = recorder
        self._settings = settings
        # A dead channel's next restart attempt, in epoch seconds by the recorder's clock.
        self._retry_at: dict[_session.Channel, float] = {}
        self._delays: dict[_session.Channel, float] = {}
        self._takes: dict[_session.Channel, list[_session.Take]] = {}

    @property
    def takes(self) -> dict[_session.Channel, list[_session.Take]]:
        """Each channel's takes in order as of the last poll, the last one recording."""
        return {channel: list(row) for channel, row in self._takes.items()}

    @property
    def restarting(self) -> list[str]:
        """The recorders that died and wait for their restart, as the person reads them."""
        return [_NAMES[channel][0] for channel in self._retry_at]

    def poll(self) -> list[str]:
        """Check each channel's recorder once; returns what to tell the person."""
        session = self._recorder.get_session_info()
        if session is None:
            # Stopped, from here or elsewhere: nothing is waiting for a restart any more.
            self._retry_at.clear()
            return []
        self._takes = session["takes"]
        if session["owner"] != os.getpid():
            return []
        lines = []
        for channel in _session.CHANNELS:
            retry_at = self._retry_at.get(channel)
            if retry_at is None:
                take = session["takes"][channel][-1]
                if not _session.process_running(take["pid"]):
                    lines.append(self._died(channel, session, take))
            elif self._recorder.now() >= retry_at:
                lines.extend(self._restart(channel, session))
        return lines

    def _died(
        self, channel: _session.Channel, session: _session.SessionData, take: _session.Take
    ) -> str:
        now = self._recorder.now()
        self._recorder.mark_ended(channel)
        self._wait(channel, ran=now - session["clock"] - take["start"])
        reason = _last_line(_session.log_path(take["path"]))
        because = f" ({reason})" if reason else ""
        stopped = f"{_NAMES[channel][0]} stopped at {self._clock_time(now)}"
        return f"Warning: {stopped}{because}. Restarting it."

    def _restart(self, channel: _session.Channel, session: _session.SessionData) -> list[str]:
        try:
            take = self._recorder.restart(channel)
        except OSError as error:
            # parecord gone after an upgrade, no file descriptors, a full disk: an
            # attempt that failed, retried like a recorder that died at once.
            self._wait(channel, ran=0.0)
            return [f"Warning: {_NAMES[channel][0]} could not be restarted ({error}). Retrying."]
        del self._retry_at[channel]
        if take is None:
            return []
        self._takes.setdefault(channel, []).append(take)
        at = self._clock_time(session["clock"] + take["start"])
        return [f"{_NAMES[channel][1]} is being recorded again from {at}."]

    def _wait(self, channel: _session.Channel, ran: float) -> None:
        """Schedule the next attempt: the first wait again once a take ran for the
        longest one, else twice the last wait, up to the longest."""
        previous = self._delays.get(channel)
        if previous is None or ran >= _MAX_DELAY_SECONDS:
            delay = _FIRST_DELAY_SECONDS
        else:
            delay = min(previous * 2, _MAX_DELAY_SECONDS)
        self._delays[channel] = delay
        self._retry_at[channel] = self._recorder.now() + delay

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
