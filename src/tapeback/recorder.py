import contextlib
import copy
import datetime
import json
import os
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo

from tapeback import _session, const
from tapeback._errors import TapebackError
from tapeback._interrupts import interrupts_held
from tapeback._session import SessionData
from tapeback._told import at_the_start
from tapeback.settings import Settings


class NoActiveRecording(TapebackError):
    """Raised when stop() is called with no session in progress."""


class RecordingTooShort(TapebackError):
    """Neither channel holds a second of audio: a stop came that soon, or no sound did."""

    def __init__(self, directory: Path) -> None:
        super().__init__(
            "Less than a second of sound was recorded: nothing to transcribe. "
            f"Its audio stays in {directory}."
        )


_SESSION_NAME_RE = re.compile(r"^[\w-]+$")
# A file name takes 255 bytes, and this one gets `_12`, `_live.md` or `.wav.1a2b3c4d.partial` too.
LONGEST_NAME_BYTES = 200

_SESSIONS_DIR_NAME = "sessions"


def default_state_dir() -> Path:
    """tapeback's XDG state directory — ~/.local/state/tapeback unless XDG_STATE_HOME
    says otherwise. Holds session.json and, under `sessions/`, the recordings it points
    at. A relative XDG_STATE_HOME is ignored, as the XDG spec requires: it would put the
    state wherever the command happened to be run from."""
    xdg_state_home = os.environ.get("XDG_STATE_HOME", "")
    base = Path(xdg_state_home)
    if not base.is_absolute():
        base = Path.home() / ".local" / "state"
    return base / "tapeback"


def ensure_private_dir(path: Path) -> None:
    """Create the directory as 0700, or refuse one that is not privately ours.

    `mkdir(mode=...)` sets the mode only when it actually creates the directory, so an
    existing one has to be checked rather than trusted. lstat, not stat: mkdir with
    exist_ok follows a symlink to a directory and reports success, and a symlink is
    exactly what an attacker would plant. Refuse rather than chmod — repairing the mode
    cannot undo the window in which someone else already held the directory open.
    """
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise TapebackError(f"Refusing to use {path}: it is a symlink, not a directory")
    if info.st_uid != os.geteuid():
        raise TapebackError(f"Refusing to use {path}: owned by uid {info.st_uid}, not this user")
    if info.st_mode & 0o077:
        raise TapebackError(
            f"Refusing to use {path}: reachable by other users "
            f"(mode {stat.S_IMODE(info.st_mode):04o}, expected 0700). "
            f"If it is yours, run: chmod 700 {path}"
        )


def _sessions(settings: Settings) -> Path:
    return settings.sessions_dir or default_state_dir() / _SESSIONS_DIR_NAME


def without_a_note(settings: Settings) -> list[Path]:
    """The directories of the recordings that were stopped and got none (ADR-022)."""
    return _session.waiting_in(_sessions(settings))


def session_root(settings: Settings) -> Path:
    """Directory holding recordings that are still in progress. Created if missing.

    `TAPEBACK_SESSIONS_DIR` when set, otherwise `sessions/` in the XDG state directory
    (~/.local/state/tapeback/sessions). Wherever it is, it is verified private before
    use. Rejected locations, and why:

    - /tmp/tapeback: /tmp is world-writable, so any other local user could pre-create
      the path and quietly collect every meeting recording, raw microphone and system
      audio both, captured long before any masking applies.
    - $XDG_RUNTIME_DIR: private, but a tmpfs of 10% of RAM — 780 MB on an 8 GB laptop,
      while an hour of recording needs about 1.6 GB once the merge and the 16 kHz copies
      land next to the raw channels. The XDG spec itself asks applications not to put
      large files there. /tmp has the same problem on systemd 258+, where it is a tmpfs
      with a per-user quota (issue #13).
    - Both of those are emptied at reboot or logout. A recording that was interrupted
      before it was transcribed should survive that, so it can still be processed.

    The state directory is on disk under the user's home: private by construction, as
    the runtime directory was, without its size limit or its lifetime. A session is
    removed once it has been processed; one that failed stays to be recovered.
    """
    root = _sessions(settings)
    ensure_private_dir(root)
    return root


def session_dir(settings: Settings, session_name: str) -> Path:
    """Directory holding one session's raw channels. Not created here — `start` does
    that; callers that only need the path (live transcription, status messages) should
    not have a side effect."""
    validate_session_name(session_name)
    return session_root(settings) / session_name


def _new_session_dir(settings: Settings, session_name: str) -> Path:
    """A directory for this session alone, numbered when an earlier one of that name has left
    its audio: no note was made of it, so it may be all there is of that call (ADR-022)."""
    directory = first = session_dir(settings, session_name)
    again = 0
    while directory.exists():
        again += 1
        directory = first.with_name(f"{session_name}_{again}")
    ensure_private_dir(directory)
    return directory


def validate_session_name(session_name: str) -> None:
    """Reject session names that could traverse the filesystem.

    Only alphanumerics, dashes, and underscores are allowed — this keeps
    names safe to use as path components in the vault.
    """
    if not _SESSION_NAME_RE.match(session_name):
        raise TapebackError(
            f"Invalid session name: {session_name!r}. "
            "Only alphanumerics, dashes, and underscores are allowed."
        )


def as_session_name(text: str) -> str:
    """What somebody calls a recording, or a file its owner has named, fit to be a path."""
    name = re.sub(r"[^\w-]+", "-", text).strip("-")
    if not name:
        raise TapebackError(
            f"{text!r} cannot name a note: it has no letter and no digit. For a file, give a name "
            "with --name."
        )
    return name.encode()[:LONGEST_NAME_BYTES].decode(errors="ignore")


def detect_devices(settings: Settings) -> tuple[str, str]:
    """Return (monitor_source, mic_source).

    If settings.monitor_source == "auto":
        Use @DEFAULT_MONITOR@ (PulseAudio/PipeWire dynamic reference that
        follows the current default sink — survives device switches).
        Falls back to pactl info -> default_sink + ".monitor" when
        @DEFAULT_MONITOR@ is not supported.
    If settings.mic_source == "auto":
        Use @DEFAULT_SOURCE@ (follows the current default source).
        Falls back to pactl info -> default_source.

    Raises TapebackError if pactl is not available or devices not found.
    """
    monitor = settings.monitor_source
    mic = settings.mic_source

    if monitor == "auto" or mic == "auto":
        if not shutil.which("pactl"):
            raise TapebackError("pactl not found. Install: sudo apt install pulseaudio-utils")

        # Try dynamic references first (PipeWire / PulseAudio 14+).
        # They follow the current default device, so recording survives
        # hot-switching between speakers, headphones, etc.
        if monitor == "auto":
            if _probe_source(const.PA_DEFAULT_MONITOR):
                monitor = const.PA_DEFAULT_MONITOR
            else:
                monitor = _resolve_monitor_via_pactl()

        if mic == "auto":
            if _probe_source(const.PA_DEFAULT_SOURCE):
                mic = const.PA_DEFAULT_SOURCE
            else:
                mic = _resolve_source_via_pactl()

    return monitor, mic


def _probe_source(source_name: str) -> bool:
    """Return True if parecord can open the given source (quick 0.2s test)."""
    if not shutil.which("parecord"):
        return False
    try:
        proc = subprocess.Popen(
            [
                "parecord",
                f"--device={source_name}",
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "/dev/null",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.2)
        proc.terminate()
        proc.wait(timeout=2)
        # If parecord ran for 0.2s without crashing, the source exists
        return proc.returncode is not None
    except Exception:
        return False


def _resolve_monitor_via_pactl() -> str:
    """Resolve monitor source from pactl info (legacy fallback)."""
    result = subprocess.run(
        ["pactl", "--format=json", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    info: dict[str, str] = json.loads(result.stdout)
    default_sink = info.get("default_sink_name") or info.get("default_sink", "")
    if not default_sink:
        raise TapebackError(
            "No default sink found. Run 'pactl list sources short' to check devices."
        )
    return f"{default_sink}{const.PA_MONITOR_SUFFIX}"


def _resolve_source_via_pactl() -> str:
    """Resolve default source from pactl info (legacy fallback)."""
    result = subprocess.run(
        ["pactl", "--format=json", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    info: dict[str, str] = json.loads(result.stdout)
    default_source = info.get("default_source_name") or info.get("default_source", "")
    if not default_source:
        raise TapebackError(
            "No default source found. Run 'pactl list sources short' to check devices."
        )
    return default_source


def meeting_time(settings: Settings, now: datetime.datetime) -> datetime.datetime:
    """`now` on the meeting's clock: TAPEBACK_TIMEZONE, else the machine's own zone.

    The session name becomes the note's file name and its date and time, so it has to
    read as the user's clock. UTC filed a late meeting under the next day (issue #15).
    """
    if settings.timezone:
        return now.astimezone(ZoneInfo(settings.timezone))
    return now.astimezone()


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


# On Linux neither a sleep of the machine nor a clock set by hand moves it.
_ticks = time.monotonic


def _ended_at(take: _session.Take, session: SessionData, second: float, epoch: float) -> float:
    """When the recorder of a take found dead at the stop ended, with the Ctrl+C that asked for
    it or the day before: counted back from the stop, which came at `second` and `epoch`, on from
    the start, and by its sound. Each can be wrong alone (the spec of 2026-12-31)."""
    try:
        written = Path(take["path"]).stat().st_mtime
    except OSError:
        return take["start"]
    by_sound = _session.heard_until(take, session["rate"])
    return sorted((second - (epoch - written), written - session["clock"], by_sound))[1]


class Recorder:
    def __init__(
        self,
        state_dir: Path | None = None,
        clock: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        self._state_dir = state_dir or default_state_dir()
        self._session_file = self._state_dir / const.FILE_SESSION
        self._lock_file = self._state_dir / _session.LOCK_FILE
        # The current instant: names a session; a test sets it, and its ticks with it.
        self._clock = clock or _utc_now
        self._ticks = self.now if clock else _ticks
        self._only: str | None = None

    def of(self, session: SessionData) -> Self:
        """This recorder for one recording and no other. Whoever started one goes on asking after
        it was stopped elsewhere, and by then the next may be in progress (ADR-022)."""
        one = copy.copy(self)
        one._only = session["started_at"]
        return one

    @property
    def session_file(self) -> Path:
        return self._session_file

    def now(self) -> float:
        """Epoch seconds: what the person's clock shows."""
        return self._clock().timestamp()

    def ticks(self) -> float:
        """What the seconds of a recording are counted by, in any process of this machine."""
        return self._ticks()

    def start(self, settings: Settings, session_name: str | None = None) -> SessionData:
        """Start two parecord subprocesses for monitor and mic recording.

        Creates a private session directory (see `session_root`) holding monitor.wav
        and mic.wav, and the takes of recorders restarted later.
        Saves the session to session.json and returns it.
        """
        self._refuse_while_recording()
        if not shutil.which("parecord"):
            raise TapebackError("parecord not found. Install: sudo apt install pulseaudio-utils")

        monitor_source, mic_source = detect_devices(settings)

        instant = self._clock()
        started = meeting_time(settings, instant)
        if session_name is None:
            session_name = started.strftime("%Y-%m-%d_%H-%M-%S")
        else:
            validate_session_name(session_name)

        devices: dict[_session.Channel, str] = {"monitor": monitor_source, "mic": mic_source}
        self._state_dir.mkdir(parents=True, exist_ok=True)
        session: SessionData | None = None
        try:
            with interrupts_held(), _session.locked(self._lock_file):
                # Another one may have started while this one looked for the devices.
                self._refuse_while_recording()
                directory = _new_session_dir(settings, session_name)
                ticks = self.ticks()
                takes: dict[_session.Channel, list[_session.Take]] = {}
                for channel in _session.CHANNELS:
                    wav = _session.take_path(directory, channel, 0)
                    pid = _session.spawn_take(settings.sample_rate, devices[channel], wav)
                    born = _session.born(pid)
                    takes[channel] = [{"path": str(wav), "pid": pid, "born": born, "start": 0.0}]
                session = {
                    "session_name": session_name,
                    "started_at": started.isoformat(),
                    "clock": instant.timestamp(),
                    "ticks": ticks,
                    "owner": os.getpid(),
                    "rate": settings.sample_rate,
                    "devices": devices,
                    "takes": takes,
                    **at_the_start(settings),
                }
                _session.write_session(self._session_file, session)
        except KeyboardInterrupt:
            if session is not None:  # held until now: its recorders run, and nobody will watch them
                self.of(session).stop()
            raise

        return session

    def _refuse_while_recording(self) -> None:
        if self.is_recording():
            raise TapebackError(
                "Recording already in progress. Run 'tapeback stop' to finish it first."
            )

    @interrupts_held()
    def stop(self) -> SessionData:
        """Claim the session, stop its recorders (SIGTERM, then SIGKILL after 5 s), leave what is
        known of it with its sound and remove session.json: the only place that does (ADR-022).

        Returns the session it stopped. Raises NoActiveRecording when there is no
        session or another stop has claimed it.
        """
        self.session_to_stop()  # before the lock too: its file needs the state directory
        with _session.locked(self._lock_file):
            session = self.session_to_stop()
            session["stopping"] = os.getpid()
            _session.write_session(self._session_file, session)

        stopped, epoch = self.ticks(), time.time()
        recorders = [take for channel in session["takes"].values() for take in channel]
        live = [recorder["pid"] for recorder in recorders if _session.recorder_runs(recorder)]
        for pid in live:
            _session.terminate_process(pid)
        _session.wait_and_kill(live)
        for recorder in recorders:
            # One that died earlier may be our zombie, which does not run.
            _session.reap(recorder["pid"], os.WNOHANG)

        if "ticks" in session:
            second = stopped - session["ticks"]
            lasts = [row[-1] for row in session["takes"].values() if "ended" not in row[-1]]
            for last in lasts:
                alive = last["pid"] in live
                last["until"] = second if alive else _ended_at(last, session, second, epoch)
            session["stopped"] = max((last["until"] for last in lasts), default=second)
        _session.keep(session)

        with _session.locked(self._lock_file):
            # A recording started after the claim is not this stop's to remove.
            if self.of(session).is_unfinished():
                self._session_file.unlink()
        return session

    def session_to_stop(self) -> SessionData:
        """The session a stop would claim now. Raises NoActiveRecording when there is none or
        another stop has claimed it."""
        session = self._read()
        if session is None:
            raise NoActiveRecording("No recording in progress.")
        if _session.claimed(session):
            raise NoActiveRecording("The recording is already being stopped.")
        return session

    def restart(self, channel: _session.Channel) -> _session.Take | None:
        """Start a new recorder for `channel`, recording into its next take; None once a
        stop has claimed the session (ADR-022). Raises OSError when it cannot start."""
        with interrupts_held(), _session.locked(self._lock_file):
            session = self.get_session_info()
            if session is None:
                return None
            takes = session["takes"][channel]
            directory = Path(takes[0]["path"]).parent
            wav = _session.take_path(directory, channel, len(takes))
            pid = _session.spawn_take(session["rate"], session["devices"][channel], wav)
            take: _session.Take = {
                "path": str(wav),
                "pid": pid,
                "born": _session.born(pid),
                "start": self.ticks() - session["ticks"],
            }
            takes.append(take)
            _session.write_session(self._session_file, session)
        return take

    def note_take(
        self,
        channel: _session.Channel,
        *,
        heard: _session.Heard | None = None,
        ended: float | None = None,
    ) -> None:
        """Note when the sound of the channel's last take was heard, or when its recorder
        died (ADR-022). A full disk keeps the note poorer, never the recording."""
        with contextlib.suppress(OSError), _session.locked(self._lock_file):
            session = self.get_session_info()
            if session is None:
                return
            take = session["takes"][channel][-1]
            if heard is not None:
                take["heard"] = heard
            if ended is not None:
                take["ended"] = ended
            _session.write_session(self._session_file, session)

    def is_recording(self) -> bool:
        """Whether a recording is in progress: a session exists and no stop has claimed
        it. Dead recorders do not end it, and asking never changes it (ADR-022)."""
        return self.get_session_info() is not None

    def get_session_info(self) -> SessionData | None:
        """The session in progress, or None."""
        session = self._read()
        if session is None or _session.claimed(session):
            return None
        return session

    def is_unfinished(self) -> bool:
        """Whether its session is still there, claimed or not, for a stop to make the note of."""
        return self._read() is not None

    def _read(self) -> SessionData | None:
        session = _session.read_session(self._session_file)
        if session is None or self._only in (None, session["started_at"]):
            return session
        return None
