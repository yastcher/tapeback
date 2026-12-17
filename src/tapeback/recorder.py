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
from zoneinfo import ZoneInfo

from tapeback import _session, const
from tapeback._session import SessionData
from tapeback.settings import Settings


class NoActiveRecording(RuntimeError):
    """Raised when stop() is called with no session in progress."""


_SESSION_NAME_RE = re.compile(r"^[\w-]+$")

_SESSIONS_DIR_NAME = "sessions"
# What each parecord writes to stderr, next to its WAV in the session directory.
MONITOR_LOG = "monitor.log"
MIC_LOG = "mic.log"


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
        raise RuntimeError(f"Refusing to use {path}: it is a symlink, not a directory")
    if info.st_uid != os.geteuid():
        raise RuntimeError(f"Refusing to use {path}: owned by uid {info.st_uid}, not this user")
    if info.st_mode & 0o077:
        raise RuntimeError(
            f"Refusing to use {path}: reachable by other users "
            f"(mode {stat.S_IMODE(info.st_mode):04o}, expected 0700). "
            f"If it is yours, run: chmod 700 {path}"
        )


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
    root = settings.sessions_dir or default_state_dir() / _SESSIONS_DIR_NAME
    ensure_private_dir(root)
    return root


def session_dir(settings: Settings, session_name: str) -> Path:
    """Directory holding one session's raw channels. Not created here — `start` does
    that; callers that only need the path (live transcription, status messages) should
    not have a side effect."""
    validate_session_name(session_name)
    return session_root(settings) / session_name


def validate_session_name(session_name: str) -> None:
    """Reject session names that could traverse the filesystem.

    Only alphanumerics, dashes, and underscores are allowed — this keeps
    names safe to use as path components in the vault.
    """
    if not _SESSION_NAME_RE.match(session_name):
        raise ValueError(
            f"Invalid session name: {session_name!r}. "
            "Only alphanumerics, dashes, and underscores are allowed."
        )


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

    Raises RuntimeError if pactl is not available or devices not found.
    """
    monitor = settings.monitor_source
    mic = settings.mic_source

    if monitor == "auto" or mic == "auto":
        if not shutil.which("pactl"):
            raise RuntimeError("pactl not found. Install: sudo apt install pulseaudio-utils")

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
        raise RuntimeError(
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
        raise RuntimeError(
            "No default source found. Run 'pactl list sources short' to check devices."
        )
    return default_source


def _meeting_time(settings: Settings, now: datetime.datetime) -> datetime.datetime:
    """`now` on the meeting's clock: TAPEBACK_TIMEZONE, else the machine's own zone.

    The session name becomes the note's file name and its date and time, so it has to
    read as the user's clock. UTC filed a late meeting under the next day (issue #15).
    """
    if settings.timezone:
        return now.astimezone(ZoneInfo(settings.timezone))
    return now.astimezone()


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


class Recorder:
    def __init__(
        self,
        state_dir: Path | None = None,
        clock: Callable[[], datetime.datetime] = _utc_now,
    ) -> None:
        self._state_dir = state_dir or default_state_dir()
        self._session_file = self._state_dir / const.FILE_SESSION
        self._lock_file = self._state_dir / _session.LOCK_FILE
        # The current instant; a test fixes it to name a session deterministically.
        self._clock = clock

    @property
    def session_file(self) -> Path:
        return self._session_file

    def start(self, settings: Settings, session_name: str | None = None) -> str:
        """Start two parecord subprocesses for monitor and mic recording.

        Creates a private session directory (see `session_root`) holding monitor.wav
        and mic.wav.
        Saves state to session.json. Returns session_name.
        """
        if self.is_recording():
            raise RuntimeError(
                "Recording already in progress. Run 'tapeback stop' to finish it first."
            )

        if not shutil.which("parecord"):
            raise RuntimeError("parecord not found. Install: sudo apt install pulseaudio-utils")

        monitor_source, mic_source = detect_devices(settings)

        started = _meeting_time(settings, self._clock())
        if session_name is None:
            session_name = started.strftime("%Y-%m-%d_%H-%M-%S")
        else:
            validate_session_name(session_name)

        tmp_dir = session_dir(settings, session_name)
        ensure_private_dir(tmp_dir)

        monitor_path = tmp_dir / const.FILE_MONITOR
        mic_path = tmp_dir / const.FILE_MIC

        base_cmd = [
            "parecord",
            "--format=s16le",
            f"--rate={settings.sample_rate}",
            "--channels=1",
            "--file-format=wav",
        ]

        monitor_pid = _session.spawn_recorder(
            [*base_cmd, f"--device={monitor_source}", str(monitor_path)],
            tmp_dir / MONITOR_LOG,
        )
        mic_pid = _session.spawn_recorder(
            [*base_cmd, f"--device={mic_source}", str(mic_path)],
            tmp_dir / MIC_LOG,
        )

        self._state_dir.mkdir(parents=True, exist_ok=True)
        session: SessionData = {
            "pid_monitor": monitor_pid,
            "pid_mic": mic_pid,
            "session_name": session_name,
            "monitor_path": str(monitor_path),
            "mic_path": str(mic_path),
            "started_at": started.isoformat(),
        }
        with _session.locked(self._lock_file):
            _session.write_session(self._session_file, session)

        return session_name

    def stop(self) -> tuple[Path, Path]:
        """Claim the session, stop its recorders (SIGTERM, then SIGKILL after 5 s) and
        remove session.json: the only place that removes it (ADR-022).

        Returns paths to (monitor.wav, mic.wav). Raises NoActiveRecording when there is
        no session or another stop has claimed it.
        """
        # Checked before the lock too: the lock file needs the state directory.
        if not self._session_file.exists():
            raise NoActiveRecording("No recording in progress.")
        with _session.locked(self._lock_file):
            session = _session.read_session(self._session_file)
            if session is None:
                raise NoActiveRecording("No recording in progress.")
            if _session.claimed(session):
                raise NoActiveRecording("The recording is already being stopped.")
            session["stopping"] = os.getpid()
            _session.write_session(self._session_file, session)

        recorders = [
            (session["pid_monitor"], session["monitor_path"]),
            (session["pid_mic"], session["mic_path"]),
        ]
        live = [pid for pid, wav in recorders if _session.records_into(pid, wav)]
        for pid in live:
            _session.terminate_process(pid)
        _session.wait_and_kill(live)
        for pid, _wav in recorders:
            # One that died earlier may be our zombie: a zombie has no cmdline to match.
            _session.reap(pid, os.WNOHANG)

        with _session.locked(self._lock_file):
            # A recording started after the claim is not this stop's to remove.
            if _session.read_session(self._session_file) == session:
                self._session_file.unlink()

        return Path(session["monitor_path"]), Path(session["mic_path"])

    def is_recording(self) -> bool:
        """Whether a recording is in progress: a session exists and no stop has claimed
        it. Dead recorders do not end it, and asking never changes it (ADR-022)."""
        return self.get_session_info() is not None

    def get_session_info(self) -> SessionData | None:
        """The session in progress, or None."""
        session = _session.read_session(self._session_file)
        if session is None or _session.claimed(session):
            return None
        return session
