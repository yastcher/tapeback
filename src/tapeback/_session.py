"""session.json and the recorder processes it names (ADR-022).

The session is the state tapeback keeps between commands: `tapeback start` or the tray
writes it, `tapeback stop` claims and removes it, `tapeback status` reads it.
"""

import contextlib
import fcntl
import json
import os
import re
import shlex
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from pydantic import TypeAdapter

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._told import Told

# Held while a session is written or claimed, so a stop never races another writer.
LOCK_FILE = "session.lock"
# parecord's buffer: a killed recorder then loses about 0.1 s instead of up to 2 s (the
# spec of 2026-12-09, "Alignment measured").
_LATENCY_MSEC = 100

# What a recorder's file holds before any sound comes.
_WAV_HEADER_BYTES = 44

Channel = Literal["monitor", "mic"]
CHANNELS: tuple[Channel, ...] = ("monitor", "mic")
# The files of a recording: its takes with their logs, and what the work on them leaves there.
_OURS = re.compile(
    r"(?:monitor|mic)(?:\.\d+|\.timeline|_16k)?\.(?:wav|log)|chunk_(?:monitor|mic)\.\d+\.wav"
    r"|stereo\.wav|\.?session\.json(?:\.partial)?"
)
_FIRST_TAKE: dict[Channel, str] = {"monitor": const.FILE_MONITOR, "mic": const.FILE_MIC}


# From which bytes on a take's sound goes without a break, and when each of them was heard.
type Heard = list[tuple[int, float]]


class Take(TypedDict):
    """One recorder's run: a channel gets a new take each time its recorder is
    restarted (ADR-022). Its times are in seconds after the session's `ticks`."""

    path: str
    pid: int
    # `born(pid)` as it was spawned. An older tapeback wrote none.
    born: NotRequired[str | None]
    # When the recorder was spawned.
    start: float
    # Noted by the watch as sound comes.
    heard: NotRequired[Heard]
    # When the watch saw its recorder die. An older tapeback wrote True.
    ended: NotRequired[float]
    # Until when the recorder of a channel's last take ran: the stop says.
    until: NotRequired[float]


class SessionData(Told):
    session_name: str
    # To the microsecond: tells this recording from the next one, which may have its name and its
    # directory.
    started_at: str
    # Epoch seconds when the first recorders were spawned.
    clock: float
    # That moment by `Recorder.ticks`, which stands still while the machine sleeps. An older
    # tapeback wrote none.
    ticks: NotRequired[float]
    # The process that started the recording; only it restarts recorders.
    owner: int
    # What a restarted recorder records, as resolved at start: the rate and each source.
    rate: int
    devices: dict[Channel, str]
    takes: dict[Channel, list[Take]]
    # The pid of the stop that claimed the session; a dead one's claim is void.
    stopping: NotRequired[int]
    # When the recording ended, in seconds after `ticks`: with that stop, or before it with the
    # last recorder.
    stopped: NotRequired[float]


def read_session(session_file: Path) -> SessionData | None:
    try:
        session = json.loads(session_file.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(session, dict) or not {"takes", "pid_monitor"} & session.keys():
        return None  # another program's file of that name
    if "pid_monitor" in session:
        # Written before takes, by a tapeback that may still be recording into it.
        return _one_take_each(
            session["session_name"],
            {channel: session[f"{channel}_path"] for channel in CHANNELS},
            {channel: session[f"pid_{channel}"] for channel in CHANNELS},
            session["started_at"],
        )
    return session


def _one_take_each(
    name: str, paths: dict[Channel, str], pids: dict[Channel, int], started_at: str
) -> SessionData:
    """A recording of which no more is known: a stop can end and process it, and nobody restarts
    its recorders."""
    return {
        "session_name": name,
        "started_at": started_at,
        "clock": 0.0,
        "owner": 0,
        "rate": 0,
        "devices": {},
        "takes": {
            channel: [{"path": paths[channel], "pid": pids[channel], "start": 0.0}]
            for channel in CHANNELS
        },
    }


def keep(session: SessionData) -> None:
    """Leave what is known of a stopped recording with its sound, for `kept_in`. Somebody who has
    deleted it while it was recorded still needs the stop."""
    kept = session.copy()
    kept.pop("stopping", None)
    try:
        write_session(directory(session) / const.FILE_SESSION, kept)
    except FileNotFoundError:
        return
    except OSError as error:
        raise TapebackError(
            f"The recording has ended, but there is no note: {error.strerror}: {error.filename}. "
            "Once that is mended, `tapeback stop` makes it."
        ) from error


def kept_in(folder: Path) -> SessionData | None:
    """The recording in this directory, as its stop knew it, wherever the directory is by now;
    None when there is none. Somebody may have sent the directory, with anything in the file."""
    file = folder / const.FILE_SESSION
    try:
        session = read_session(file) if file.exists() else _left_by_an_older_version(folder)
        session = TypeAdapter(SessionData | None).validate_python(session)
    except (KeyError, ValueError, RecursionError):
        return None
    if session is None or not all(session["takes"].get(channel) for channel in CHANNELS):
        return None
    for take in (take for row in session["takes"].values() for take in row):
        take["path"] = str(folder / Path(take["path"]).name)
    return session


def clear(folder: Path) -> None:
    """Remove what tapeback has put into a recording's directory, and that with it, unless there is
    something else. What says it is a recording goes first: gone by half, it would pass for one
    without a note."""
    (folder / const.FILE_SESSION).unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        for path in folder.iterdir():
            if _OURS.fullmatch(path.name):
                path.unlink(missing_ok=True)
        folder.rmdir()


def _left_by_an_older_version(folder: Path) -> SessionData | None:
    """It said nothing of a recording but its sound, and not when a restarted recorder began."""
    if any(folder.glob("m*.[0-9]*.wav")) or not all(
        (folder / name).is_file() for name in _FIRST_TAKE.values()
    ):
        return None
    return _one_take_each(folder.name, _FIRST_TAKE, dict.fromkeys(CHANNELS, 0), "")


def command_for_its_note(folder: Path) -> str:
    return shlex.join(["tapeback", "process", str(folder)])


def still_to_make(folder: Path) -> str:
    """What a person reads of a recording that got no note."""
    return f"The recording is kept. To make its note, run `{command_for_its_note(folder)}`."


def waits_for_its_note(folder: Path) -> bool:
    """Whether the recording there has been stopped, and nobody is making its note."""
    try:
        with worked_on_alone(folder):
            return (folder / const.FILE_SESSION).is_file()
    except (OSError, TapebackError):
        return False


def waiting_in(sessions: Path) -> list[Path]:
    """The recordings that got no note and that nobody is making one for."""
    folders = sorted(sessions.iterdir()) if sessions.is_dir() else []
    return [folder for folder in folders if waits_for_its_note(folder)]


@contextlib.contextmanager
def worked_on_alone(folder: Path) -> Iterator[None]:
    """While one process makes the note of a recording, no other does."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise TapebackError(f"The note of {folder} is being made already.") from None
        yield
    finally:
        os.close(fd)


def take_path(directory: Path, channel: Channel, index: int) -> Path:
    """`mic.wav` for a channel's first recorder, `mic.1.wav` for its first restart."""
    first = directory / _FIRST_TAKE[channel]
    return first if index == 0 else first.with_suffix(f".{index}.wav")


def directory(session: SessionData) -> Path:
    """The session's directory, where its takes and everything made of them are."""
    return Path(session["takes"]["monitor"][0]["path"]).parent


def sound_bytes(take: Take) -> int:
    try:
        return max(0, Path(take["path"]).stat().st_size - _WAV_HEADER_BYTES)
    except OSError:
        return 0


def heard(take: Take) -> Heard:
    """A take nobody has noted it of is heard from its start."""
    return take.get("heard") or [(0, take["start"])]


def heard_at(marks: Heard, byte: int, bytes_per_second: int) -> float:
    """When this byte of a take's sound was heard."""
    before, second = next(mark for mark in reversed(marks) if mark[0] <= byte)
    return second + (byte - before) / bytes_per_second


def heard_until(take: Take, rate: int) -> float:
    return heard_at(heard(take), sound_bytes(take), rate * const.BYTES_PER_SAMPLE)


def log_path(wav: str | Path) -> Path:
    """Where a recorder's stderr goes: next to its WAV, `mic.log`, `mic.1.log`."""
    return Path(wav).with_suffix(".log")


def spawn_take(sample_rate: int, device: str, wav: Path) -> int:
    command = [
        "parecord",
        "--format=s16le",
        f"--rate={sample_rate}",
        "--channels=1",
        "--file-format=wav",
        f"--latency-msec={_LATENCY_MSEC}",
        f"--device={device}",
        str(wav),
    ]
    return spawn_recorder(command, log_path(wav))


type Spawn = Callable[[int, str, Path, float], Take]


@contextlib.contextmanager
def recorders_for_a_session() -> Iterator[Spawn]:
    """Starts recorders, and ends them when the block fails before a session names them: no stop
    would find them, and the microphone would go on being recorded."""
    spawned: list[int] = []

    def spawn(rate: int, device: str, wav: Path, start: float) -> Take:
        pid = spawn_take(rate, device, wav)
        spawned.append(pid)
        return {"path": str(wav), "pid": pid, "born": born(pid), "start": start}

    try:
        yield spawn
    except BaseException:
        end(spawned)
        raise


def process_running(pid: int) -> bool:
    """Whether a recorder process is still running.

    kill(pid, 0) alone cannot tell: a process that has exited stays a zombie until its
    parent reaps it, and kill still succeeds on a zombie. `tapeback start` and the tray
    spawn parecord themselves and never wait() on it, and `tapeback stop` runs in another
    process altogether — so a stopped recorder kept reading as alive, and every stop
    waited out the whole kill timeout before SIGKILLing processes already dead.
    """
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):  # gone, or its pid is another user's by now
        return False
    if not is_zombie(pid):
        return True
    # Exited. Reap it if it is ours; another process's zombie is its parent's to collect.
    reap(pid, os.WNOHANG)
    return False


def reap(pid: int, flags: int) -> None:
    """Collect an exited child of this process, so it does not linger as a zombie.
    A pid that is not our child raises ChildProcessError, which is the expected case for
    `tapeback stop` run against another terminal's recording."""
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, flags)


def is_zombie(pid: int) -> bool:
    """An exited process another parent has not reaped yet."""
    return _stat(pid)[:1] == ["Z"]


def born(pid: int) -> str | None:
    """When a process was started, by the kernel, which counts from the boot, and on which boot;
    None once it has exited. With its pid it names that process and no other, whatever program it
    runs."""
    fields = _stat(pid)
    return f"{_boot_id()}:{fields[22 - 3]}" if fields and fields[0] != "Z" else None


def is_still(pid: int, noted: str | None) -> bool:
    """Whether the process of this pid is the one whose `born` was noted. Earlier versions noted
    the time alone, without the boot."""
    now = born(pid)
    return now is not None and noted in (now, now.rpartition(":")[2])


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:  # a recorder that could not be noted would run on
        return ""


def _stat(pid: int) -> list[str]:
    """What proc_pid_stat(5) says of a process, from field 3 on: its state. Nothing when there is
    no such process. Linux only, as tapeback is."""
    try:
        stat_line = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return []
    # Its name comes before, in brackets: it may hold spaces, and be cut short inside a letter.
    return stat_line.rsplit(b")", 1)[1].decode().split()


def spawn_recorder(command: list[str], log: Path) -> int:
    """Start a parecord and return its pid; its stderr goes to `log`, private to the user.

    No Popen: the recorder outlives any one object here — `tapeback stop` or the tray
    stops it by pid from session.json, and `reap` collects it — and a dropped Popen
    warns that its child still runs. Not a pipe for stderr either: nobody would read it,
    so 64 KiB of messages would block the recorder and the starter's exit would kill it
    with SIGPIPE. A file outlives both, and stays with a session that failed.
    """
    log_fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        return os.posix_spawnp(
            command[0],
            command,
            os.environ,
            file_actions=[
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                (os.POSIX_SPAWN_DUP2, log_fd, 2),
            ],
            # Python ignores these in itself; Popen gives a child the defaults back.
            setsigdef=(signal.SIGPIPE, signal.SIGXFSZ),
        )
    finally:
        os.close(log_fd)


@contextlib.contextmanager
def locked(lock_file: Path) -> Iterator[None]:
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_session(session_file: Path, session: SessionData) -> None:
    """Replace session.json whole: a reader never sees half of it (ADR-022)."""
    partial = session_file.with_name(f".{session_file.name}.partial")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(session, indent=2))
    except OSError as error:  # a full disk, which does not say where
        raise OSError(error.errno, error.strerror, str(session_file)) from error
    os.replace(partial, session_file)


def recorder_runs(take: Take) -> bool:
    """Whether the recorder of a take still runs: a session can outlive it by days (ADR-022), and
    its pid may be another program's by then. Its command line does not tell: for a moment it is
    that of whoever spawned it, and then none until parecord is loaded."""
    if "born" in take:
        return is_still(take["pid"], take["born"])
    try:
        argv = Path(f"/proc/{take['pid']}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return os.fsencode(take["path"]) in argv


def claimed(session: SessionData) -> bool:
    claimant = session.get("stopping")
    return claimant is not None and process_running(claimant)


def end(pids: list[int]) -> None:
    """SIGTERM, then SIGKILL after 5 s."""
    for pid in pids:
        terminate_process(pid)
    wait_and_kill(pids)


def terminate_process(pid: int) -> None:
    """Send SIGTERM to a single process, ignore if already dead."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGTERM)


def wait_and_kill(pids: list[int], timeout: float = 5.0) -> None:
    """Wait for processes to exit, then SIGKILL survivors."""
    alive = set(pids)
    deadline = time.monotonic() + timeout

    while alive and time.monotonic() < deadline:
        alive = {pid for pid in alive if process_running(pid)}
        if alive:
            time.sleep(0.1)

    for pid in alive:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
            # SIGKILL cannot be ignored, so waiting for our own child cannot hang.
            reap(pid, 0)
