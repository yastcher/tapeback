"""`parecord` faked at its boundary, and how a test watches the processes it starts.

The fixtures that put it on PATH live in tests/fixtures.py; this module holds what they
run, so that file stays under its line cap.
"""

import contextlib
import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# `parecord` as tapeback meets it: called with --device=... and an output path, it writes
# a WAV there and records until SIGTERM. Each call logs its PID, its device and the mode
# of the directory it was told to write into — after the audio is in place, so a logged
# call is a recorder that has captured something. The trap comes first: bash runs it
# only between commands, so a SIGTERM during the copy still leaves a whole file. The
# loop rather than one long `sleep`, which as a background job would outlive the script.
# The n-th recorder of a device (from 0) writes `<device>.<n>.wav` if the test made one,
# and dies once it is logged if `<device>.<n>` is in FAKE_PARECORD_DIE. SIGINT ends it
# as the terminal's Ctrl+C ends the real one.
_PARECORD = """#!/usr/bin/env bash
trap 'exit 0' TERM
trap 'exit 130' INT
device="" out=""
for arg in "$@"; do
  case "$arg" in
    --device=*) device="${arg#--device=}" ;;
    -*) ;;
    *) out="$arg" ;;
  esac
done
n=0
[ -f "$FAKE_PARECORD_LOG" ] && n=$(grep -c " $device " "$FAKE_PARECORD_LOG")
audio="$FAKE_PARECORD_AUDIO/$device.$n.wav"
[ -f "$audio" ] || audio="$FAKE_PARECORD_AUDIO/$device.wav"
cp "$audio" "$out"
printf 'fake parecord recording %s\\n' "$device" >&2
printf '%s %s %s\\n' "$$" "$device" "$(stat -c %a "$(dirname "$out")")" >> "$FAKE_PARECORD_LOG"
case " ${FAKE_PARECORD_DIE:-} " in
  *" $device.$n "*) printf 'Stream error: Connection terminated\\n' >&2; exit 1 ;;
esac
while :; do sleep 0.05; done
"""

# `pactl` beside it: no test asks the developer's own sound server. It answers `info` with
# FAKE_PACTL_INFO, and fails at everything else, as without a server.
_PACTL = """#!/usr/bin/env bash
[ "$*" = "-f json info" ] && [ -n "${FAKE_PACTL_INFO:-}" ] || exit 1
printf '%s' "$FAKE_PACTL_INFO"
"""
SCRIPTS = {"parecord": _PARECORD, "pactl": _PACTL}

# How long the simulated meeting may take to get its recorders writing, a restarted one
# included. Only says when to give up, and is never asserted on: a state reached in
# milliseconds takes a busy machine many seconds, the start of `tapeback` in a process of its own.
WAIT_SECONDS = 30.0


@dataclass(frozen=True)
class ParecordCall:
    pid: int
    device: str
    dir_mode: str


Calls = Callable[[], list[ParecordCall]]


def read_calls(log: Path) -> list[ParecordCall]:
    lines = log.read_text().splitlines() if log.exists() else []
    return [ParecordCall(int(pid), device, mode) for pid, device, mode in map(str.split, lines)]


def kill_leftovers(script: Path) -> None:
    """Kill every recorder this process still has: one started a moment before its test ended,
    or failed, has not logged itself yet, and would run for ever."""
    for process in Path("/proc").glob("[0-9]*"):
        try:
            parent = (process / "stat").read_text().rsplit(")", 1)[1].split()[1]
            command = (process / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(parent) == os.getpid() and os.fsencode(script) in command:
            os.kill(int(process.name), signal.SIGKILL)
            os.waitpid(int(process.name), 0)


def process_state(pid: int) -> str | None:
    """The kernel's one-letter state for a process (R, S, Z, ...); None once it is gone,
    reaped included. A zombie is "Z": exited, but its parent has not collected it."""
    try:
        stat_line = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        # ProcessLookupError: reaped between opening the file and reading it.
        return None
    # The state follows the command name, which is parenthesised and may hold spaces.
    return stat_line.rsplit(")", 1)[1].split()[0]


def gone(pid: int) -> bool:
    return process_state(pid) in (None, "Z")


def wait_until(condition: Callable[[], bool], sleep: Callable[[float], None] = time.sleep) -> bool:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition() and time.monotonic() < deadline:
        sleep(0.01)
    return condition()


def interrupt(
    calls: Calls, after_recorders: int, *, ends_recorders: bool = False, polls_after: int = 0
) -> Callable[[float], None]:
    """A `time.sleep` for `tapeback start`'s wait loop that raises Ctrl+C's
    KeyboardInterrupt once `after_recorders` recorders are logged, and polls until then.
    `polls_after` more polls first: the loop then reads what the last recorder wrote."""
    real_sleep = time.sleep
    # From the first poll, not from here: a test may import torch in between, for seconds.
    deadline: list[float] = []
    polls_left = [polls_after]

    def _sleep(_seconds: float) -> None:
        deadline[:] = deadline or [time.monotonic() + WAIT_SECONDS]
        if len(calls()) < after_recorders:
            if time.monotonic() > deadline[0]:
                raise TimeoutError(f"{len(calls())} of {after_recorders} recorders have started")
            real_sleep(0.01)
            return
        if polls_left[0]:
            polls_left[0] -= 1
            return
        if ends_recorders:
            pids = [call.pid for call in calls()]
            for pid in pids:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGINT)
            wait_until(lambda: all(map(gone, pids)), real_sleep)
        raise KeyboardInterrupt

    return _sleep


def wait_for_deaths(calls: Calls) -> None:
    """Until both first recorders are logged and those meant to die are gone."""
    wait_until(lambda: len(calls()) >= 2)
    dying = os.environ.get("FAKE_PARECORD_DIE", "").split()
    pids = [call.pid for call in calls() if f"{call.device}.0" in dying]
    if not wait_until(lambda: all(map(gone, pids))):
        raise TimeoutError(f"recorders {pids} meant to die are still running")
