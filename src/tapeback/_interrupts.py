"""What ends a command before its time: Ctrl+C, a closed terminal, a kill (ADR-022)."""

import contextlib
import signal
import threading
from collections.abc import Callable, Iterator
from types import FrameType
from typing import NoReturn


@contextlib.contextmanager
def ends_cleanly() -> Iterator[None]:
    """For a whole command. A closed terminal and a kill end it as an exception does, or its models
    would go on without it, and a meeting's sound would stay where it was worked on."""
    with _answered(signal.SIGTERM, _end), _answered(signal.SIGHUP, _end):
        yield


def _end(signum: int, _frame: FrameType | None) -> NoReturn:
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def interrupts_held() -> Iterator[None]:
    """Hold a Ctrl+C until the block ends: a recorder spawned inside it must reach
    session.json, or no stop would ever end it."""
    held: list[int] = []
    with _answered(signal.SIGINT, lambda signum, _frame: held.append(signum)):
        yield
    if held:
        raise KeyboardInterrupt


@contextlib.contextmanager
def _answered(signum: int, answer: Callable[[int, FrameType | None], object]) -> Iterator[None]:
    """Not in another thread, since only the main one gets signals, and not where the signal is
    ignored, under `nohup` for one."""
    before = signal.getsignal(signum)
    if threading.current_thread() is not threading.main_thread() or before is signal.SIG_IGN:
        yield
        return
    signal.signal(signum, answer)
    try:
        yield
    finally:
        signal.signal(signum, before)
