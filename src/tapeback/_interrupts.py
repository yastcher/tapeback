"""What ends a command before its time: Ctrl+C, a closed terminal, a kill (ADR-022).

Ctrl+C is a KeyboardInterrupt between any two lines. Where one would lose something, the work holds
it, and lets it in at the steps it may end.
"""

import contextlib
import math
import signal
import threading
import time
from collections.abc import Callable, Iterator
from types import FrameType
from typing import NoReturn

# Ctrl+C held for a moment, pressed twice by accident, or again by somebody not sure of it.
ONE_PRESS_SECONDS = 2.0


@contextlib.contextmanager
def ends_as_asked() -> Iterator[None]:
    """For a whole command. Ctrl+C right after one that was answered is the same press. It is told
    by that one and not by the last, so whoever goes on pressing gets through. A closed terminal and
    a kill end the command as an exception does, or its models would go on without it, and a
    meeting's sound would stay where it was worked on."""
    answered = -math.inf

    def press(_signum: int, _frame: FrameType | None) -> None:
        nonlocal answered
        now = time.monotonic()
        if now - answered >= ONE_PRESS_SECONDS:
            answered = now
            raise KeyboardInterrupt

    with (
        _answered(signal.SIGINT, press),
        _answered(signal.SIGTERM, _end),
        _answered(signal.SIGHUP, _end),
    ):
        yield


def _end(signum: int, _frame: FrameType | None) -> NoReturn:
    raise SystemExit(128 + signum)


class _Held:
    """Takes the KeyboardInterrupt of whoever answers Ctrl+C until now."""

    def __init__(self) -> None:
        now = signal.getsignal(signal.SIGINT)
        self.answer = signal.default_int_handler if now is None or isinstance(now, int) else now
        self.came = False

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        try:
            self.answer(signum, frame)
        except KeyboardInterrupt:
            self.came = True


@contextlib.contextmanager
def interrupts_held() -> Iterator[None]:
    """Hold a Ctrl+C until the block ends, or until a step in it lets it in."""
    held = _Held()
    with _answered(signal.SIGINT, held):
        yield
    if held.came:
        raise KeyboardInterrupt


@contextlib.contextmanager
def interrupts_let_in() -> Iterator[None]:
    """Within what holds it, a step that Ctrl+C may end, one that came before the step too."""
    held = signal.getsignal(signal.SIGINT)
    if not isinstance(held, _Held) or threading.current_thread() is not threading.main_thread():
        yield
        return
    with _answered(signal.SIGINT, held.answer):
        if held.came:
            held.came = False
            raise KeyboardInterrupt
        yield


type _Answer = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


@contextlib.contextmanager
def _answered(signum: int, answer: _Answer) -> Iterator[None]:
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
