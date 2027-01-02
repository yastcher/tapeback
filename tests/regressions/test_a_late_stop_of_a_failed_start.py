"""Regression: a Stop asked for while a start was failing reached the next recording (ADR-022).

The start failed and the tray was idle, so the next one could begin before the thread of that Stop
got the processor. It asked the tray what was being recorded, and ended the next recording. Or it
found nothing, and its word that it was over made the tray idle while the microphone was recorded.
"""

import threading
from collections.abc import Callable
from functools import partial
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tapeback.recorder import Recorder
from tests.fixtures import requires_dbus_next


@pytest.fixture
def behind(tray_app, monkeypatch):
    """What the tray has begun and not got to: `behind.workers`, each of which gets to its work
    when somebody waits for it, and `behind.words`, what they have sent to its loop."""
    behind = SimpleNamespace(workers=[], words=[])

    class Worker(threading.Thread):
        def start(self) -> None:
            behind.workers.append(self)

        def join(self, timeout: float | None = None) -> None:
            if self.ident is None:
                super().start()
            super().join(timeout)

    def call_soon_threadsafe(then: Callable[..., None], *args: object) -> None:
        behind.words.append(partial(then, *args))

    monkeypatch.setattr("tapeback.tray.threading.Thread", Worker)
    tray_app._loop = SimpleNamespace(call_soon_threadsafe=call_soon_threadsafe)
    return behind


# What is left once the start has failed, and what each step comes after.
AFTER = {
    "the tray hears of the start": (),
    "the stop works": (),
    "the tray hears of the stop": ("the tray hears of the start", "the stop works"),
    "click": ("the tray hears of the start",),
    "the next begins": ("click",),
}
ORDERS = [
    order
    for order in permutations(AFTER)
    if all(order.index(first) < order.index(step) for step in AFTER for first in AFTER[step])
]


@requires_dbus_next
@pytest.mark.parametrize("order", ORDERS, ids=", ".join)
@pytest.mark.usefixtures("fake_parecord")
def test_the_next_recording_goes_on_and_is_shown(tray_app, behind, monkeypatch, order):
    """In every order there is."""
    tray_app._recorder = Recorder()
    answers = MagicMock(side_effect=[RuntimeError("Connection refused"), ("monitor", "mic")])
    monkeypatch.setattr("tapeback.recorder.detect_devices", answers)
    monkeypatch.setattr("tapeback.tray.stop_and_process", lambda mine, *_, **__: mine.stop())
    tray_app._on_start()
    tray_app._on_stop()
    failing, stop = behind.workers
    failing.join()

    happens = {
        "the tray hears of the start": lambda: behind.words.pop(0)(),
        "the stop works": stop.join,
        "the tray hears of the stop": lambda: behind.words.pop(0)(),
        "click": tray_app._on_start,
        "the next begins": lambda: behind.workers[2].join(),
    }
    for step in order:
        happens[step]()

    assert Recorder().is_recording()
    assert tray_app._state.name == "RECORDING"
