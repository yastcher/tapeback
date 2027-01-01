"""Regression: two `tapeback start` at once, a hotkey pressed twice, both recorded (ADR-022).

Each looked for a recording in progress, found none and started its recorders. The session was
the second one's, so a stop ended that one alone, and the microphone went on being recorded.
"""

import os
import threading
from pathlib import Path

from tapeback import recorder as recorder_module
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests.fake_parecord import gone, wait_until


def test_the_second_start_is_refused_and_a_stop_leaves_nothing_recording(
    fake_parecord, vault_env, monkeypatch
):
    found = recorder_module.detect_devices
    both_looked = threading.Barrier(2, timeout=5)

    def found_when_the_other_start_has_looked_too(settings):
        both_looked.wait()
        return found(settings)

    monkeypatch.setattr(
        recorder_module, "detect_devices", found_when_the_other_start_has_looked_too
    )
    outcomes: list[str] = []

    def start() -> None:
        try:
            session = Recorder().start(Settings(vault_path=vault_env), "daily")
            outcomes.append(session["session_name"])
        except RuntimeError as refused:
            outcomes.append(str(refused))

    starts = [threading.Thread(target=start) for _ in range(2)]
    for thread in starts:
        thread.start()
    for thread in starts:
        thread.join()

    assert sorted(outcomes) == [
        "Recording already in progress. Run 'tapeback stop' to finish it first.",
        "daily",
    ]
    assert wait_until(lambda: len(fake_parecord()) == 2)
    Recorder().stop()
    assert all(gone(call.pid) for call in fake_parecord())
    sessions = Path(os.environ["XDG_STATE_HOME"]) / "tapeback" / "sessions"
    assert [path.name for path in sessions.iterdir()] == ["daily"]
