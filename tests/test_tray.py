"""System tray tests — state transitions and menu/SNI updates."""

import errno
import json
import os
import shutil
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tapeback import _session
from tapeback.recorder import NoActiveRecording, Recorder, RecordingTooShort
from tests.fake_parecord import WAIT_SECONDS, process_state, wait_until
from tests.fixtures import requires_dbus_next

pytestmark = requires_dbus_next

from tapeback.tray import TrayState, _Shown, build_menu_items  # noqa: E402


def _showing(tray_app, stopping: MagicMock | None = None):
    """What the tray shows: a recording, and the worker that is at its Stop."""
    tray_app._shown = _Shown(MagicMock(), stopping=stopping)
    return tray_app._shown


def _turning_loop(tray_app) -> MagicMock:
    """The tray's loop, which gets to what a worker hands it at once."""
    tray_app._loop = MagicMock()
    tray_app._loop.call_soon_threadsafe.side_effect = lambda then, *args: then(*args)
    return tray_app._loop


# --- Menu layout (pure function) ---


def test_build_menu_items_idle_state():
    """In IDLE state, only Start (and shared items) are visible."""
    items = build_menu_items(TrayState.IDLE)
    by_label = {item.label: item for item in items}
    assert by_label["Start Recording"].visible is True
    assert by_label["Stop Recording"].visible is False
    assert by_label["Processing..."].visible is False


def test_build_menu_items_recording_state():
    """In RECORDING state, only Stop is visible."""
    items = build_menu_items(TrayState.RECORDING)
    by_label = {item.label: item for item in items}
    assert by_label["Start Recording"].visible is False
    assert by_label["Stop Recording"].visible is True
    assert by_label["Processing..."].visible is False


def test_build_menu_items_processing_state():
    """In PROCESSING state, only the disabled Processing item is visible."""
    items = build_menu_items(TrayState.PROCESSING)
    by_label = {item.label: item for item in items}
    assert by_label["Start Recording"].visible is False
    assert by_label["Stop Recording"].visible is False
    assert by_label["Processing..."].visible is True
    assert by_label["Processing..."].enabled is False


def test_build_menu_items_always_has_status_quit_separator():
    items = build_menu_items(TrayState.IDLE)
    labels = [item.label for item in items]
    assert "Status" in labels
    assert "Quit" in labels
    assert any(item.type == "separator" for item in items)


def test_build_menu_items_wires_callbacks():
    start = MagicMock()
    stop = MagicMock()
    items = build_menu_items(TrayState.IDLE, on_start=start, on_stop=stop)
    by_label = {item.label: item for item in items}
    assert by_label["Start Recording"].on_clicked is start
    assert by_label["Stop Recording"].on_clicked is stop


# --- Initial state ---


def test_initial_state_idle(tray_app):
    assert tray_app._state == TrayState.IDLE


def test_tooltip_text_idle(tray_app):
    assert tray_app._tooltip_text() == "Idle"


def test_tooltip_text_processing(tray_app):
    _showing(tray_app, stopping=MagicMock())
    assert tray_app._tooltip_text() == "Processing..."


def test_tooltip_text_recording_includes_session(tray_app):
    tray_app._shown = _Shown(MagicMock(), name="test-meeting")
    assert tray_app._tooltip_text() == "Recording (test-meeting)"


def test_the_tooltip_names_each_recording_the_tray_begins(tray_app, fake_parecord):
    """It was "Recording (unknown)" to the end."""
    clock = SimpleNamespace(now=datetime(2026, 10, 6, 10, 30, tzinfo=UTC))
    tray_app._settings.timezone = "UTC"
    tray_app._recorder = Recorder(clock=lambda: clock.now)

    for name in ("2026-10-06_10-30-00", "2026-10-06_11-00-00"):
        tray_app._on_start()
        tray_app._shown.begun()
        tray_app._poll_recorders()
        tray_app._sni.set_tooltip.assert_called_with("tapeback", f"Recording ({name})")

        tray_app._recorder.stop()
        tray_app._poll_recorders()
        clock.now += timedelta(minutes=30)


# --- Start recording ---


def test_on_start_spawns_thread_when_idle(tray_app):
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_start()
    mock_thread.assert_called_once()
    mock_thread.return_value.start.assert_called_once()
    assert tray_app._state == TrayState.RECORDING
    tray_app._sni.set_icon.assert_called_once_with("media-record-symbolic")


def test_on_start_ignored_when_recording(tray_app):
    _showing(tray_app)
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_start()
    mock_thread.assert_not_called()


def test_on_start_ignored_when_processing(tray_app):
    _showing(tray_app, stopping=MagicMock())
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_start()
    mock_thread.assert_not_called()


def test_do_start_success(tray_app):
    tray_app._shown = _Shown()
    takes = {"monitor": [{"path": "/sessions/daily/monitor.wav"}]}
    tray_app._recorder.start.return_value = {"session_name": "daily", "takes": takes}
    # detect_devices probes pactl on the host; mock it so the test is hermetic
    # (CI runners and minimal containers don't ship pulseaudio-utils).
    with patch("tapeback.tray.detect_devices"):
        tray_app._do_start(tray_app._shown)
    tray_app._recorder.start.assert_called_once_with(tray_app._settings)
    assert tray_app._shown.recorder is tray_app._recorder.of.return_value
    assert tray_app._shown.directory == Path("/sessions/daily")
    assert tray_app._state == TrayState.RECORDING


def test_do_start_failure_resets_to_idle_via_threadsafe(tray_app):
    """Failed _do_start schedules the return to IDLE on the loop."""
    tray_app._shown = _Shown()
    loop = _turning_loop(tray_app)
    tray_app._recorder.start.side_effect = RuntimeError("parecord not found")
    with patch("tapeback.tray.detect_devices"):
        tray_app._do_start(tray_app._shown)
    loop.call_soon_threadsafe.assert_called_once()
    assert tray_app._state == TrayState.IDLE


# --- Stop recording ---


def test_on_stop_spawns_thread_when_recording(tray_app):
    _showing(tray_app)
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_stop()
    mock_thread.assert_called_once()
    assert tray_app._state == TrayState.PROCESSING
    tray_app._sni.set_icon.assert_called_once_with("process-working-symbolic")


def test_a_second_click_while_the_recording_is_starting_leaves_it_shown(tray_app, fake_parecord):
    """A double click on the icon: the tray went idle, and the microphone was recorded on."""
    tray_app._recorder = Recorder()
    workers: list[threading.Thread] = []

    with patch("threading.Thread.start", lambda worker: workers.append(worker)):
        tray_app._on_activate()
        tray_app._on_activate()
        tray_app._poll_recorders()
    for worker in reversed(workers):
        worker.run()

    assert tray_app._recorder.is_recording()
    assert tray_app._state == TrayState.RECORDING


def test_on_stop_ignored_when_idle(tray_app):
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_stop()
    mock_thread.assert_not_called()
    assert tray_app._state == TrayState.IDLE


@pytest.mark.parametrize("click", ["_on_stop", "_on_activate"])
def test_a_second_stop_ignored_when_processing(tray_app, click):
    _showing(tray_app, stopping=MagicMock())
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        getattr(tray_app, click)()
    mock_thread.assert_not_called()
    assert tray_app._state == TrayState.PROCESSING


def test_a_stop_while_the_recording_is_starting_ends_it(tray_app, fake_parecord, monkeypatch):
    """It found none yet, and the microphone was recorded behind an idle tray."""
    tray_app._recorder = Recorder()
    tray_app._loop = MagicMock()
    monkeypatch.setattr("tapeback.tray.detect_devices", lambda _settings: time.sleep(0.3))
    ended = threading.Event()
    tray_app._loop.call_soon_threadsafe.side_effect = lambda *_: ended.set()

    with patch("tapeback.tray.stop_and_process", side_effect=lambda mine, *_, **__: mine.stop()):
        tray_app._on_start()
        tray_app._on_stop()
        assert ended.wait(WAIT_SECONDS)

    assert tray_app._shown.recorder is not None
    assert not tray_app._recorder.is_recording()


def test_a_stop_of_a_recording_that_could_not_start_returns_to_idle(tray_app):
    tray_app._shown = _Shown(stopping=MagicMock())
    loop = _turning_loop(tray_app)
    with patch("tapeback.tray.stop_and_process") as stops:
        tray_app._do_stop_and_process(tray_app._shown)
    stops.assert_not_called()
    loop.call_soon_threadsafe.assert_called_once()
    assert tray_app._state == TrayState.IDLE


def test_a_recording_that_is_being_processed_is_not_taken_for_one_stopped_elsewhere(tray_app):
    _showing(tray_app, stopping=MagicMock()).recorder.is_unfinished.return_value = False

    tray_app._poll_recorders()

    assert tray_app._state == TrayState.PROCESSING


def test_do_stop_and_process_success_returns_to_idle(tray_app):
    shown, loop = _showing(tray_app, stopping=MagicMock()), _turning_loop(tray_app)
    shown.recorder.is_unfinished.return_value = False
    with patch("tapeback.tray.stop_and_process", return_value=Path("/vault/meetings/x.md")):
        tray_app._do_stop_and_process(shown)
    loop.call_soon_threadsafe.assert_called_once()
    assert tray_app._state == TrayState.IDLE


@pytest.mark.parametrize(
    "nothing_to_note",
    [NoActiveRecording("No recording in progress."), RecordingTooShort(Path("/sessions/daily"))],
)
def test_a_stop_with_nothing_to_note_says_so_in_a_line(tray_app, caplog, nothing_to_note):
    with patch("tapeback.tray.stop_and_process", side_effect=nothing_to_note):
        tray_app._do_stop_and_process(_showing(tray_app, stopping=MagicMock()))

    (line,) = caplog.records
    assert (line.levelname, line.getMessage()) == ("WARNING", str(nothing_to_note))
    assert line.exc_info is None


def test_do_stop_and_process_failure_returns_to_idle(tray_app):
    shown, loop = _showing(tray_app, stopping=MagicMock()), _turning_loop(tray_app)
    shown.recorder.is_unfinished.return_value = False
    with patch("tapeback.tray.stop_and_process", side_effect=RuntimeError("transcription failed")):
        tray_app._do_stop_and_process(shown)
    loop.call_soon_threadsafe.assert_called_once()
    assert tray_app._state == TrayState.IDLE


@pytest.mark.parametrize("why", ["a full disk", "another stop is at it"])
def test_a_stop_that_has_not_ended_the_recording_leaves_it_shown(
    tray_app, fake_parecord, monkeypatch, why
):
    """The tray was idle while the microphone was recorded on, and its Quit left it so: the other
    stop may be given up with Ctrl+C."""
    words = []
    tray_app._loop = SimpleNamespace(call_soon_threadsafe=lambda do, *of: words.append((do, of)))

    def the_tray_hears_of_it():
        assert wait_until(lambda: bool(words))
        then, args = words.pop()
        then(*args)

    tray_app._recorder = Recorder()
    monkeypatch.setattr("tapeback.tray.stop_and_process", lambda mine, *_, **__: mine.stop())
    tray_app._on_start()
    tray_app._shown.begun()
    session_file = tray_app._recorder.session_file
    in_progress = session_file.read_text()

    with monkeypatch.context() as broken:
        if why == "a full disk":
            full = OSError(errno.ENOSPC, "No space left on device")
            broken.setattr(_session, "write_session", MagicMock(side_effect=full))
        else:
            claimed = {**json.loads(in_progress), "stopping": os.getppid()}
            session_file.write_text(json.dumps(claimed))
        tray_app._on_stop()
        the_tray_hears_of_it()
    assert tray_app._state == TrayState.RECORDING
    tray_app._sni.set_icon.assert_called_with("media-record-symbolic")
    name = json.loads(in_progress)["session_name"]
    tray_app._sni.set_tooltip.assert_called_with("tapeback", f"Recording ({name})")

    session_file.write_text(in_progress)
    tray_app._on_stop()
    the_tray_hears_of_it()
    assert tray_app._state == TrayState.IDLE
    assert not tray_app._recorder.is_unfinished()


# --- Quit ---


def test_quit_during_recording_stops_recorder(fake_parecord, tray_app, caplog):
    tray_app._recorder = Recorder()
    tray_app._on_start()
    tray_app._shown.begun()
    assert wait_until(lambda: len(fake_parecord()) == 2)
    session = tray_app._recorder.get_session_info()
    assert session is not None
    directory = _session.directory(session)
    tray_app._loop = MagicMock()
    import asyncio  # noqa: PLC0415

    tray_app._stopped = asyncio.Event()
    with caplog.at_level("INFO", logger="tapeback.tray"):
        tray_app._on_quit()
    assert [process_state(call.pid) for call in fake_parecord()] == [None, None]
    tray_app._loop.call_soon_threadsafe.assert_called_once()
    # The session that was kept, not just the root it lives under.
    assert (
        "Recording stopped on quit. The recording is kept. To make its note, run "
        f"`tapeback process {directory}`."
    ) in caplog.text
    assert sorted(path.name for path in directory.glob("*.wav")) == ["mic.wav", "monitor.wav"]


@pytest.mark.parametrize("after", ["the start", "a stop", "a stop at its recorders"])
def test_quit_right_after_the_recording_has_begun_ends_it(
    tray_app, fake_parecord, monkeypatch, after
):
    """Its recorders went on, with no tray to show them: they were spawned after the quit, or a
    Stop was still asking what they are as the tray was gone."""
    tray_app._recorder = Recorder()
    monkeypatch.setattr("tapeback.tray.detect_devices", lambda _settings: time.sleep(0.3))
    spawn, asks, pids = _session.spawn_take, _session.recorder_runs, []
    monkeypatch.setattr(_session, "spawn_take", lambda *take: pids.append(spawn(*take)) or pids[-1])
    at_its_recorders = threading.Event()

    def recorder_runs(take):
        at_its_recorders.set()
        time.sleep(0.3)
        return asks(take)

    monkeypatch.setattr(_session, "recorder_runs", recorder_runs)

    with patch("tapeback.tray.stop_and_process", side_effect=lambda mine, *_, **__: mine.stop()):
        tray_app._on_start()
        if after != "the start":
            tray_app._on_stop()
        if after == "a stop at its recorders":
            assert at_its_recorders.wait(WAIT_SECONDS)
        tray_app._on_quit()

    assert [process_state(pid) for pid in pids] == [None, None]
    assert not tray_app._recorder.is_unfinished()


def test_quit_does_not_wait_for_a_start_that_hangs(tray_app, monkeypatch):
    """The sound server does not answer."""
    answers = threading.Event()
    monkeypatch.setattr("tapeback.tray._STARTS_IN_SECONDS", 0.05)
    monkeypatch.setattr("tapeback.tray.detect_devices", lambda _: answers.wait(WAIT_SECONDS))
    tray_app._on_start()

    tray_app._on_quit()

    assert tray_app._shown.starting.is_alive()
    answers.set()


def test_quit_while_idle_does_not_stop_recorder(tray_app):
    tray_app._loop = MagicMock()
    import asyncio  # noqa: PLC0415

    tray_app._stopped = asyncio.Event()
    tray_app._on_quit()
    tray_app._recorder.stop.assert_not_called()


@pytest.mark.parametrize(
    ("at_its_recorders", "runs", "patience"),
    [
        pytest.param(False, True, 10.0, id="the note is being made"),
        pytest.param(True, False, 10.0, id="the stop has failed"),
        pytest.param(True, True, 0.0, id="the stop hangs"),
    ],
)
def test_quit_during_processing_neither_waits_nor_stops_the_recorder(
    tray_app, monkeypatch, at_its_recorders, runs, patience
):
    monkeypatch.setattr("tapeback.tray._STOPS_IN_SECONDS", patience)
    monkeypatch.setattr(time, "sleep", lambda _seconds: pytest.fail("the quit waits"))
    shown = _showing(tray_app, stopping=MagicMock())
    shown.recorder.is_unfinished.return_value = at_its_recorders
    shown.recorder.get_session_info.return_value = None
    shown.stopping.is_alive.return_value = runs

    tray_app._on_quit()

    shown.recorder.stop.assert_not_called()


@pytest.mark.parametrize("has_its_note", [False, True], ids=["before the note", "in the summary"])
def test_quit_before_the_note_is_made_says_how_to_make_it(
    tray_app, recording_started, caplog, has_its_note
):
    """Nobody else would: the tray has no terminal, and its work ends with it."""
    recording_started("daily")
    tray_app._recorder = Recorder()
    tray_app._find_recording()
    directory = _session.directory(Recorder().stop())
    tray_app._shown.stopping = MagicMock()
    if has_its_note:
        shutil.rmtree(directory)

    tray_app._on_quit()

    line = "The note of daily is not finished. The recording is kept. To make its note, run "
    warned = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert warned == ([] if has_its_note else [f"{line}`tapeback process {directory}`."])


# --- What is shown goes to SNI + Menu ---


@pytest.mark.parametrize(
    ("shown", "icon", "tooltip", "offers"),
    [
        (None, "audio-input-microphone-symbolic", "Idle", "Start Recording"),
        (_Shown(), "media-record-symbolic", "Recording (unknown)", "Stop Recording"),
        (
            _Shown(stopping=MagicMock()),
            "process-working-symbolic",
            "Processing...",
            "Processing...",
        ),
    ],
)
def test_what_is_shown_sets_icon_tooltip_and_menu(tray_app, shown, icon, tooltip, offers):
    tray_app._show(shown)

    tray_app._sni.set_icon.assert_called_once_with(icon)
    tray_app._sni.set_tooltip.assert_called_once_with("tapeback", tooltip)
    ((items,), _) = tray_app._menu.replace_items.call_args
    assert [item.label for item in items if item.visible] == [offers, "", "Status", "Quit"]
