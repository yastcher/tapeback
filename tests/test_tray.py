"""System tray tests — state transitions and menu/SNI updates."""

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

from tapeback.tray import TrayState, build_menu_items  # noqa: E402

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
    tray_app._state = TrayState.PROCESSING
    assert tray_app._tooltip_text() == "Processing..."


def test_tooltip_text_recording_includes_session(tray_app):
    tray_app._state = TrayState.RECORDING
    tray_app._recording = MagicMock()
    tray_app._recording.get_session_info.return_value = {"session_name": "test-meeting"}
    assert tray_app._tooltip_text() == "Recording (test-meeting)"


def test_the_tooltip_names_each_recording_the_tray_begins(tray_app, fake_parecord):
    """It was "Recording (unknown)" to the end."""
    clock = SimpleNamespace(now=datetime(2026, 10, 6, 10, 30, tzinfo=UTC))
    tray_app._settings.timezone = "UTC"
    tray_app._recorder = Recorder(clock=lambda: clock.now)

    for name in ("2026-10-06_10-30-00", "2026-10-06_11-00-00"):
        tray_app._on_start()
        tray_app._starting.join()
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


def test_on_start_ignored_when_recording(tray_app):
    tray_app._state = TrayState.RECORDING
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_start()
    mock_thread.assert_not_called()


def test_on_start_ignored_when_processing(tray_app):
    tray_app._state = TrayState.PROCESSING
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_start()
    mock_thread.assert_not_called()


def test_do_start_success(tray_app):
    tray_app._state = TrayState.RECORDING
    tray_app._recorder.start.return_value = {"session_name": "2026-05-21_10-00-00"}
    # detect_devices probes pactl on the host; mock it so the test is hermetic
    # (CI runners and minimal containers don't ship pulseaudio-utils).
    with patch("tapeback.tray.detect_devices"):
        tray_app._do_start()
    tray_app._recorder.start.assert_called_once_with(tray_app._settings)
    assert tray_app._state == TrayState.RECORDING


def test_do_start_failure_resets_to_idle_via_threadsafe(tray_app):
    """Failed _do_start schedules an IDLE state update on the loop."""
    tray_app._state = TrayState.RECORDING
    tray_app._loop = MagicMock()  # pretend an asyncio loop is running
    tray_app._recorder.start.side_effect = RuntimeError("parecord not found")
    with patch("tapeback.tray.detect_devices"):
        tray_app._do_start()
    tray_app._loop.call_soon_threadsafe.assert_called_once()
    args = tray_app._loop.call_soon_threadsafe.call_args.args
    assert args[1] == TrayState.IDLE


# --- Stop recording ---


def test_on_stop_spawns_thread_when_recording(tray_app):
    tray_app._state = TrayState.RECORDING
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_stop()
    mock_thread.assert_called_once()
    assert tray_app._state == TrayState.PROCESSING


def test_a_second_click_while_the_recording_is_starting_leaves_it_shown(tray_app, fake_parecord):
    """A double click on the icon: the tray went idle, and the microphone was recorded on."""
    tray_app._recorder = Recorder()
    tray_app._recording = MagicMock()  # an earlier one
    workers: list[threading.Thread] = []

    with patch("threading.Thread.start", lambda worker: workers.append(worker)):
        tray_app._on_activate()
        tray_app._on_activate()
        tray_app._poll_recorders()
    for worker in reversed(workers):
        worker.run()

    assert tray_app._recorder.is_recording()
    assert tray_app._state == TrayState.RECORDING


@pytest.mark.parametrize("state", [TrayState.IDLE, TrayState.PROCESSING])
def test_on_stop_ignored_when_not_recording(tray_app, state):
    tray_app._state = state
    with patch("tapeback.tray.threading.Thread") as mock_thread:
        tray_app._on_stop()
    mock_thread.assert_not_called()
    assert tray_app._state == state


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

    assert tray_app._recording is not None
    assert not tray_app._recorder.is_recording()


def test_a_stop_of_a_recording_that_could_not_start_returns_to_idle(tray_app):
    tray_app._loop = MagicMock()
    with patch("tapeback.tray.stop_and_process") as stops:
        tray_app._do_stop_and_process()
    stops.assert_not_called()
    tray_app._loop.call_soon_threadsafe.assert_called_once_with(
        tray_app._update_state, TrayState.IDLE
    )


def test_a_recording_that_is_being_processed_is_not_taken_for_one_stopped_elsewhere(tray_app):
    tray_app._state = TrayState.PROCESSING
    tray_app._recording = MagicMock()
    tray_app._recording.is_unfinished.return_value = False

    tray_app._poll_recorders()

    assert tray_app._state == TrayState.PROCESSING


def test_do_stop_and_process_success_returns_to_idle(tray_app):
    tray_app._state = TrayState.PROCESSING
    tray_app._recording = MagicMock()
    tray_app._loop = MagicMock()
    with patch("tapeback.tray.stop_and_process", return_value=Path("/vault/meetings/x.md")):
        tray_app._do_stop_and_process()
    tray_app._loop.call_soon_threadsafe.assert_called_once()
    args = tray_app._loop.call_soon_threadsafe.call_args.args
    assert args[1] == TrayState.IDLE


@pytest.mark.parametrize(
    "nothing_to_note",
    [NoActiveRecording("No recording in progress."), RecordingTooShort(Path("/sessions/daily"))],
)
def test_a_stop_with_nothing_to_note_says_so_in_a_line(tray_app, caplog, nothing_to_note):
    tray_app._recording = MagicMock()
    with patch("tapeback.tray.stop_and_process", side_effect=nothing_to_note):
        tray_app._do_stop_and_process()

    (line,) = caplog.records
    assert (line.levelname, line.getMessage()) == ("WARNING", str(nothing_to_note))
    assert line.exc_info is None


def test_do_stop_and_process_failure_returns_to_idle(tray_app):
    tray_app._state = TrayState.PROCESSING
    tray_app._recording = MagicMock()
    tray_app._loop = MagicMock()
    with patch("tapeback.tray.stop_and_process", side_effect=RuntimeError("transcription failed")):
        tray_app._do_stop_and_process()
    tray_app._loop.call_soon_threadsafe.assert_called_once()
    args = tray_app._loop.call_soon_threadsafe.call_args.args
    assert args[1] == TrayState.IDLE


# --- Quit ---


def test_quit_during_recording_stops_recorder(fake_parecord, tray_app, caplog):
    tray_app._recorder = Recorder()
    tray_app._state = TrayState.RECORDING
    tray_app._do_start()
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
    assert f"Recording stopped on quit, files preserved in {directory}/" in caplog.text
    assert sorted(path.name for path in directory.glob("*.wav")) == ["mic.wav", "monitor.wav"]


@pytest.mark.parametrize("stop_first", [False, True])
def test_quit_while_the_recording_is_starting_ends_it(
    tray_app, fake_parecord, monkeypatch, stop_first
):
    """Its recorders went on, with no tray to show them: they were spawned after the quit, or a
    Stop was still asking what they are as the tray was gone."""
    tray_app._recorder = Recorder()
    monkeypatch.setattr("tapeback.tray.detect_devices", lambda _settings: time.sleep(0.3))
    spawn, asks, pids = _session.spawn_take, _session.records_into, []
    monkeypatch.setattr(_session, "spawn_take", lambda *take: pids.append(spawn(*take)) or pids[-1])
    monkeypatch.setattr(_session, "records_into", lambda *of: time.sleep(0.3) or asks(*of))

    with patch("tapeback.tray.stop_and_process", side_effect=lambda mine, *_, **__: mine.stop()):
        tray_app._on_start()
        if stop_first:
            tray_app._on_stop()
        tray_app._on_quit()

    assert [process_state(pid) for pid in pids] == [None, None]
    assert not tray_app._recorder.is_unfinished()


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
    tray_app._state = TrayState.PROCESSING
    tray_app._recording, tray_app._stopping = MagicMock(), MagicMock()
    tray_app._recording.is_unfinished.return_value = at_its_recorders
    tray_app._recording.get_session_info.return_value = None
    tray_app._stopping.is_alive.return_value = runs

    tray_app._on_quit()

    tray_app._recording.stop.assert_not_called()


# --- _update_state pushes to SNI + Menu ---


def test_update_state_sets_icon_tooltip_and_refreshes_menu(tray_app):
    tray_app._update_state(TrayState.RECORDING)
    tray_app._sni.set_icon.assert_called_once_with("media-record-symbolic")
    tray_app._sni.set_tooltip.assert_called_once()
    tray_app._menu.replace_items.assert_called_once()
