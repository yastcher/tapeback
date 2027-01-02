"""System tray icon for tapeback — pure-Python SNI implementation."""

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from dbus_next import BusType
from dbus_next.aio import MessageBus

from tapeback import _session, const
from tapeback._dbusmenu import MENU_OBJECT_PATH, DBusMenu, MenuItem
from tapeback._errors import TapebackError
from tapeback._lazy import speech_model_lacks
from tapeback._recorder_watch import RecorderWatch
from tapeback._sni import SNI_OBJECT_PATH, StatusNotifierItem, register_with_watcher
from tapeback._stopped import stop_and_process
from tapeback._tray_env import TrayEnv, detect_tray_env
from tapeback.recorder import NoActiveRecording, Recorder, RecordingTooShort, detect_devices
from tapeback.settings import Settings, get_settings

logger = logging.getLogger(__name__)

# How long a quit waits for a recording still starting: finding the devices takes a second or two.
_STARTS_IN_SECONDS = 5.0
# And for a Stop asked for a moment before it: longer than recorders are given before a kill.
_STOPS_IN_SECONDS = 10.0


class TrayState(Enum):
    IDLE = auto()
    RECORDING = auto()
    PROCESSING = auto()


# Freedesktop-standard theme icon names — present on every modern icon theme.
_STATE_ICONS: dict[TrayState, str] = {
    TrayState.IDLE: "audio-input-microphone-symbolic",
    TrayState.RECORDING: "media-record-symbolic",
    TrayState.PROCESSING: "process-working-symbolic",
}

# Stable menu IDs referenced by DBusMenu.Event handler.
_ID_START = 1
_ID_STOP = 2
_ID_PROCESSING = 3
_ID_SEP = 4
_ID_STATUS = 5
_ID_QUIT = 6


def build_menu_items(
    state: TrayState,
    on_start: Callable[[], None] | None = None,
    on_stop: Callable[[], None] | None = None,
    on_status: Callable[[], None] | None = None,
    on_quit: Callable[[], None] | None = None,
) -> list[MenuItem]:
    """Pure layout for current state — extracted so it can be unit-tested."""
    return [
        MenuItem(
            id=_ID_START,
            label="Start Recording",
            visible=(state == TrayState.IDLE),
            on_clicked=on_start,
        ),
        MenuItem(
            id=_ID_STOP,
            label="Stop Recording",
            visible=(state == TrayState.RECORDING),
            on_clicked=on_stop,
        ),
        MenuItem(
            id=_ID_PROCESSING,
            label="Processing...",
            enabled=False,
            visible=(state == TrayState.PROCESSING),
        ),
        MenuItem(id=_ID_SEP, type="separator"),
        MenuItem(id=_ID_STATUS, label="Status", on_clicked=on_status),
        MenuItem(id=_ID_QUIT, label="Quit", on_clicked=on_quit),
    ]


@dataclass(eq=False)
class _Shown:
    """A recording the tray shows, from the click that starts it, or from the run of the tray that
    finds it, until it is over; a start that fails is one too. Each worker keeps the one it was
    asked about: by the time it gets to work the tray may show the next (ADR-022)."""

    recorder: Recorder | None = None  # None while it is starting, and when it could not
    name: str = "unknown"
    directory: Path = Path()
    starting: threading.Thread | None = None
    stopping: threading.Thread | None = None
    watch: RecorderWatch | None = None  # of one the tray has begun

    def begun(self, timeout: float | None = None) -> Recorder | None:
        """Its recorder, once it has begun; None when it could not."""
        if self.recorder is None and self.starting is not None:
            self.starting.join(timeout)
        return self.recorder


class TrayApp:
    """SNI-driven tray app — replaces the old pystray implementation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._recorder = Recorder()
        # Changed from the loop thread alone.
        self._shown: _Shown | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopped: asyncio.Event | None = None
        self._sni: StatusNotifierItem | None = None
        self._menu: DBusMenu | None = None
        self._bus: MessageBus | None = None

    def run(self) -> None:
        """Blocking entry point — runs the asyncio loop until Quit fires."""
        asyncio.run(self._run_async())

    async def _run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stopped = asyncio.Event()

        self._find_recording()
        self._menu = DBusMenu(self._current_menu_items())
        self._sni = StatusNotifierItem(
            app_id="tapeback",
            title="tapeback",
            menu_path=MENU_OBJECT_PATH,
        )
        self._sni.set_icon(_STATE_ICONS[self._state])
        self._sni.set_tooltip("tapeback", self._tooltip_text())
        self._sni.set_callbacks(on_activate=self._on_activate)

        self._bus = await MessageBus(bus_type=BusType.SESSION).connect()
        self._bus.export(SNI_OBJECT_PATH, self._sni)
        self._bus.export(MENU_OBJECT_PATH, self._menu)

        unique_name = self._bus.unique_name
        if unique_name is None:
            # connect() should always populate this; if it didn't, we have no
            # name to register and the tray is unreachable anyway.
            raise RuntimeError("D-Bus connect returned without a unique name")
        try:
            await register_with_watcher(self._bus, unique_name)
            logger.info("Tray registered with StatusNotifierWatcher")
        except Exception:
            logger.exception("Failed to register with StatusNotifierWatcher")
            logger.warning(
                "Tray will not appear. On GNOME install "
                "gnome-shell-extension-appindicator and re-login."
            )

        watching = asyncio.create_task(self._watch_recorders())
        await self._stopped.wait()
        watching.cancel()
        self._bus.disconnect()

    def _find_recording(self) -> None:
        """Show the recording that is in progress as the tray is run."""
        if session := self._recorder.get_session_info():
            directory = _session.directory(session)
            self._shown = _Shown(self._recorder.of(session), session["session_name"], directory)

    # --- menu / state ---------------------------------------------------------

    @property
    def _state(self) -> TrayState:
        if self._shown is None:
            return TrayState.IDLE
        return TrayState.PROCESSING if self._shown.stopping else TrayState.RECORDING

    def _current_menu_items(self) -> list[MenuItem]:
        return build_menu_items(
            self._state,
            on_start=self._on_start,
            on_stop=self._on_stop,
            on_status=self._on_status,
            on_quit=self._on_quit,
        )

    def _tooltip_text(self) -> str:
        shown = self._shown
        if shown is None:
            return "Idle"
        if shown.stopping:
            return "Processing..."
        lost = shown.watch.lost if shown.watch else []
        if lost:
            verb = "is" if len(lost) == 1 else "are"
            return f"Recording ({shown.name}) — {' and '.join(lost)} {verb} not being recorded"
        return f"Recording ({shown.name})"

    async def _watch_recorders(self) -> None:
        while True:
            await asyncio.sleep(const.RECORDER_POLL_SECONDS)
            self._poll_recorders()

    def _poll_recorders(self) -> None:
        """Watch the recorders of this recording, until it is over (ADR-022)."""
        shown = self._shown
        if shown is None or shown.recorder is None or shown.stopping:
            return
        if not shown.recorder.is_unfinished():  # stopped elsewhere
            self._show(None)
            return
        session = shown.recorder.get_session_info()
        if session is None or session["owner"] != os.getpid():
            return
        before = shown.watch.lost if shown.watch else None  # None: not even its name
        shown.watch = shown.watch or RecorderWatch(shown.recorder, self._settings)
        for line in shown.watch.poll():
            logger.warning("%s", line)
        if shown.watch.lost != before and self._sni is not None:
            self._sni.set_tooltip("tapeback", self._tooltip_text())

    def _show(self, shown: _Shown | None) -> None:
        """Called from the loop thread — updates SNI + menu in place."""
        self._shown = shown
        if self._sni is not None:
            self._sni.set_icon(_STATE_ICONS[self._state])
            self._sni.set_tooltip("tapeback", self._tooltip_text())
        if self._menu is not None:
            self._menu.replace_items(self._current_menu_items())

    def _done(self, shown: _Shown) -> None:
        """Called from the loop thread once a worker is done with it: idle, unless its Stop has not
        ended the recording, or it is the next one that is shown by now."""
        if self._shown is not shown:
            return
        shown.stopping = None
        goes_on = shown.recorder is not None and shown.recorder.is_unfinished()
        self._show(shown if goes_on else None)

    def _done_threadsafe(self, shown: _Shown) -> None:
        """Schedule it from a worker thread."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._done, shown)

    # --- menu callbacks (fire on asyncio loop thread) ------------------------

    def _on_activate(self) -> None:
        """Left-click on icon: shortcut for start/stop depending on state. The second click of a
        double one, while the recording is still starting, is no stop."""
        if self._shown is None:
            self._on_start()
        elif self._shown.recorder is not None:
            self._on_stop()

    def _on_start(self) -> None:
        if self._shown is not None:
            return
        shown = _Shown()
        shown.starting = threading.Thread(target=self._do_start, args=(shown,), daemon=True)
        self._show(shown)
        shown.starting.start()

    def _do_start(self, shown: _Shown) -> None:
        try:
            detect_devices(self._settings)
            session = self._recorder.start(self._settings)
            shown.name = session["session_name"]
            shown.directory = _session.directory(session)
            shown.recorder = self._recorder.of(session)
            logger.info("Recording started: %s", shown.name)
            if problem := speech_model_lacks(self._settings):
                logger.warning("This call will get no transcript: %s", problem)
        except Exception as exc:
            _log_failure("Failed to start recording", exc)
            self._done_threadsafe(shown)

    def _on_stop(self) -> None:
        shown = self._shown
        if shown is None or shown.stopping:
            return
        shown.stopping = threading.Thread(
            target=self._do_stop_and_process, args=(shown,), daemon=True
        )
        self._show(shown)
        shown.stopping.start()

    def _do_stop_and_process(self, shown: _Shown) -> None:
        try:
            recorder = shown.begun()
            if recorder is None:  # its start has said why
                return
            md_path = stop_and_process(
                recorder, self._settings, on_status=lambda msg: logger.info(msg)
            )
            logger.info("Saved: %s", md_path)
        except (NoActiveRecording, RecordingTooShort) as said:
            logger.warning("%s", said)
        except TapebackError as failed:  # the line `tapeback stop` ends with
            logger.error("%s", failed)
        except Exception:
            logger.exception("Processing failed")
        finally:
            self._done_threadsafe(shown)

    def _on_status(self) -> None:
        session = self._recorder.get_session_info()
        if session:
            logger.info(
                "Recording: %s (started %s)",
                session["session_name"],
                session["started_at"],
            )
        elif self._state == TrayState.PROCESSING:
            logger.info("Processing transcript...")
        else:
            logger.info("Idle — ready to record")

    def _on_quit(self) -> None:
        if self._shown is not None:
            try:
                self._end_recording(self._shown)
            except Exception as exc:
                _log_failure("Error stopping recording on quit", exc)
        if self._stopped is not None and self._loop is not None:
            self._loop.call_soon_threadsafe(self._stopped.set)

    def _end_recording(self, shown: _Shown) -> None:
        """Without a note: the tray is quitting. One that another process runs goes on."""
        recorder = shown.begun(_STARTS_IN_SECONDS)
        if recorder is None:
            return
        if shown.stopping is not None:
            self._let_a_stop_end(shown.stopping, recorder)
            if (shown.directory / const.FILE_SESSION).exists():
                kept = _session.still_to_make(shown.directory)
                logger.warning("The note of %s is not finished. %s", shown.name, kept)
        if (session := recorder.get_session_info()) is None:
            return
        owner = session["owner"]  # 0: an older tapeback did not say
        if owner not in (0, os.getpid()) and _session.process_running(owner):
            return
        stopped = recorder.stop()
        kept = _session.still_to_make(_session.directory(stopped))
        logger.info("Recording stopped on quit. %s", kept)

    def _let_a_stop_end(self, stopping: threading.Thread, recorder: Recorder) -> None:
        """A Stop asked for here may have claimed the recording and not ended its recorders yet:
        without the tray they would go on."""
        given_up = time.monotonic() + _STOPS_IN_SECONDS
        while stopping.is_alive() and recorder.is_unfinished():
            if time.monotonic() >= given_up:
                return
            time.sleep(0.02)


def _log_failure(what: str, error: Exception) -> None:
    """In a line when the error is tapeback's own, with the traceback of any other."""
    defect = None if isinstance(error, TapebackError) else error
    logger.error("%s: %s", what, error, exc_info=defect)


def _warn_if_tray_host_missing(env: TrayEnv) -> None:
    """Emit the AppIndicator hint exactly once via the logger.

    Extracted so that v0.9.5 doesn't double-print like v0.9.4 did (both
    `print(...)` and `logger.warning(...)` ended up in user logs).
    """
    if env.needs_appindicator_hint:
        logger.warning("%s", env.hint_message)


def run_tray() -> None:
    """Entry point for the `tapeback tray` command."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = get_settings()
    _warn_if_tray_host_missing(detect_tray_env())
    TrayApp(settings).run()
