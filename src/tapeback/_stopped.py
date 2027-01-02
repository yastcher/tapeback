"""A recording that has been stopped, until its note is made (ADR-022).

Its directory holds all that is known of it. Whatever ends the work before the note is written,
`tapeback process` of that directory begins it again."""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from tapeback import _session, const
from tapeback._errors import TapebackError
from tapeback._note import save_note
from tapeback._runlog import run_log
from tapeback._takes import merge_takes
from tapeback._timing import stage_timer
from tapeback._told import at_the_stop, what_was_held
from tapeback.pipeline import (
    StatusCallback,
    add_summary,
    no_status,
    process_stereo_file,
    without,
)
from tapeback.recorder import Recorder, RecordingTooShort
from tapeback.settings import Settings, SettingsRefused
from tapeback.vault import make_folders, remove_live_markdown, save_audio_to_vault

if TYPE_CHECKING:
    from tapeback.live import LiveTranscriber


class ProcessingFailed(TapebackError):
    """A stopped recording got no note."""

    def __init__(self, directory: Path, error: Exception) -> None:
        reason = str(error) or type(error).__name__
        super().__init__(f"Processing failed: {reason}. {_session.still_to_make(directory)}")


def stop_and_process(
    recorder: Recorder,
    settings: Settings,
    *,
    live_transcriber: LiveTranscriber | None = None,
    diarize: bool = True,
    do_summarize: bool = True,
    on_status: StatusCallback = no_status,
) -> Path:
    """Stop recording and free any live model's memory before processing the note."""
    if live_transcriber is not None:
        on_status("Stopping live transcription...")
        live_transcriber.stop()

    on_status("Stopping recording...")
    session = recorder.stop()
    own = without(settings, diarize=diarize, summarize=do_summarize)
    return make_note(session, own, on_status)


def end_without_a_note(
    recorder: Recorder, refused: SettingsRefused, on_status: StatusCallback
) -> NoReturn:
    """The settings are the note's: where they are refused, the recording ends all the same."""
    on_status("Stopping recording...")
    raise ProcessingFailed(_session.directory(recorder.stop()), refused) from refused


def recording_in(directory: Path) -> _session.SessionData:
    """The recording of this directory, to make the note of. Raises TapebackError."""
    in_progress = _session.read_session(Recorder().session_file)
    if in_progress and _session.directory(in_progress).resolve() == directory.resolve():
        raise TapebackError(f"{directory} is being recorded: `tapeback stop` makes its note.")
    session = _session.kept_in(directory)
    if session is None:
        raise TapebackError(
            f"{directory} does not say enough of a recording to make a note of it. "
            "If there is a stereo.wav in it, give that file."
        )
    return session


def make_note(
    session: _session.SessionData, own: Settings, on_status: StatusCallback = no_status
) -> Path:
    """The note of a stopped recording, and its directory gone. `own`: the settings here, which are
    held to what its start was told."""
    settings = at_the_stop(own, session)
    held = what_was_held(own, settings)
    directory, name = _session.directory(session), session["session_name"]

    with (
        _session.worked_on_alone(directory),
        _or_the_command_for_it(directory),
        run_log(name, settings, on_status) as report,
    ):
        if held:
            report(held)
        make_folders(settings)
        report("Merging audio channels...")
        with stage_timer("merge", report):
            stereo_path, gaps = merge_takes(session, directory, settings.sample_rate)

        transcript = process_stereo_file(
            stereo_path, directory, settings, diarize=settings.diarize, on_status=report
        )
        transcript[1]["held"] = held

        audio_dest = save_audio_to_vault(stereo_path, settings, name)
        report(f"Audio saved: {audio_dest}")
        md_path = save_note(name, audio_dest, transcript, settings, report, gaps)
        remove_live_markdown(settings, directory.name)  # whichever process has written it
        shutil.rmtree(directory, ignore_errors=True)

        add_summary(md_path, settings, report)
    return md_path


@contextlib.contextmanager
def _or_the_command_for_it(directory: Path) -> Iterator[None]:
    """A failure becomes one line with the command that begins again; the run log keeps the error
    itself."""
    try:
        yield
    except RecordingTooShort:
        (directory / const.FILE_SESSION).unlink()  # there is nothing to wait for
        raise
    except Exception as error:
        raise ProcessingFailed(directory, error) from error
