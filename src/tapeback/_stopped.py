"""A recording that has been stopped, until its note is made (ADR-022).

Its directory holds all that is known of it. Whatever ends the work before the note is written,
`tapeback process` of that directory begins it again."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

from tapeback import _session, const
from tapeback._errors import TapebackError
from tapeback._interrupts import interrupts_held, interrupts_let_in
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
    working_folder,
)
from tapeback.recorder import (
    Recorder,
    RecordingTooShort,
    as_session_name,
    session_root,
    sessions_folder,
)
from tapeback.settings import Settings, SettingsRefused
from tapeback.vault import make_folders, remove_live_markdown


class ProcessingFailed(TapebackError):
    """A stopped recording got no note."""

    def __init__(self, directory: Path, error: Exception) -> None:
        reason = str(error) or type(error).__name__
        super().__init__(f"Processing failed: {reason}. {_session.still_to_make(directory)}")


def stop_and_process(
    recorder: Recorder,
    settings: Settings,
    *,
    diarize: bool = True,
    do_summarize: bool = True,
    on_status: StatusCallback = no_status,
) -> Path:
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
    file = Recorder().session_file
    in_progress = _session.read_session(file)
    if in_progress and directory.resolve() in (
        _session.directory(in_progress).resolve(),
        file.parent.resolve(),
    ):
        raise TapebackError(f"{directory} is being recorded: `tapeback stop` makes its note.")
    session = _session.kept_in(directory)
    if session is None:
        raise TapebackError(
            f"{directory} does not say enough of a recording to make a note of it. "
            "If there is a stereo.wav in it, give that file."
        )
    session["session_name"] = as_session_name(session["session_name"])  # an older one: the folder's
    return session


def is_tapebacks(directory: Path, settings: Settings) -> bool:
    """One where tapeback records, and not somebody's own with a recording's files among others."""
    return directory.resolve().parent == sessions_folder(settings).resolve()


def make_note(
    session: _session.SessionData,
    own: Settings,
    on_status: StatusCallback = no_status,
    *,
    keep_files: bool = False,
) -> Path:
    """The note of a stopped recording, and its directory gone, unless what lies there is to be
    kept as it is. `own`: the settings here, which are held to what its start was told."""
    settings = at_the_stop(own, session)
    held = what_was_held(own, settings)
    directory, name = _session.directory(session), session["session_name"]
    note: list[Path] = []

    try:
        with (
            _session.worked_on_alone(directory),
            _or_the_command_for_it(directory, keep_files=keep_files),
            run_log(name, settings, on_status) as report,
            interrupts_held(),
            # Both sides and their merge are made there, more than a /tmp in memory may hold.
            working_folder(session_root(settings))
            if keep_files
            else contextlib.nullcontext(directory) as work,
        ):
            if held:
                report(held)
            make_folders(settings)
            report("Merging audio channels...")
            with interrupts_let_in(), stage_timer("merge", report):
                stereo_path, gaps = merge_takes(session, work, settings.sample_rate)

            transcript = process_stereo_file(
                stereo_path, work, settings, diarize=settings.diarize, on_status=report
            )
            transcript[1]["held"] = held

            said: list[str] = []
            note.append(save_note(name, stereo_path, transcript, settings, said.append, gaps))
            if keep_files:
                said.append(f"The files in {directory} are as they were.")
            else:
                remove_live_markdown(settings, directory.name)  # whichever process has written it
                _session.clear(directory)
            # Last: whoever reads them may have gone, and the recording would stay by its note.
            for line in said:
                report(line)

            add_summary(note[0], settings, transcript[1], report)
    except KeyboardInterrupt:
        if not note:
            raise
    return note[0]


@contextlib.contextmanager
def _or_the_command_for_it(directory: Path, *, keep_files: bool) -> Iterator[None]:
    """A failure becomes one line with the command that begins again; the run log keeps the error
    itself."""
    try:
        yield
    except RecordingTooShort:
        if not keep_files:  # there is nothing to wait for
            (directory / const.FILE_SESSION).unlink(missing_ok=True)
        raise
    except Exception as error:
        raise ProcessingFailed(directory, error) from error
