"""A recording that has been stopped, until its note is made (ADR-022)."""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from tapeback import _session
from tapeback._note import command_again, save_note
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
from tapeback.recorder import ProcessingFailed, Recorder, RecordingTooShort
from tapeback.settings import Settings, SettingsRefused
from tapeback.vault import remove_live_markdown, save_audio_to_vault

if TYPE_CHECKING:
    from tapeback.live import LiveTranscriber


@contextlib.contextmanager
def _says_where_the_audio_stays(
    directory: Path, session_name: str, settings: Settings, *, there: bool
) -> Iterator[list[Path]]:
    """A failure once the recording has stopped becomes one line naming where its audio
    stays (ADR-022) and what makes the note of the last file the body has given, if it gave one;
    the run log keeps the error itself. `there`: what the note is to be made with is set where the
    recording started, and not here."""
    files: list[Path] = []
    try:
        yield files
    except RecordingTooShort:
        raise
    except Exception as error:
        again = ""
        if files:
            # The copy in the vault has the name of the recording already.
            name = ("--name", session_name) if files[-1].parent == directory else ()
            again = f"run `{command_again(str(files[-1]), settings, *name)}`"
            again += " where the recording started" if there else ""
        raise ProcessingFailed(directory, error, again) from error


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
    settings = at_the_stop(own, session)
    held = what_was_held(own, settings)
    output_dir = _session.directory(session)
    session_name = session["session_name"]

    with (
        _says_where_the_audio_stays(output_dir, session_name, settings, there=bool(held)) as files,
        run_log(session_name, settings, on_status) as report,
    ):
        if held:
            report(held)
        report("Merging audio channels...")
        with stage_timer("merge", report):
            stereo_path, gaps = merge_takes(session, output_dir, settings.sample_rate)
        files.append(stereo_path)

        audio_dest = save_audio_to_vault(stereo_path, settings, session_name)
        files.append(audio_dest)
        report(f"Audio saved: {audio_dest}")

        transcript = process_stereo_file(
            stereo_path, output_dir, settings, diarize=settings.diarize, on_status=report
        )
        transcript[1]["held"] = held

        md_path = save_note(session_name, audio_dest, transcript, settings, report, gaps)

        remove_live_markdown(settings, output_dir.name)  # whichever process has written it

        add_summary(md_path, settings, report)

    shutil.rmtree(output_dir, ignore_errors=True)
    return md_path


def end_without_a_note(
    recorder: Recorder, refused: SettingsRefused, on_status: StatusCallback
) -> NoReturn:
    """The settings are the note's: where they are refused, the recording ends all the same, and
    its sound waits for a run that has others (ADR-022)."""
    on_status("Stopping recording...")
    session = recorder.stop()
    directory = _session.directory(session)
    told = at_the_stop(Settings.model_construct(), session)
    with _says_where_the_audio_stays(directory, session["session_name"], told, there=True) as files:
        stereo_path, _gaps = merge_takes(session, directory, told.sample_rate)
        files.append(stereo_path)
        raise refused
