"""The note of a finished run: its transcript, and what else its reader has to know."""

import shlex
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from tapeback._foreign import READS_FOREIGN
from tapeback._other_side import why_unnamed
from tapeback._stt_models import PARAKEET, WHISPER_LANGUAGES, WHISPER_SIZES
from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Gap, Segment
from tapeback.settings import Settings
from tapeback.vault import save_markdown_to_vault, sound_of_a_note


def save_note(
    name: str,
    audio: Path,
    transcript: tuple[list[Segment], dict[str, str | float]],
    settings: Settings,
    on_status: Callable[[str], None],
    gaps: Iterable[Gap] = (),
) -> Path:
    """The recording and its note into the vault: both, or neither."""
    segments, info = transcript
    with sound_of_a_note(audio, settings, name) as saved:
        recording = f"{settings.attachments_dir}/{saved.name}"
        meta = TranscriptMeta(
            session_name=name,
            audio_rel_path=recording,
            duration_seconds=float(info["duration"]),
            language=str(info["language"]),
            stt_model=settings.stt_model,
            partial=bool(info.get("partial")),
            monitor_silent=bool(info.get("monitor_silent")),
            gaps=tuple(gaps),
            room_speakers=bool(info.get("room_speakers")),
            run_again=tuple(_mendable(recording, info, settings)),
        )
        note = format_markdown(segments, meta)
        path = save_markdown_to_vault(note, settings, name)
    on_status(f"Audio saved: {saved}")
    if why := why_unnamed(note, settings, str(info.get("why_unnamed", ""))):
        on_status(why)
    on_status(f"Saved: {path}")
    if meta.partial:
        on_status("{}. To try again, {}.".format(*meta.run_again[0]))
    return path


def command_again(recording: str, settings: Settings, *options: str) -> str:
    """What makes a note of the recording, told what this run was told."""
    told = (
        *(("--with", settings.other_name) if settings.other_name else ()),
        *(("--diarize-mic",) if settings.diarize_mic else ()),
        *(() if settings.diarize else ("--no-diarize",)),
        *(() if settings.summarize else ("--no-summarize",)),
    )
    return shlex.join(["tapeback", "process", recording, *options, *told])


def _mendable(
    recording: str, info: dict[str, str | float], settings: Settings
) -> Iterator[tuple[str, str]]:
    """What another run may mend, and how to run it."""
    foreign = bool(info.get("foreign"))
    model = PARAKEET.name if foreign else settings.stt_model
    again = f"run `{command_again(recording, settings, '--model', model)}` in the vault"
    if info.get("held"):
        again += ", with the settings the recording started with"
    if info.get("partial"):
        yield "Interrupted: this transcript covers only a part of the recording", again
    if foreign:
        yield (
            f"{READS_FOREIGN}. {PARAKEET.title} knows {PARAKEET.knows}; Whisper knows "
            f"{len(WHISPER_LANGUAGES)}: for it take --model {WHISPER_SIZES[0]}",
            again,
        )
    if unknown := info.get("speakers_unknown"):
        yield str(unknown), again
