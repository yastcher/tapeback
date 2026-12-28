"""The note of a finished run: its transcript, and what else its reader has to know."""

from collections.abc import Callable, Iterable
from pathlib import Path

from tapeback._other_side import why_unnamed
from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Gap, Segment
from tapeback.settings import Settings
from tapeback.vault import save_markdown_to_vault


def save_note(
    name: str,
    audio: Path,
    transcript: tuple[list[Segment], dict[str, str | float]],
    settings: Settings,
    on_status: Callable[[str], None],
    gaps: Iterable[Gap] = (),
) -> Path:
    segments, info = transcript
    meta = TranscriptMeta(
        session_name=name,
        audio_rel_path=f"{settings.attachments_dir}/{audio.name}",
        duration_seconds=float(info["duration"]),
        language=str(info["language"]),
        stt_model=settings.stt_model,
        partial=bool(info.get("partial")),
        monitor_silent=bool(info.get("monitor_silent")),
        gaps=tuple(gaps),
        room_speakers=bool(info.get("room_speakers")),
        speakers_unknown=str(info.get("speakers_unknown", "")),
        told=_told(settings),
    )
    note = format_markdown(segments, meta)
    path = save_markdown_to_vault(note, settings, name)
    if why := why_unnamed(note, settings, str(info.get("why_unnamed", ""))):
        on_status(why)
    on_status(f"Saved: {path}")
    return path


def _told(settings: Settings) -> tuple[str, ...]:
    """The options that repeat this run. The setting may name another model by then."""
    return (
        *("--model", settings.stt_model),
        *(("--with", settings.other_name) if settings.other_name else ()),
        *(("--diarize-mic",) if settings.diarize_mic else ()),
        *(() if settings.diarize else ("--no-diarize",)),
        *(() if settings.summarize else ("--no-summarize",)),
    )
