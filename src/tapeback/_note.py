"""The note of a finished run: its transcript, and what else its reader has to know."""

import shlex
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from tapeback import const
from tapeback._foreign import READS_FOREIGN
from tapeback._other_side import why_unnamed
from tapeback._stt_models import PARAKEET, WHISPER_LANGUAGES, WHISPER_SIZES
from tapeback._user_env import set_elsewhere
from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Gap, Segment
from tapeback.settings import Settings, env_name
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
    if meta.partial or (info.get("interrupted") and info.get("speakers_unknown")):
        why, how = meta.run_again[0 if meta.partial else -1]
        on_status(f"{why}. To try again, {how}.")
    return path


def holds_here_alone(settings: Settings, held: object) -> bool:
    """A summary that goes masked, or to no company, by what is set in this terminal or folder: run
    in another one, a command would send the transcript where it was not to go."""
    own = settings.llm_provider in (const.LLM_LOCAL, const.LLM_ENDPOINT)
    by = [
        *(("mask_pii", "mask_terms", "your_name") if settings.mask_pii else ()),
        *(("llm_provider", "llm_base_url") if own else ()),
    ]
    here = bool(held) or any(set_elsewhere(env_name(name)) for name in by)
    return settings.summarize and bool(by) and here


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
    apart = holds_here_alone(settings, info.get("held"))
    told = settings.model_copy(update={"summarize": False}) if apart else settings
    again = f"run `{command_again(recording, told, '--model', model)}` in the vault"
    if info.get("held"):
        again += ", with the settings the recording started with"
    if apart:
        again += ". Its summary is for `tapeback summarize`, where your settings for that hold"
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
