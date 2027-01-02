"""Who the other side of a call goes by when `--with` named them in advance (ADR-021).

The name goes to a voice, before any text does, so the note says the same with it and without it.
The name itself stays out of the status lines, as the voice profiles' names do.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from tapeback import const
from tapeback._speaker_name import is_numbered_label, is_room_label
from tapeback._stt_caps import labels_speakers
from tapeback.formatter import SPEAKER_LINE
from tapeback.models import Diarization, Segment
from tapeback.speaker_merge import only_speaker
from tapeback.voice_profiles import is_anothers, is_unlike

if TYPE_CHECKING:
    from tapeback.settings import Settings

NO_WORDS = "no line of the note is theirs."
MAY_BE_ANOTHERS = "some of the speech there may be somebody else's."


def name_only_voice(
    known: dict[str, str], diarization: Diarization, settings: Settings
) -> tuple[dict[str, str], str]:
    """The names of the voices there: those the profiles know, and the one given for the only
    voice. And why the note may lack the one given. Of two voices nobody can tell whose it is, and
    a wrong name in a note passes for a right one."""
    given = settings.other_name
    if not given or given.casefold() in {name.casefold() for name in known.values()}:
        return known, NO_WORDS
    speakers = {turn.speaker for turn in diarization.segments}
    if speakers <= known.keys():
        return known, "your voice profiles name that side already."
    voice = only_speaker(diarization)
    if voice is None:
        return known, ("more than one voice there." if len(speakers) > 1 else MAY_BE_ANOTHERS)
    heard = diarization.voices.get(voice)
    if is_unlike(given, heard):
        return known, "the voice there is nothing like the one you know by that name."
    if is_anothers(given, heard):
        return known, "the voice there is more like one you know by another name."
    return {voice: given, **known}, NO_WORDS


def whole_side(settings: Settings) -> str:
    """What the side goes by where nobody there was told apart. What a cloud model that labels
    speakers left without a label can be anyone's."""
    if labels_speakers(settings.stt_backend, settings.stt_model):
        return const.SPEAKER_OTHER
    return settings.other_name or const.SPEAKER_OTHER


def label_the_rest(segments: list[Segment], settings: Settings) -> list[Segment]:
    """The side's segments, those nobody told apart under one label."""
    return [replace(s, speaker=s.speaker or whole_side(settings)) for s in segments]


def why_unnamed(note: str, settings: Settings, why: str) -> str | None:
    """Why the name given is on no line of the note, for a person to read: `why`, unless the note
    itself tells. None when it is on one, or none was given."""
    labels = {line[3] for line in SPEAKER_LINE.findall(note)}
    given = settings.other_name
    if not given or given.casefold() in {label.casefold() for label in labels}:
        return None
    theirs = {s for s in labels if s != settings.your_name and not is_room_label(s)}
    if not theirs:
        why = "nobody there says a word in the note."
    elif labels_speakers(settings.stt_backend, settings.stt_model):
        why = "the STT model labels speakers itself, anew in every upload."
    elif why != NO_WORDS and (label := min(filter(is_numbered_label, theirs), default=None)):
        and_save = "" if why == MAY_BE_ANOTHERS else " and save their voice"
        why += f' To name {label}{and_save}: tapeback voices learn NOTE "{label}=NAME"'
    return f"The name given for the other side is not used: {why}"
