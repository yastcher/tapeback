"""Whose voice each name of a note is, and what the voice profiles learn of it (ADR-021)."""

import re
import uuid
from collections import defaultdict
from collections.abc import Container, Iterable, Mapping
from dataclasses import replace

from tapeback._speaker_name import is_room_label
from tapeback.formatter import SPEAKER_LINE
from tapeback.models import Diarization, DiarizationSegment, VoiceProfile, VoiceSample
from tapeback.speaker_merge import voice_pieces
from tapeback.voice_profiles import is_unlike

# A name is learned from the voice heard most in their lines, when it holds at least
# this share of the speech heard there; below it, the lines are as much someone else's.
LEARN_MAJORITY = 0.5
# A voice is worth remembering when it is made of this much of its owner's speech: a sample made
# of scraps once gave a stranger a known person's name.
LEARN_SECONDS = 15.0
# The note's recording, as formatter writes it: `audio: "[[attachments/audio/x.wav]]"`.
_AUDIO_FIELD = re.compile(r'^audio: "\[\[(.+)\]\]"$', re.MULTILINE)


def note_recording(markdown: str) -> str | None:
    """The recording a note points to, relative to the vault; None when it names none."""
    match = _AUDIO_FIELD.search(markdown)
    return match[1] if match else None


def note_speakers(markdown: str, end: float) -> dict[str, list[tuple[float, float]]]:
    """Each speaker label of a note's transcript and the spans of its lines: from a line's
    timecode to the next line's, the last one to `end`."""
    lines = [
        (float(int(h) * 3600 + int(m) * 60 + int(s)), label)
        for h, m, s, label in SPEAKER_LINE.findall(markdown)
    ]
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for i, (start, label) in enumerate(lines):
        stop = lines[i + 1][0] if i + 1 < len(lines) else end
        if stop > start:
            spans[label].append((start, stop))
    return dict(spans)


def rename_speakers(markdown: str, renames: Mapping[str, str]) -> str:
    """The note with each label of renames replaced by its name, wherever the label stands
    whole: the transcript's lines, the action items' assignees, the brief."""
    for label, name in renames.items():
        whole = re.compile(rf"(?<!\w){re.escape(label)}(?!\w)")
        # A function, not a template: a name is put in as it is, backslashes and all.
        markdown = whole.sub(lambda _match, name=name: name, markdown)
    return markdown


def voices_to_learn(
    markdown: str,
    there: Diarization,
    echoes: Container[str],
    own: list[str],
    names: Container[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """The people a note names whose voices its recording gives to remember: (name -> the
    diarizer's label, name -> why not theirs). `own` are the names of the user's side, `names` the
    people among the rest."""
    end = max((turn.end for turn in there.segments), default=0.0)
    lines = {
        label: spans
        for label, spans in note_speakers(markdown, end).items()
        if not is_room_label(label) and label not in own
    }
    named = {label for label in lines if label in names}
    heard, missed = voices_for_names(
        {label: lines[label] for label in named},
        [turn for turn in there.segments if turn.speaker not in echoes],
        there.voices,
        others={label: lines[label] for label in lines.keys() - named},
    )
    # A voice is made of every turn there was, the echo's among them.
    found, scraps = worth_learning(heard, there.segments)
    for name in [n for n, label in found.items() if is_unlike(n, there.voices[label])]:
        del found[name]
        missed[name] = (
            "their voice is nothing like the one known by that name. Give another person another "
            "name; if the voice known is the wrong one, `tapeback voices forget` it first"
        )
    return found, missed | scraps


def voices_for_names(
    spans: Mapping[str, list[tuple[float, float]]],
    turns: Iterable[DiarizationSegment],
    voices: Mapping[str, tuple[float, ...]],
    *,
    others: Mapping[str, list[tuple[float, float]]] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Each name's speaker in a diarization of the note's recording: the one heard most in
    the name's lines, by LEARN_MAJORITY of the speech there, with a voice, and no other
    name's. `others` are the lines of the speakers the note has no name for, and the voice one
    of them hears most, and for longer, is theirs. Returns (name -> the diarizer's label,
    name -> why it was not found)."""
    turns = list(turns)
    theirs = [(speaker, _heard(lines, turns)) for speaker, lines in (others or {}).items()]
    found: dict[str, str] = {}
    missed: dict[str, str] = {}
    for name, lines in spans.items():
        heard = _heard(lines, turns)
        label = max(heard, key=heard.__getitem__, default=None)
        if label is None or heard[label] < LEARN_MAJORITY * sum(heard.values()):
            missed[name] = "no one voice holds most of their lines"
        elif label not in voices:
            missed[name] = "they spoke too little by themselves for a voice"
        elif owner := next(
            (who for who, h in theirs if heard[label] <= h[label] == max(h.values())), None
        ):
            missed[name] = f"the voice in their lines is heard longer in {owner}'s"
        else:
            found[name] = label
    labels = list(found.values())
    for name in [name for name, label in found.items() if labels.count(label) > 1]:
        missed[name] = "their lines are the same voice as another name's"
        del found[name]
    return found, missed


def _heard(
    lines: list[tuple[float, float]], turns: list[DiarizationSegment]
) -> defaultdict[str, float]:
    """For how long each speaker is heard within the lines."""
    heard: defaultdict[str, float] = defaultdict(float)
    for start, stop in lines:
        for turn in turns:
            overlap = min(stop, turn.end) - max(start, turn.start)
            if overlap > 0:
                heard[turn.speaker] += overlap
    return heard


def worth_learning(
    found: Mapping[str, str], turns: Iterable[DiarizationSegment]
) -> tuple[dict[str, str], dict[str, str]]:
    """The names found whose voice is made of enough speech to remember: (name -> the
    diarizer's label, name -> why it is not)."""
    turns = list(turns)
    learned: dict[str, str] = {}
    scraps: dict[str, str] = {}
    for name, label in found.items():
        seconds = sum(length for _, length in voice_pieces(turns, label))
        if seconds < LEARN_SECONDS:
            scraps[name] = (
                f"their voice is made of {int(seconds)} s of speech with nobody else talking, "
                f"and a voice to remember takes {LEARN_SECONDS:.0f}"
            )
        else:
            learned[name] = label
    return learned, scraps


def add_samples(
    profiles: list[VoiceProfile], samples: Mapping[str, VoiceSample]
) -> list[VoiceProfile]:
    """The profiles with each name's sample kept: a new name makes a new profile, and a
    sample of a session and label already kept replaces the old one."""
    out = list(profiles)
    for name, sample in samples.items():
        index = next(
            (i for i, profile in enumerate(out) if profile.name.casefold() == name.casefold()), None
        )
        if index is None:
            out.append(VoiceProfile(id=str(uuid.uuid4()), name=name, samples=(sample,)))
            continue
        same = (sample.session, sample.speaker)
        kept = tuple(s for s in out[index].samples if (s.session, s.speaker) != same)
        out[index] = replace(out[index], samples=(*kept, sample))
    return out
