"""The voices tapeback knows by name, and the speakers of a call they name.

A profile is a person's name and samples of their voice: embeddings of that person in past
calls. A speaker of a new call whose voice is close to one of a person's samples, and
clearly closer than to anyone else's, takes that person's name in the note; any other stays
"Speaker N". Two speakers may take one name: the diarizer can split a person it heard in two
conditions. Measured on recorded calls (docs/spec/2026-10-06-diarization.md):
a profile built from other calls reached the same person at cosine 0.88 or more, another
person at 0.56 at most.

The file is biometric data. It lives in tapeback's own data directory, private to the
user, and nothing but this module reads it. Its vectors compare only with embeddings of
the model that made them, which the file records; pyannote's pipeline embeds with the same
model, so a file that names it holds the same voices (ADR-023).
"""

import contextlib
import json
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Container, Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._session import locked
from tapeback._speaker_name import is_room_label, speaker_name_problem
from tapeback.formatter import SPEAKER_LINE
from tapeback.models import Diarization, DiarizationSegment, VoiceProfile, VoiceSample
from tapeback.recorder import ensure_private_dir
from tapeback.speaker_merge import unit, voice_pieces

# A speaker is a person when their voice reaches this cosine to one of the person's
# samples: the same voice in another call measured 0.88 or more, another voice 0.56 at
# most...
PERSON_SIMILARITY = 0.8
# ...and no other person's samples come within this of it.
PERSON_MARGIN = 0.15
# Under this to every sample of a person a voice is not theirs. Their own, over a service no
# sample came from, measured 0.58 or more; another's 0.56 at most, and mostly 0.2-0.3.
UNLIKE_SIMILARITY = 0.5
# From this on to somebody's sample a voice is likely theirs: not enough to name them by, enough to
# doubt another name. A stranger came this near to one of ten people in 0.4% of tries, the person
# themselves, by six seconds of speech, in 95%.
LIKELY_SIMILARITY = 0.6
# A name is learned from the voice heard most in their lines, when it holds at least
# this share of the speech heard there; below it, the lines are as much someone else's.
LEARN_MAJORITY = 0.5
# A voice is worth remembering when it is made of this much of its owner's speech: a sample made
# of scraps once gave a stranger a known person's name.
LEARN_SECONDS = 15.0
PROFILES_FILE = "profiles.json"
# The names a file may give the model its voices were made with.
_SAME_VOICES = (const.VOICE_MODEL, const.PYANNOTE_MODEL)
# The note's recording, as formatter writes it: `audio: "[[attachments/audio/x.wav]]"`.
_AUDIO_FIELD = re.compile(r'^audio: "\[\[(.+)\]\]"$', re.MULTILINE)


class ProfileError(TapebackError):
    """The profiles cannot be used: unreadable, malformed, or another model's voices."""


def profiles_path() -> Path:
    """Where the profiles live: tapeback's own data directory, as the resume cache does.

    A relative XDG_DATA_HOME is ignored, as the XDG spec requires.
    """
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".local" / "share"
    return base / "tapeback" / "voices" / PROFILES_FILE


@contextlib.contextmanager
def profiles_to_change() -> Iterator[list[VoiceProfile]]:
    """The profiles as they are now. No other command changes them until the block ends."""
    folder = profiles_path().parent
    ensure_private_dir(folder)
    with locked(folder / "lock"):
        yield load_profiles()


def load_profiles(path: Path | None = None) -> list[VoiceProfile]:
    """The profiles in the file; none when there is no file."""
    path = path or profiles_path()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_bytes())
        model = data["model"]
        profiles = [
            VoiceProfile(
                id=str(entry["id"]),
                name=str(entry["name"]),
                samples=tuple(
                    VoiceSample(
                        vector=tuple(float(x) for x in sample["vector"]),
                        session=str(sample["session"]),
                        speaker=str(sample["speaker"]),
                    )
                    for sample in entry["samples"]
                ),
            )
            for entry in data["profiles"]
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # The class, not the message: a message can quote the file, names included.
        raise ProfileError(f"{path} cannot be read ({type(exc).__name__})") from exc
    if model not in _SAME_VOICES:
        raise ProfileError(f"{path} holds voices of {model}, not of {const.VOICE_MODEL}")
    if len({len(sample.vector) for profile in profiles for sample in profile.samples}) > 1:
        raise ProfileError(f"{path} holds voices of different lengths")
    return profiles


def save_profiles(profiles: Iterable[VoiceProfile], path: Path | None = None) -> Path:
    """Write the profiles, readable by the user alone; the old file stays until the new
    one is whole."""
    path = path or profiles_path()
    profiles = list(profiles)
    for profile in profiles:
        problem = speaker_name_problem(profile.name, reserved=[const.SPEAKER_YOU])
        if problem:
            raise ValueError(f"{profile.name!r} cannot name a speaker: {problem}")
    data = {
        "model": const.VOICE_MODEL,
        "profiles": [
            {
                "id": profile.id,
                "name": profile.name,
                "samples": [
                    {"session": s.session, "speaker": s.speaker, "vector": list(s.vector)}
                    for s in profile.samples
                ],
            }
            for profile in profiles
        ],
    }
    ensure_private_dir(path.parent)
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)  # left by a write that did not finish
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    # ASCII JSON, non-ASCII names escaped: the file reads the same under any locale.
    with os.fdopen(fd, "wb") as out:
        out.write(json.dumps(data).encode())
    partial.replace(path)
    return path


def name_speakers(
    turns: Iterable[DiarizationSegment],
    voices: Mapping[str, tuple[float, ...]],
    profiles: list[VoiceProfile],
) -> tuple[dict[str, str], dict[str, float]]:
    """The speakers of the turns that are clearly a known person: (label -> name, and
    label -> the closest cosine to anyone, for every speaker with a voice)."""
    known: dict[str, list[np.ndarray]] = {}
    for profile in profiles:
        known.setdefault(profile.name, []).extend(unit(s.vector) for s in profile.samples)
    known = {name: samples for name, samples in known.items() if samples}
    names: dict[str, str] = {}
    closest: dict[str, float] = {}
    for label in sorted({turn.speaker for turn in turns}):
        if label not in voices or not known:
            continue
        voice = unit(voices[label])
        if any(sample.shape != voice.shape for samples in known.values() for sample in samples):
            raise ProfileError("the profiles hold voices of another length than this call's")
        by_person = {
            name: max(float(voice @ sample) for sample in samples)
            for name, samples in known.items()
        }
        person = max(by_person, key=by_person.__getitem__)
        closest[label] = by_person[person]
        others = [similarity for name, similarity in by_person.items() if name != person]
        if by_person[person] < PERSON_SIMILARITY:
            continue
        if others and by_person[person] - max(others) < PERSON_MARGIN:
            continue
        names[label] = person
    return names, closest


def is_unlike(name: str, voice: tuple[float, ...] | None) -> bool:
    """The profiles know somebody by name, and this voice is another's."""
    return _likeness(voice).get(name.casefold(), 1.0) < UNLIKE_SIMILARITY


def is_anothers(name: str, voice: tuple[float, ...] | None) -> bool:
    """This voice is likely somebody's the profiles know by another name, and no nearer to the
    one they know by this."""
    likeness = _likeness(voice)
    own = likeness.pop(name.casefold(), 0.0)
    return max(likeness.values(), default=0.0) >= max(LIKELY_SIMILARITY, own)


def _likeness(voice: tuple[float, ...] | None) -> dict[str, float]:
    """The cosine of a voice to the closest sample of each person known, by name in lower case.
    Of nobody when there is no voice, or the profiles cannot be used."""
    try:
        profiles = load_profiles()
    except ProfileError:
        return {}
    closest: dict[str, float] = {}
    for profile in profiles:
        name = profile.name.casefold()
        for sample in profile.samples:
            if voice is not None and len(sample.vector) == len(voice):
                cosine = float(unit(voice) @ unit(sample.vector))
                closest[name] = max(cosine, closest.get(name, cosine))
    return closest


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


def forget(
    profiles: list[VoiceProfile], name: str
) -> tuple[list[VoiceProfile], list[VoiceProfile]]:
    """The profiles split into those kept and the ones of the person of that name."""
    key = name.casefold()
    return (
        [profile for profile in profiles if profile.name.casefold() != key],
        [profile for profile in profiles if profile.name.casefold() == key],
    )
