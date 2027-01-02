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
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._session import locked
from tapeback._speaker_name import one_way, speaker_name_problem
from tapeback.models import DiarizationSegment, VoiceProfile, VoiceSample
from tapeback.recorder import ensure_private_dir
from tapeback.speaker_merge import unit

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
PROFILES_FILE = "profiles.json"
# The names a file may give the model its voices were made with.
_SAME_VOICES = (const.VOICE_MODEL, const.PYANNOTE_MODEL)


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
                name=one_way(str(entry["name"])),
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
    return _each_once(profiles)


def _each_once(profiles: list[VoiceProfile]) -> list[VoiceProfile]:
    """0.12.0 told Ann from ann. With voices alike they are one person, and two with others."""
    people: list[VoiceProfile] = []
    for profile in profiles:
        for i, one in enumerate(people):
            hers = [sample.vector for sample in one.samples]
            if one.name.casefold() == profile.name.casefold() and all(
                closeness(sample.vector, hers) >= PERSON_SIMILARITY for sample in profile.samples
            ):
                people[i] = replace(one, samples=(*one.samples, *profile.samples))
                break
        else:
            people.append(profile)
    return people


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
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        # ASCII JSON, non-ASCII names escaped: the file reads the same under any locale.
        with os.fdopen(fd, "wb") as out:
            out.write(json.dumps(data).encode())
        partial.replace(path)
    except OSError as error:  # a full disk
        partial.unlink(missing_ok=True)
        raise ProfileError(f"{path} cannot be written: {error.strerror}") from error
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


def closeness(voice: tuple[float, ...], others: Iterable[tuple[float, ...]]) -> float:
    """The cosine of a voice to the closest of the others; 0 when there are none."""
    return max((float(unit(voice) @ unit(other)) for other in others), default=0.0)


def forget(
    profiles: list[VoiceProfile], name: str
) -> tuple[list[VoiceProfile], list[VoiceProfile]]:
    """The profiles split into those kept and the ones of the person of that name."""
    key = name.casefold()
    return (
        [profile for profile in profiles if profile.name.casefold() != key],
        [profile for profile in profiles if profile.name.casefold() == key],
    )
