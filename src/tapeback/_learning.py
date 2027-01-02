"""Whose voice each name of a note is, and what the voice profiles learn of it (ADR-021).

The labels of a note tell its speakers apart, and the names typed for them may not: two people can
be given one name, or each other's. So a voice is found for every label of the note as it stands,
and only then are the names put in.
"""

import re
import uuid
from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, replace

from tapeback import const
from tapeback._speaker_name import is_numbered_label, is_room_label, one_way, speaker_name_problem
from tapeback.formatter import (
    FRONT_MATTER,
    SPEAKER_LINE,
    remember_summary,
    summary_of,
    transcript_of,
    transcript_start,
)
from tapeback.models import Diarization, DiarizationSegment, VoiceProfile, VoiceSample
from tapeback.speaker_merge import MINOR_SPEECH_SHARE, voice_pieces
from tapeback.voice_profiles import (
    LIKELY_SIMILARITY,
    PERSON_MARGIN,
    PERSON_SIMILARITY,
    UNLIKE_SIMILARITY,
    closeness,
)

# A label's voice is the one heard most in its lines, when it holds at least this share of the
# speech heard there; below it, the lines are as much someone else's.
LEARN_MAJORITY = 0.5
# A voice is worth remembering when it is made of this much of its owner's speech: a sample made
# of scraps once gave a stranger a known person's name.
LEARN_SECONDS = 15.0
SOMEBODY_ELSE = "somebody else speaks in their lines too, and has none of their own"
# The note's recording and its length, as formatter writes them.
_AUDIO_FIELD = re.compile(r'^audio: "\[\[(.+)\]\]"$', re.MULTILINE)
_DURATION_FIELD = re.compile(r'^duration: "(\d+):(\d\d):(\d\d)"$', re.MULTILINE)

type Lines = list[tuple[float, float]]


def note_recording(markdown: str) -> str | None:
    """The recording a note points to, relative to the vault; None when it names none."""
    match = _AUDIO_FIELD.search(markdown)
    return match[1] if match else None


def note_duration(markdown: str) -> int | None:
    """How long the recording of a note was, in whole seconds."""
    match = _DURATION_FIELD.search(markdown)
    return int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3]) if match else None


def note_speakers(markdown: str, end: float) -> dict[str, Lines]:
    """Each speaker label of a note's transcript and the spans of its lines: from a line's
    timecode to the next line's, the last one to `end`."""
    lines = [
        (float(int(h) * 3600 + int(m) * 60 + int(s)), label)
        for h, m, s, label in SPEAKER_LINE.findall(transcript_of(markdown))
    ]
    spans: dict[str, Lines] = defaultdict(list)
    for i, (start, label) in enumerate(lines):
        stop = lines[i + 1][0] if i + 1 < len(lines) else end
        if stop > start:
            spans[label].append((start, stop))
    return dict(spans)


def rename_speakers(markdown: str, names: Mapping[str, str]) -> str:
    """The note with a name in the place of each of these labels, all at once: on the lines of the
    transcript as who speaks, and in the summary wherever it stands whole. In what somebody wrote
    beside it a "Speaker 1" is taken from the note, and a name is their own word. The front matter,
    the title and the command that runs the recording again are about the recording."""
    front = FRONT_MATTER.match(markdown)
    start = front.end() if front else 0
    end = transcript_start(markdown)
    summary = summary_of(markdown)
    first, last = (summary.start, summary.end) if summary else (start, start)
    # Everybody in the note is looked for: Ann Smith is not Ann.
    everybody = {line[4]: line[4] for line in SPEAKER_LINE.finditer(markdown)} | dict(names)
    lines = SPEAKER_LINE.sub(
        lambda line: line[0].replace(f"**{line[4]}:**", f"**{everybody[line[4]]}:**"),
        markdown[end:],
    )
    before = markdown[:start] + _numbers_put_in(markdown[start:first], everybody)
    after = _numbers_put_in(markdown[last:end], everybody) + lines
    renamed = before + _put_in(markdown[first:last], everybody) + after
    return remember_summary(renamed, len(before)) if summary and summary.as_written else renamed


def _numbers_put_in(text: str, names: Mapping[str, str]) -> str:
    """What somebody wrote themselves, but for what they have quoted from another call."""
    numbered = {label: name for label, name in names.items() if is_numbered_label(label)}
    lines = text.splitlines(keepends=True)
    return "".join(n if SPEAKER_LINE.match(n) else _put_in(n, numbered) for n in lines)


def _put_in(text: str, names: Mapping[str, str]) -> str:
    """Each label that stands whole. "Other" is a word as well, and a speaker where a task is
    theirs."""
    words = sorted(names.keys() - {const.SPEAKER_OTHER}, key=lambda name: -len(name))
    other = rf"(?<=\*\*){const.SPEAKER_OTHER}(?=:\*\*)"
    label = "|".join([other, *(re.escape(word) for word in words)])
    return re.sub(rf"(?<!\w)(?:{label})(?!\w)", lambda m: names.get(m[0], m[0]), text)


def voices_of_labels(
    spans: Mapping[str, Lines],
    names: Mapping[str, str],
    there: Diarization,
    echoes: Container[str] = (),
    ours: Container[str] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Whose voice each label with a name is: the one heard most in its lines, by LEARN_MAJORITY of
    the speech there, and no other name's. The voice that the lines of somebody without a name hear
    most, and for longer, is theirs. And of two people under one name nobody can tell whose it is.
    `ours` are the labels of the user's side. Returns (label -> the diarizer's speaker, label -> why
    not)."""
    heard, loudest = _in_the_lines(spans, there, echoes, ours)
    unnamed = [label for label in loudest if label not in names]
    found: dict[str, str] = {}
    missed: dict[str, str] = {}
    for label in names:
        if why := _not_theirs(label, heard, loudest, unnamed, there.voices):
            missed[label] = why
        else:
            found[label] = loudest[label]
    shared = [
        label
        for label, speaker in found.items()
        if any(s == speaker and names[other] != names[label] for other, s in found.items())
    ]
    for label in shared:
        missed[label] = "their lines are the same voice as another name's"
        del found[label]
    return found, missed


def _in_the_lines(
    spans: Mapping[str, Lines], there: Diarization, echoes: Container[str], ours: Container[str]
) -> tuple[dict[str, defaultdict[str, float]], dict[str, str]]:
    """Who is heard in the lines of each label and for how long, and who the longest in those that
    are not the user's own."""
    turns = [turn for turn in there.segments if turn.speaker not in echoes]
    heard = {label: _heard(lines, turns) for label, lines in spans.items()}
    return heard, {k: max(h, key=h.__getitem__) for k, h in heard.items() if h and k not in ours}


def _not_theirs(
    label: str,
    heard: Mapping[str, Mapping[str, float]],
    loudest: Mapping[str, str],
    unnamed: Iterable[str],
    voices: Mapping[str, tuple[float, ...]],
) -> str | None:
    """Why the voice heard most in a label's lines is not surely its own; None when it is."""
    speaker, here = loudest.get(label), heard.get(label, {})
    if speaker is None or here[speaker] < LEARN_MAJORITY * sum(here.values()):
        return "no one voice holds most of their lines"
    if speaker not in voices:
        return "they spoke too little by themselves for a voice"
    for owner in unnamed:
        if loudest[owner] == speaker and heard[owner][speaker] >= here[speaker]:
            return f"the voice in their lines is heard longer in {owner}'s"
    strangers = _strangers_share(label, heard, loudest, voices)
    return SOMEBODY_ELSE if strangers >= MINOR_SPEECH_SHARE else None


def _strangers_share(
    label: str,
    heard: Mapping[str, Mapping[str, float]],
    loudest: Mapping[str, str],
    voices: Mapping[str, tuple[float, ...]],
) -> float:
    """How much of the speech in a label's lines is of voices that have no lines of their own in
    the note, and are not likely one person's with the loudest here. Where it was made without
    telling the speakers apart, a whole side stands under one name."""
    here, mine = heard[label], voices[loudest[label]]
    at_home = {speaker for other, speaker in loudest.items() if other != label}
    strangers = [
        seconds
        for speaker, seconds in here.items()
        if speaker not in {loudest[label], *at_home}
        and seconds >= max(h.get(speaker, 0.0) for h in heard.values())
        and not (speaker in voices and closeness(mine, [voices[speaker]]) >= LIKELY_SIMILARITY)
    ]
    return sum(strangers) / sum(here.values())


def _heard(lines: Lines, turns: list[DiarizationSegment]) -> defaultdict[str, float]:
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
    """The labels whose voice is made of enough speech to remember: (label -> the diarizer's
    speaker, label -> why it is not)."""
    turns = list(turns)
    learned: dict[str, str] = {}
    scraps: dict[str, str] = {}
    for label, speaker in found.items():
        seconds = sum(length for _, length in voice_pieces(turns, speaker))
        if seconds < LEARN_SECONDS:
            scraps[label] = (
                f"their voice is made of {int(seconds)} s of speech with nobody else talking, "
                f"and a voice to remember takes {LEARN_SECONDS:.0f}"
            )
        else:
            learned[label] = speaker
    return learned, scraps


def names_that_hold(
    typed: Mapping[str, str], voices: Mapping[str, tuple[float, ...]]
) -> dict[str, str]:
    """The names typed for the labels of a note, but for those that another voice there, nothing
    like this one, goes by: two people would be one in it. `voices` are the labels', as far as they
    are known."""
    held = dict(typed)
    while clashes := [
        label
        for label in held
        if label in voices
        and any(
            _same(held.get(other, other), held[label])
            and closeness(voices[label], [voice]) < UNLIKE_SIMILARITY
            for other, voice in voices.items()
            if other != label
        )
    ]:
        for label in clashes:
            del held[label]
    return held


@dataclass(frozen=True)
class Refusal:
    """Why a voice is not learned under a name."""

    why: str
    known_as: str | None = None  # the name it is known by, if that is why
    two_there: bool = False  # people under the name


@dataclass(frozen=True)
class Heard:
    """What the labels of a note are in its recording."""

    speakers: dict[str, str]  # label -> the diarizer's speaker, whose voice is to be learned
    missed: dict[str, Refusal]  # by label
    held: dict[str, str]  # label -> the name typed for it, when the note can take it


def hear(
    markdown: str,
    names: Mapping[str, str],
    typed: Mapping[str, str],
    there: Diarization,
    echoes: Container[str],
    own: Container[str],
) -> Heard:
    """Whose voice each label with a name is, and which of the names typed the note can take.
    `own` are the labels of the user's side."""
    spans = note_speakers(markdown, max((turn.end for turn in there.segments), default=0.0))
    ours = {label for label in spans if label in own or is_room_label(label)}
    found, missed = voices_of_labels(spans, names, there, echoes, ours)
    lines, loudest = _in_the_lines(spans, there, echoes, ours)
    voices = {
        label: there.voices[who]
        for label, who in loudest.items()
        if who in there.voices
        and lines[label][who] >= max(h[who] for k, h in lines.items() if k not in ours)
    }
    held = names_that_hold(typed, voices)
    found = {label: who for label, who in found.items() if label not in typed or label in held}
    # A voice is made of every turn there was, the echo's among them.
    speakers, scraps = worth_learning(found, there.segments)
    refused = {
        label: Refusal(why, two_there=why == SOMEBODY_ELSE)
        for label, why in (missed | scraps).items()
    }
    return Heard(speakers, refused, held)


@dataclass(frozen=True)
class Lesson:
    """The profiles with the voices of a recording learned, and what there is to tell of it."""

    profiles: list[VoiceProfile]
    missed: dict[str, Refusal]  # by label
    taken: Counter[tuple[str, str]]  # whose samples went to whom -> how many


@dataclass(frozen=True)
class _Kept:
    """A sample the profiles hold: whose it was, and whose it is when the lesson is over."""

    sample: VoiceSample
    was: str
    now: str


def teach(
    known: list[VoiceProfile],
    heard: Mapping[str, VoiceSample],
    names: Mapping[str, str],
    asked: Container[str],
    own: Iterable[str] = (),
) -> Lesson:
    """Keep the voice of each label under its name, in the place of what that person had from the
    same recording (`_gives_way`). The labels `asked` for take along what others had of their voice
    (`_shared_out`). `own` are the names of the user's side."""
    mine = {name.casefold() for name in own}
    missed: dict[str, Refusal] = {}
    while True:
        taught = {label: sample for label, sample in heard.items() if label not in missed}
        kept = _shared_out(known, taught, names, asked, mine)
        left = [k for k in kept if not _gives_way(k, kept, taught, names)]
        refused = {
            label: why
            for label, sample in taught.items()
            if (why := _why_not(sample, names[label], left))
        }
        if not refused:
            break
        # What a refused name would have taken stays where it was, and the rest are asked again.
        missed |= refused
    samples = [(k.now, k.sample) for k in left] + [(names[k], v) for k, v in taught.items()]
    taken = Counter((k.was, k.now) for k in kept if not _same(k.was, k.now))
    respelled = (names[k] for k in taught if k != names[k] and _same(k, names[k]))
    return Lesson(_profiles(known, samples, respelled), missed, taken)


def _gives_way(
    one: _Kept, kept: list[_Kept], taught: Mapping[str, VoiceSample], names: Mapping[str, str]
) -> bool:
    """Whether a person has a better sample of the same recording now. Where the two are unlike,
    one is somebody else's: another note of the recording may count its speakers in another order.
    Which, only what there is of the person from other recordings can tell (`_why_not`)."""
    session = one.sample.session
    elsewhere = any(_same(k.now, one.now) and k.sample.session != session for k in kept)
    return any(
        _same(one.now, names[label])
        and session == voice.session
        and (elsewhere or closeness(voice.vector, [one.sample.vector]) >= UNLIKE_SIMILARITY)
        for label, voice in taught.items()
    )


def _is_name(label: str) -> bool:
    return speaker_name_problem(label) is None


def _shared_out(
    known: list[VoiceProfile],
    taught: Mapping[str, VoiceSample],
    names: Mapping[str, str],
    asked: Container[str],
    own: Container[str],
) -> list[_Kept]:
    """Every sample the profiles hold, with whose it is now. A name asked for takes what anybody had
    of its voice from this very recording, and a "Speaker 1" does not: whoever typed a name for it
    did not see whose voice it is known as. From whom the note means by a label, when the voice is
    theirs, it takes all they had but for what is somebody else's."""
    kept = []
    for profile in known:
        # Nobody else goes by such a name in a note, so the note cannot say whom it means.
        nameless = is_room_label(profile.name) or profile.name.casefold() in own
        takers = {label: voice for label, voice in taught.items() if nameless or label in asked}
        meant = {
            label
            for label, voice in takers.items()
            if (nameless or _same(profile.name, label))
            and closeness(voice.vector, _vectors(profile.samples)) >= PERSON_SIMILARITY
        }
        for sample in profile.samples:
            alike = {k: closeness(voice.vector, [sample.vector]) for k, voice in takers.items()}
            takes = [
                label
                for label, voice in takers.items()
                if (alike[label] >= LIKELY_SIMILARITY and label in meant)
                or (
                    alike[label] >= PERSON_SIMILARITY
                    and sample.session == voice.session
                    and (nameless or _is_name(label))
                )
            ]
            taker = max(takes, key=alike.__getitem__, default=None)
            now = profile.name if taker is None else names[taker]
            kept.append(_Kept(sample, profile.name, now))
    return kept


def _same(name: str, other: str) -> bool:
    """One person: the profiles take a name in other letters for the same one. A label may have been
    written by hand, in any way."""
    return one_way(name).casefold() == one_way(other).casefold()


def _why_not(voice: VoiceSample, name: str, kept: list[_Kept]) -> Refusal | None:
    """Why a voice is not to be learned under a name while these are the samples kept; None when it
    is."""
    theirs: list[_Kept] = []
    others: defaultdict[str, list[VoiceSample]] = defaultdict(list)
    for k in kept:
        if _same(k.now, name):
            theirs.append(k)
        else:
            others[k.now].append(k.sample)
    own = [k.sample for k in theirs if _same(k.was, name)]
    if own and closeness(voice.vector, _vectors(own)) < UNLIKE_SIMILARITY:
        return Refusal(
            "their voice is nothing like the one known by that name. Give another person another "
            "name; if the voice known is the wrong one, `tapeback voices forget` it first"
        )
    like = {who: closeness(voice.vector, _vectors(samples)) for who, samples in others.items()}
    nearest = max(like, key=like.__getitem__, default=None)
    if nearest is None or like[nearest] < PERSON_SIMILARITY:
        return None
    known = closeness(voice.vector, [k.sample.vector for k in theirs])
    if known - like[nearest] >= PERSON_MARGIN:
        return None
    return Refusal(f"their voice is the one known as {nearest}", nearest)


def _vectors(samples: Iterable[VoiceSample]) -> list[tuple[float, ...]]:
    return [sample.vector for sample in samples]


def _profiles(
    known: list[VoiceProfile], samples: list[tuple[str, VoiceSample]], respelled: Iterable[str]
) -> list[VoiceProfile]:
    """The profiles of whoever has a sample: a name known keeps its place, and its letters but for
    the respelled. An older tapeback told Ann from ann, and they may be two."""
    people = {profile.name: replace(profile, samples=()) for profile in known}
    for name, sample in samples:
        alike = (one for one in people if _same(one, name))
        key = name if name in people else next(alike, name)
        new = VoiceProfile(id=str(uuid.uuid4()), name=name, samples=())
        person = people.setdefault(key, new)
        if sample not in person.samples:
            people[key] = replace(person, samples=(*person.samples, sample))
    letters = {name.casefold(): name for name in respelled}
    return [
        replace(person, name=letters.get(person.name.casefold(), person.name))
        for person in people.values()
        if person.samples
    ]
