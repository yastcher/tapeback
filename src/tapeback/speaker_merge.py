"""One person under one label, told by voice.

Nemotron's labels are people already, short replies included: `join_same_voices` joins two
of them only when their voices are one person's (ADR-023).

pyannote splits a call into clusters, more than there are people, and gives each one's voice
an embedding (ADR-020). A cluster with a fair share of the speech and a turn of some length
is a speaker, and two speakers merge only when their voices are one person's. So is a
cluster with a fair share whose voice is no one else's: someone who only ever answered
briefly, or anyone in a short recording. Any other is a fragment: a few words of a speaker
in other conditions, speech a lagging connection garbled, two people at once. It joins the
speaker whose voice it clearly is, or its turns go, and `assign_speakers` gives its words to
the nearest speaker left.

Measured on recorded calls (docs/spec/2026-10-06-diarization.md): one voice in two calls
had cosine 0.87-0.97, different voices 0.20-0.29. The spectral merge this replaces
compared long-term spectra, which a call's codec makes alike for everyone, and joined
voices that far apart.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from itertools import pairwise

import numpy as np

from tapeback.models import Diarization, DiarizationSegment

# A cluster with less of the call's speech than this is a fragment, not a speaker...
MINOR_SPEECH_SHARE = 0.05
# ...and one that never spoke this long at a stretch is a speaker only by a voice like
# no one's: on recorded calls every speaker had a turn of 11.7 s or more, the fragments
# 7.4 s at most, however short the call made their share.
MIN_LONGEST_TURN_SECONDS = 10.0
# A fragment joins the speaker whose voice it resembles this much or more; under it for
# every speaker, its voice is no one's...
JOIN_SIMILARITY = 0.5
# ...and joins only when no other speaker comes within this of it: a fragment of two
# voices at once resembles both and belongs to neither.
JOIN_MARGIN = 0.15
# Two speakers whose voices are this alike are one person under two labels.
SAME_VOICE_SIMILARITY = 0.8

# A voice is the mean over this many pieces of speech, none longer or shorter than these.
PIECES = 16
PIECE_SECONDS = 6.0
SHORTEST_PIECE_SECONDS = 2.0


def join_same_voices(diarization: Diarization) -> list[DiarizationSegment]:
    """The segments with everyone under the label of their larger part. No label is dropped:
    the ones who spoke little are people too."""
    speech = _speech(diarization.segments)
    by_size = sorted(speech, key=lambda s: (-speech[s], s))
    return _relabel(diarization.segments, _merge_split_speakers(by_size, _voices(diarization)))


def merge_speakers_by_voice(diarization: Diarization) -> list[DiarizationSegment]:
    """The segments relabeled: one person split in two made one, each other cluster joined
    to its speaker, kept as a speaker of its own, or dropped. Without the voice of any
    cluster with a fair share, the segments as they came."""
    return _relabel(diarization.segments, _labels(diarization))


def guessed_share(diarization: Diarization) -> float:
    """How much of the speech merge_speakers_by_voice gave to a speaker by a lesser likeness than
    one person's, or dropped, from 0 to 1: it may be anyone's."""
    label, voices = _labels(diarization), _voices(diarization)
    guessed = [
        cluster
        for cluster, owner in label.items()
        if owner != cluster and (owner is None or not _same_voice(cluster, owner, voices))
    ]
    return speech_share(diarization.segments, guessed)


def speech_share(segments: Iterable[DiarizationSegment], speakers: Iterable[str]) -> float:
    """How much of the speech is theirs, from 0 to 1."""
    speech = _speech(segments)
    total = sum(speech.values())
    return sum(speech[speaker] for speaker in speakers) / total if total else 0.0


def _labels(diarization: Diarization) -> dict[str, str | None]:
    """Each cluster's speaker, by the label of one of their clusters; None for a dropped one."""
    voices = _voices(diarization)
    speech = _speech(diarization.segments)
    longest = _longest_turn(diarization.segments)
    total = sum(speech.values())
    by_size = sorted(speech, key=lambda s: (-speech[s], s))
    fair = {s for s in by_size if speech[s] >= MINOR_SPEECH_SHARE * total}
    if not any(s in voices for s in fair):
        return {s: s for s in speech}
    speakers = [s for s in by_size if s in fair and longest[s] >= MIN_LONGEST_TURN_SECONDS]
    label = _merge_split_speakers(speakers, voices)
    for cluster in by_size:
        if cluster not in label:
            label[cluster] = _owner(cluster, speakers, voices, label, fair)
            if label[cluster] == cluster:
                speakers.append(cluster)
    return label


def _relabel(
    segments: Iterable[DiarizationSegment], label: Mapping[str, str | None]
) -> list[DiarizationSegment]:
    """Each segment under its speaker's label; one whose speaker has none is dropped."""
    return [
        DiarizationSegment(speaker=owner, start=seg.start, end=seg.end)
        for seg in segments
        if (owner := label[seg.speaker]) is not None
    ]


def _merge_split_speakers(
    speakers: list[str], voices: dict[str, np.ndarray]
) -> dict[str, str | None]:
    """Each speaker's label: a larger speaker's whose voice it shares, else its own.

    speakers come largest first, so a person keeps the label of their larger part. A
    speaker without a voice keeps its own: there is nothing to compare.
    """
    label: dict[str, str | None] = {}
    for speaker in speakers:
        twin = next(
            (
                other
                for other in speakers
                if label.get(other) == other and _same_voice(speaker, other, voices)
            ),
            None,
        )
        label[speaker] = twin or speaker
    return label


def _owner(
    cluster: str,
    speakers: list[str],
    voices: dict[str, np.ndarray],
    label: dict[str, str | None],
    fair: set[str],
) -> str | None:
    """The speaker whose voice a cluster clearly is. A voice that is no one's, or none to
    compare, makes a cluster with a fair share a speaker of its own: the cluster itself.
    None for a smaller one, and for one like two speakers at once."""
    closest: dict[str, float] = {}
    for speaker in speakers:
        person = label[speaker]
        if cluster in voices and speaker in voices and person is not None:
            similarity = float(voices[cluster] @ voices[speaker])
            closest[person] = max(similarity, closest.get(person, similarity))
    owner = max(closest, key=closest.__getitem__, default=None)
    if owner is None or closest[owner] < JOIN_SIMILARITY:
        return cluster if cluster in fair else None
    others = [similarity for person, similarity in closest.items() if person != owner]
    if others and closest[owner] - max(others) < JOIN_MARGIN:
        return None
    return owner


def only_speaker(diarization: Diarization) -> str | None:
    """The speaker beside whom everyone else together says less than a speaker would, whoever is
    only guessed to be this one among them; None when there is a second one, or nobody."""
    speech = _speech(diarization.segments)
    speaker = max(speech, key=speech.__getitem__, default=None)
    others = sum(seconds for other, seconds in speech.items() if other != speaker)
    may_be_others = MINOR_SPEECH_SHARE - diarization.unsure
    return speaker if others < may_be_others * sum(speech.values()) else None


def _same_voice(one: str, other: str, voices: dict[str, np.ndarray]) -> bool:
    return (
        one in voices
        and other in voices
        and float(voices[one] @ voices[other]) >= SAME_VOICE_SIMILARITY
    )


def _voices(diarization: Diarization) -> dict[str, np.ndarray]:
    return {speaker: unit(vector) for speaker, vector in diarization.voices.items()}


def _speech(segments: Iterable[DiarizationSegment]) -> dict[str, float]:
    speech: dict[str, float] = defaultdict(float)
    for seg in segments:
        speech[seg.speaker] += seg.end - seg.start
    return dict(speech)


def _longest_turn(segments: Iterable[DiarizationSegment]) -> dict[str, float]:
    longest: dict[str, float] = defaultdict(float)
    for seg in segments:
        longest[seg.speaker] = max(longest[seg.speaker], seg.end - seg.start)
    return dict(longest)


def own_speech(segments: Iterable[DiarizationSegment], speaker: str) -> list[tuple[float, float]]:
    """The stretches, in time order, where this speaker talks and nobody else does."""
    segments = list(segments)
    edges = sorted(
        [(seg.start, 1, seg.speaker) for seg in segments]
        + [(seg.end, -1, seg.speaker) for seg in segments]
    )
    talking: Counter[str] = Counter()
    stretches: list[tuple[float, float]] = []
    for (since, step, who), (until, *_) in pairwise(edges):
        talking[who] += step
        if until > since and set(+talking) == {speaker}:
            goes_on = stretches and stretches[-1][1] == since
            stretches.append((stretches.pop()[0] if goes_on else since, until))
    return stretches


def voice_pieces(segments: Iterable[DiarizationSegment], speaker: str) -> list[tuple[float, float]]:
    """The cuts of a recording a speaker's voice is made of, each the second it starts at and its
    length: up to PIECES of their own speech, the longest, and of equally long ones those spread
    over the call, since a voice changes with the hour and the microphone."""
    cuts = [
        (at, min(PIECE_SECONDS, end - at))
        for start, end in own_speech(segments, speaker)
        for at in np.arange(start, end, PIECE_SECONDS).tolist()
        if end - at >= SHORTEST_PIECE_SECONDS
    ]
    if not cuts:
        return []
    taken = sorted((seconds for _, seconds in cuts), reverse=True)[:PIECES]
    longer = [cut for cut in cuts if cut[1] > taken[-1]]
    equal = [cut for cut in cuts if cut[1] == taken[-1]]
    wanted = len(taken) - len(longer)
    return sorted(longer + [equal[i * len(equal) // wanted] for i in range(wanted)])


def unit(vector: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(vector))
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array
