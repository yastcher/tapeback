"""Words of the other side that the microphone heard out of the loudspeakers.

They are told by their sound: it is the call's, later by a delay that holds through the call. Two
people who say the same words, at once or in answer, each make a sound of their own, and a copy may
well be the louder one (ADR-025).

The user's own voice comes back into the call from somebody's loudspeakers, too, and there nothing
is left out: what the microphone has before the call may as well be said by somebody beside it.
"""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from tapeback.models import Segment, Word

# Sounds are compared below half of this, the highs of speech raised to the level of its lows...
COMPARED_RATE = 8000
PREEMPHASIS = 0.95
# ...and at the frequencies that have this part of the average strength.
SILENT = 0.01
# How much later the microphone may be than the call, in seconds, from and to: a headset took 4 to
# 34 ms, Bluetooth takes ten times as long, and the two sides of a file may stand some apart.
LATER = (-0.2, 1.0)
# Two microphones on one table are as far apart as this. Earlier than that the microphone has the
# user's own voice first, in a program that lets them hear themselves...
ONE_TABLE = 0.003
# ...or the file has its sides apart. Loudspeakers play all that the other side says: then this
# much of it stands in the microphone.
NEARLY_ALL = 0.92
# The delay holds within this, and a copy is looked for within as much either way.
STEADY_SECONDS = 0.02
LOOKED_FOR_SECONDS = 0.06
# Two devices count their samples by clocks of their own, some parts in a million apart, and in an
# hour the delay may come to this.
CLOCKS_APART = 200
IN_AN_HOUR = (-2.5, 1.0)
# Each of so many phrases, or the first seconds of it, names the delay it hears, and most of those
# around it name the true one. With no copy there they name any, and none does harm: what came over
# is told by its sound.
PIECES = 200
PIECE_SECONDS = 4.0
PIECES_AROUND = 10
# A room goes on sounding after the voice.
ROOM_SECONDS = 0.06
# The path from one channel to the other is measured on a phrase and this much around it.
AROUND_SECONDS = 1.0
FRAME_SECONDS = 0.25
# A model may place the two copies of a word this far from each other, and either of them so far
# from its sound.
MISPLACED_SECONDS = 0.5
MARGIN_SECONDS = 0.05
# A word came over when the other channel's sound makes up this much of its own: the same word, or
# one heard as another.
SAME_WORD_SHARE = 0.3
ANY_WORD_SHARE = 0.5
# When half of a phrase came over, so much is enough for the words of it that are the same: a room
# may leave them no more. With less, one may be the user's own, said in the same breath.
SOMETHING_OF_IT = 0.1
# One word of a longer phrase may be like the other channel by chance.
COPIED_WORDS = 2


@dataclass(frozen=True)
class Channel:
    phrases: list[Segment]
    sound: np.ndarray  # as it was recorded


def drop_crosstalk(
    mic: Channel, monitor: Channel, sample_rate: int, on_status: Callable[[str], None]
) -> list[Segment]:
    """The user's side of a call, without what the microphone heard out of the loudspeakers."""
    mine, theirs = mic.phrases, monitor.phrases
    if not mine or not theirs:
        return mine
    here, there = _Sound(mic.sound, sample_rate), _Sound(monitor.sound, sample_rate)
    pace = _pace(here, there, theirs)
    played = _followed(here, there, theirs, LATER, pace)
    own = _followed(there, here, mine, (-LATER[1], -LATER[0]), -pace)
    played = replace(played, apart=played.share >= max(NEARLY_ALL, own.share))
    left, copied = _without(mine, _copies(mine, here, theirs, there, played))
    if copied:
        on_status(
            f"Left out {copied} of {_count(mine)} words of your side: the other side, "
            "heard from your loudspeakers."
        )
    return left


class _Sound:
    """A channel as it is compared: its lows, with the spectrum of speech evened out."""

    def __init__(self, samples: np.ndarray, sample_rate: int) -> None:
        self._samples = samples
        self._step = max(1, sample_rate // COMPARED_RATE)
        self.rate = sample_rate / self._step

    def piece(self, start: int, length: int, pace: float = 0.0) -> np.ndarray:
        """`length` samples of the compared rate from `start` on, silence beyond either end. By a
        clock that runs `pace` of a sample ahead at each."""
        at = np.round((start + np.arange(length) * (1 - pace)) * self._step).astype(np.int64)
        low, high = int(at[0]), int(at[-1]) + self._step
        first, last = max(0, low), max(0, min(high, len(self._samples)))
        raw = np.zeros(high - low + 1)
        raw[first - low + 1 : max(first, last) - low + 1] = self._samples[first:last]
        sums = np.cumsum(raw)
        out = (sums[at - low + self._step] - sums[at - low]) / self._step
        out[1:] -= PREEMPHASIS * out[:-1]
        return out.astype(np.float32)


@dataclass(frozen=True)
class _Delay:
    """How many samples later one channel's sound stands in the other, followed through the call."""

    at: np.ndarray  # where the phrases asked about begin
    later: np.ndarray  # the delay there, as if both clocks kept one pace
    pace: float  # what every sample of the call adds to it
    share: float  # of all that is said there, by time: what is here, later by what others name too
    way: tuple[float, float]
    apart: bool = False  # the file's sides are: a copy may stand there first

    def steady(self, sample: int) -> float:
        return float(self.later[np.abs(self.at - sample).argmin()])

    def between(self, sample: int, rate: float) -> tuple[int, int] | None:
        """How much later a copy of what is said there may be, from and to; None when what stands
        here came first."""
        later, jitter = self.steady(sample), LOOKED_FOR_SECONDS * rate
        earliest, latest = (seconds * rate for seconds in self.way)
        if later >= -ONE_TABLE * rate:
            earliest = max(earliest, -ONE_TABLE * rate)
        elif not self.apart:
            return None
        moved = self.pace * sample
        return (
            round(max(earliest, later - jitter) + moved),
            round(min(latest, later + jitter) + moved),
        )


def _copies(
    phrases: list[Segment], here: _Sound, others: list[Segment], there: _Sound, delay: _Delay
) -> list[list[bool]]:
    """Which words of each phrase of one channel are the other's: it has the same word there, and
    its sound is in this one."""
    said_there: defaultdict[str, list[float]] = defaultdict(list)
    for word in sorted(_words(others), key=lambda word: word.start):
        later = delay.steady(int(word.start * here.rate)) / here.rate + delay.pace * word.start
        said_there[_letters(word)].append(word.start + later)
    said_there.pop("", None)  # a mark on its own is no word
    near, shares = [], []
    for phrase in phrases:
        words = phrase.words or []
        near.append([_near(word, said_there[_letters(word)]) for word in words])
        asked = sum(map(bool, near[-1])) >= max(1, min(COPIED_WORDS, (len(words) + 1) // 2))
        shares.append(_shares(words, here, there, delay) if asked else [0.0] * len(words))
    same = _one_for_one(near, shares)
    return [_came_over(*phrase) for phrase in zip(same, shares, strict=True)]


def _one_for_one(
    near: list[list[list[tuple[str, int]]]], shares: list[list[float]]
) -> list[list[bool]]:
    """Which words are the same as one of theirs, which is one word here as well: of two that may
    be it, the one with more of its sound."""
    same = [[False] * len(phrase) for phrase in near]
    places = [(n, at) for n, phrase in enumerate(near) for at in range(len(phrase))]
    taken: set[tuple[str, int]] = set()
    for n, at in sorted(places, key=lambda place: -shares[place[0]][place[1]]):
        free = next((word for word in near[n][at] if word not in taken), None)
        if free is not None:
            taken.add(free)
            same[n][at] = True
    return same


def _followed(
    here: _Sound, there: _Sound, said: list[Segment], way: tuple[float, float], pace: float
) -> _Delay:
    """How much later the sound of `there` is in `here`, asked where somebody speaks there."""
    asked = _pieces(said)
    votes = _votes(here, there, asked, way, pace)
    later = []
    seconds = backed = 0.0
    for n, (phrase, vote) in enumerate(zip(asked, votes, strict=True)):
        around = votes[max(0, n - PIECES_AROUND) : n + PIECES_AROUND + 1]
        # Its own counts twice: of two that are as good, a piece knows better about itself.
        agreed, many = _most(np.append(around, vote), STEADY_SECONDS * here.rate)
        others = many - 2
        later.append(agreed)
        seconds += phrase.end - phrase.start
        if others > 0 and abs(vote - agreed) <= STEADY_SECONDS * here.rate / 2:
            backed += phrase.end - phrase.start
    at = np.array([int(phrase.start * here.rate) for phrase in asked])
    return _Delay(at, np.array(later), pace, backed / seconds if seconds else 0.0, way)


def _pace(here: _Sound, there: _Sound, said: list[Segment]) -> float:
    """How much every sample of the call adds to the delay; nothing unless twice as many phrases
    agree on a delay that grows as on one that does not."""
    asked = _pieces(said)
    votes = _votes(here, there, asked, IN_AN_HOUR, 0.0)
    at = np.array([phrase.start * here.rate for phrase in asked])
    paces = np.arange(-CLOCKS_APART, CLOCKS_APART + 1) * 1e-6
    agreed = [_most(votes - pace * at, STEADY_SECONDS * here.rate)[1] for pace in paces]
    best = int(np.argmax(agreed))
    return float(paces[best]) if agreed[best] >= 2 * agreed[CLOCKS_APART] else 0.0


def _pieces(said: list[Segment]) -> list[Segment]:
    return sorted(said, key=lambda phrase: phrase.start)[:: len(said) // PIECES + 1]


def _votes(
    here: _Sound, there: _Sound, asked: list[Segment], way: tuple[float, float], pace: float
) -> np.ndarray:
    """How many samples later each phrase said there is here; none knows where there is no sound
    at all."""
    size, earliest, latest = (int(seconds * here.rate) for seconds in (PIECE_SECONDS, *way))
    whole = size + latest - earliest
    votes = []
    for phrase in asked:
        start = int(phrase.start * here.rate)
        piece = there.piece(start, size, pace)
        piece[int((phrase.end - phrase.start) * here.rate) :] = 0  # the next one may be another's
        longer = here.piece(start + earliest + round(pace * start), whole)
        cross = np.fft.rfft(longer) * np.fft.rfft(piece, whole).conj()
        votes.append(earliest + _peak(cross, 0, latest - earliest) if cross.any() else np.nan)
    return np.array(votes)


def _most(votes: np.ndarray, width: float) -> tuple[float, int]:
    """The delay most votes name within `width` of each other, and how many those are."""
    votes = np.sort(votes)
    agreed = np.searchsorted(votes, votes + width) - np.arange(len(votes))
    first, many = int(agreed.argmax()), int(agreed.max())
    return (float(np.median(votes[first : first + many])) if many > 0 else np.nan), many


def _peak(cross: np.ndarray, earliest: int, latest: int) -> int:
    """The delay between those two at which the sounds are most alike. Every frequency counts the
    same, however weak, but for the silent ones."""
    strength = np.abs(cross)
    alike = np.abs(np.fft.irfft(cross / (strength + SILENT * strength.mean() + 1e-9)))
    return earliest + int(np.roll(alike, -earliest)[: latest - earliest].argmax())


def _spectra(here: np.ndarray, there: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The cross-spectrum of two sounds and the power of the second one, over frames of `size`
    samples, one every half of that."""
    window = np.hanning(size).astype(np.float32)
    both = [
        np.fft.rfft(
            np.lib.stride_tricks.sliding_window_view(x, size)[:: size // 2] * window, 2 * size
        )
        for x in (here, there)
    ]
    return (both[0] * both[1].conj()).sum(axis=0), np.square(np.abs(both[1])).sum(axis=0)


def _shares(words: list[Word], here: _Sound, there: _Sound, delay: _Delay) -> list[float]:
    """For each word of a phrase, the part of its sound the other channel's makes up."""
    rate = here.rate
    start = int((words[0].start - AROUND_SECONDS) * rate)
    length = int((words[-1].end + AROUND_SECONDS) * rate) - start
    between = delay.between(start, rate)
    if between is None:
        return [0.0] * len(words)
    earliest, latest = between
    sound = here.piece(start, length)
    arrived = _arrived(
        sound, there.piece(start - earliest, length, delay.pace), latest - earliest, rate
    )
    shares = []
    for word in words:
        first = max(0, int((word.start - MARGIN_SECONDS) * rate) - start)
        last = int((word.end + MARGIN_SECONDS) * rate) - start
        x, y = sound[first:last], arrived[first:last]
        powers = float(x @ x) * float(y @ y)
        shares.append(float(x @ y) ** 2 / powers if powers else 0.0)
    return shares


def _arrived(here: np.ndarray, there: np.ndarray, latest: int, rate: float) -> np.ndarray:
    """The second sound as the first one has it: through the path, up to `latest` samples long,
    that the two of them show."""
    cross, power = _spectra(here, there, int(FRAME_SECONDS * rate))
    onset = _peak(cross, 0, latest + 1)
    path = np.fft.irfft(cross / (power + SILENT * power.mean() + 1e-9))
    path = path[onset : onset + int(ROOM_SECONDS * rate)]
    whole = 1 << (len(there) + len(path)).bit_length()
    heard = np.fft.irfft(np.fft.rfft(there, whole) * np.fft.rfft(path, whole), whole)
    return np.concatenate([np.zeros(onset), heard])[: len(here)]


def _came_over(same: list[bool], shares: list[float]) -> list[bool]:
    came_over = [
        share >= (SAME_WORD_SHARE if known else ANY_WORD_SHARE)
        for known, share in zip(same, shares, strict=True)
    ]
    copied = sum(came_over)
    if 2 * copied >= len(came_over):
        return [
            is_over or (known and share >= SOMETHING_OF_IT)
            for is_over, known, share in zip(came_over, same, shares, strict=True)
        ]
    return came_over if copied >= COPIED_WORDS else [False] * len(came_over)


def _without(phrases: list[Segment], over: list[list[bool]]) -> tuple[list[Segment], int]:
    """What is left of the phrases, and how many words are not."""
    left = []
    for phrase, gone in zip(phrases, over, strict=True):
        words = [word for word, out in zip(phrase.words or (), gone, strict=True) if not out]
        if not any(gone):
            left.append(phrase)
        elif words:
            left.append(phrase.cut_to(words))
    return left, sum(map(sum, over))


def _near(word: Word, starts: list[float]) -> list[tuple[str, int]]:
    """Those of the same words of theirs that may be this one, the nearest first."""
    first = bisect_left(starts, word.start - MISPLACED_SECONDS)
    last = bisect_right(starts, word.start + MISPLACED_SECONDS)
    found = sorted(range(first, last), key=lambda at: abs(starts[at] - word.start))
    return [(_letters(word), at) for at in found]


def _words(phrases: list[Segment]) -> Iterator[Word]:
    return (word for phrase in phrases for word in phrase.words or ())


def _count(phrases: list[Segment]) -> int:
    return sum(1 for _ in _words(phrases))


def _letters(word: Word) -> str:
    return re.sub(r"\W", "", word.word).casefold()
