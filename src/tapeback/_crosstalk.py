"""Words heard in both channels of a call, and which of them each was said in.

The other side comes out of the loudspeakers into the user's microphone, and the user's voice comes
back from somebody's loudspeakers there. What came over is told by its sound: it is the other
channel's, later by a delay that holds through the call. Two people who say the same words, at once
or in answer, each make a sound of their own, and a copy may well be the louder one (ADR-025).
"""

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from tapeback.models import Segment, Word

# Sounds are compared below half of this, the highs of speech raised to the level of its lows...
COMPARED_RATE = 8000
PREEMPHASIS = 0.95
# ...and at the frequencies that have this part of the average strength.
SILENT = 0.01
# How much later a copy may be, from and to, in seconds. The microphone hears the loudspeakers: a
# headset took 4 to 34 ms, and Bluetooth takes ten times as long.
FROM_LOUDSPEAKERS = (0.0, 0.5)
# The call brings the user's voice back, over the network twice. Sooner than that it has only the
# reflections of the other side's own room.
OVER_THE_NETWORK = (0.1, 2.5)
# Within a call it moves this much: a jitter buffer, or a headset put on instead of loudspeakers.
DRIFT_SECONDS = 0.06
# Each of so many pieces of the call, this long, names the delay it hears, and most name the true
# one. With no copy there they name any, and none does harm: what came over is told by its sound.
PIECES = 200
PIECE_SECONDS = 4.0
# A room goes on sounding after the voice.
ROOM_SECONDS = 0.06
ONSET_SECONDS = 0.004
# The path from one channel to the other is measured on a phrase and this much around it.
AROUND_SECONDS = 1.0
FRAME_SECONDS = 0.25
# A model may place the two copies of a word this far from each other, and either of them so far
# from its sound.
JITTER_SECONDS = 0.5
MARGIN_SECONDS = 0.05
# A word came over when the other channel's sound makes up this much of its own: the same word, or
# one heard as another.
SAME_WORD_SHARE = 0.3
ANY_WORD_SHARE = 0.5
# One word of a longer phrase may be like the other channel by chance.
COPIED_WORDS = 2


@dataclass(frozen=True)
class Channel:
    phrases: list[Segment]
    sound: np.ndarray  # as it was recorded


def drop_crosstalk(
    mic: Channel, monitor: Channel, sample_rate: int, on_status: Callable[[str], None]
) -> tuple[list[Segment], list[Segment]]:
    """Both sides of a call, each without the words said on the other one."""
    here, there = _Sound(mic.sound, sample_rate), _Sound(monitor.sound, sample_rate)
    mine, copied = _said_here(mic.phrases, here, monitor.phrases, there, FROM_LOUDSPEAKERS)
    if copied:
        on_status(
            f"Left out {copied} of {_count(mic.phrases)} words of your side: the other side, "
            "heard from your loudspeakers."
        )
    # With what is left of the first side, so that no word can go from both.
    theirs, copied = _said_here(monitor.phrases, there, mine, here, OVER_THE_NETWORK)
    if copied:
        on_status(
            f"Left out {copied} of {_count(monitor.phrases)} words of the other side: your own "
            "voice, back from their loudspeakers."
        )
    return mine, theirs


class _Sound:
    """A channel as it is compared: its lows, with the spectrum of speech evened out."""

    def __init__(self, samples: np.ndarray, sample_rate: int) -> None:
        self._samples = samples
        self._step = max(1, sample_rate // COMPARED_RATE)
        self.rate = sample_rate / self._step

    def piece(self, start: int, length: int) -> np.ndarray:
        """`length` samples of the compared rate from `start` on, silence beyond either end."""
        first, last = max(0, start), min(start + length, len(self._samples) // self._step)
        out = np.zeros(length, dtype=np.float32)
        if last > first:
            raw = self._samples[first * self._step : last * self._step].astype(np.float32)
            out[first - start : last - start] = raw.reshape(-1, self._step).mean(axis=1)
        out[1:] -= PREEMPHASIS * out[:-1]
        return out


def _said_here(
    phrases: list[Segment],
    here: _Sound,
    others: list[Segment],
    there: _Sound,
    way: tuple[float, float],
) -> tuple[list[Segment], int]:
    """The phrases of one channel without the words that came over from the other, and how many
    words those were."""
    if not phrases or not others:
        return phrases, 0
    delay = _delay(here, there, others, way)
    seconds = delay / here.rate
    said_there: defaultdict[str, list[float]] = defaultdict(list)
    for word in sorted(_words(others), key=lambda word: word.start):
        said_there[_letters(word)].append(word.start + seconds)
    said_there.pop("", None)  # a mark on its own is no word
    left: list[Segment] = []
    copied = 0
    for phrase in phrases:
        words = phrase.words or []
        same = [_stands_near(word, said_there[_letters(word)]) for word in words]
        if any(same):
            came_over = _came_over(same, _shares(words, here, there, delay))
            copied += sum(came_over)
            left += _without(phrase, came_over)
        else:
            left.append(phrase)
    return left, copied


def _delay(here: _Sound, there: _Sound, said: list[Segment], way: tuple[float, float]) -> int:
    """How many samples later the sound of `there` is in `here`, asked where somebody speaks."""
    size = int(PIECE_SECONDS * here.rate)
    earliest, latest = (int(seconds * here.rate) for seconds in way)
    middle = (earliest + latest) // 2
    starts = [int(phrase.start * here.rate) for phrase in said]
    votes = []
    for start in starts[:: len(starts) // PIECES + 1]:
        cross, _ = _spectra(here.piece(start + middle, size), there.piece(start, size), size)
        votes.append(middle + _peak(cross, earliest - middle, latest - middle))
    votes = np.sort(votes)
    agreed = np.searchsorted(votes, votes + 2 * DRIFT_SECONDS * here.rate) - np.arange(len(votes))
    first = int(agreed.argmax())
    return int(np.median(votes[first : first + agreed[first]]))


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


def _shares(words: list[Word], here: _Sound, there: _Sound, delay: int) -> list[float]:
    """For each word of a phrase, the part of its sound the other channel's makes up."""
    rate = here.rate
    start = int((words[0].start - AROUND_SECONDS) * rate)
    length = int((words[-1].end + AROUND_SECONDS) * rate) - start
    drift = int(DRIFT_SECONDS * rate)
    earliest = max(0, delay - drift)
    sound = here.piece(start, length)
    arrived = _arrived(sound, there.piece(start - earliest, length), delay + drift - earliest, rate)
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
    size = int(FRAME_SECONDS * rate)
    if len(here) < size:
        return np.zeros_like(here)
    cross, power = _spectra(here, there, size)
    onset = max(0, _peak(cross, 0, latest + 1) - int(ONSET_SECONDS * rate))
    path = np.fft.irfft(cross / (power + SILENT * power.mean() + 1e-9))
    path = path[onset : onset + int((ONSET_SECONDS + ROOM_SECONDS) * rate)]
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
        # The phrase is a copy, and a sound too poor to show it is no reason to keep a word of it.
        return [a or b for a, b in zip(came_over, same, strict=True)]
    return came_over if copied >= COPIED_WORDS else [False] * len(came_over)


def _without(phrase: Segment, gone: list[bool]) -> Iterator[Segment]:
    """What is left of a phrase, if anything is."""
    if not any(gone):
        yield phrase
        return
    words = [word for word, out in zip(phrase.words or (), gone, strict=True) if not out]
    if words:
        yield phrase.cut_to(words)


def _stands_near(word: Word, starts: list[float]) -> bool:
    after = bisect_left(starts, word.start)
    return any(
        abs(at - word.start) <= JITTER_SECONDS for at in starts[max(0, after - 1) : after + 1]
    )


def _words(phrases: list[Segment]) -> Iterator[Word]:
    return (word for phrase in phrases for word in phrase.words or ())


def _count(phrases: list[Segment]) -> int:
    return sum(1 for _ in _words(phrases))


def _letters(word: Word) -> str:
    return re.sub(r"\W", "", word.word).casefold()
