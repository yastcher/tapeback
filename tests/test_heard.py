"""When the sound of a take was heard, read off the growth of its recorder's file: late is
not lost, and what is lost moves what comes after it. How the watch uses it:
tests/test_recorder_watch.py; what becomes of it: tests/test_takes.py."""

import numpy as np
import pytest

from tapeback._recorder_watch import _Heard

RATE = 100  # bytes a second


def _heard(*looks: tuple[float, float], spawned: float = 0.0) -> list[tuple[float, float]]:
    """Look at a file that holds so many seconds of sound at that second, for each pair.
    From which second of the sound on it goes without a break, and since when."""
    heard = _Heard("mic.wav", spawned, RATE)
    for seconds, now in looks:
        heard.look(round(seconds * RATE), now)
    return [(byte / RATE, round(second, 6)) for byte, second in heard.marks]


@pytest.mark.parametrize(
    ("looks", "marks"),
    [
        pytest.param([(0, 1), (0, 2)], [], id="nothing yet"),
        pytest.param([(0, 1), (0.25, 2)], [(0, 1.75)], id="the first sound"),
        pytest.param(
            [(0.25, 2), (1.35, 3), (2.25, 4)], [(0, 1.65)], id="as early as any look puts it"
        ),
        pytest.param(
            [(1, 1), (1, 2), (2.01, 3)], [(0, 0)], id="a little less than a second behind"
        ),
        pytest.param([(1, 1), (1, 2), (2, 3)], [(0, 0), (1, 2)], id="a second behind"),
        pytest.param(
            [(1, 1), (1, 2), (2, 3), (3, 4)],
            [(0, 0), (1, 2)],
            id="a second behind, and it stays so",
        ),
        pytest.param(
            [(1, 1), (1.5, 2.6), (2.5, 3.6)],
            [(0, 0), (1.5, 2.6)],
            id="a break between two looks is told by the third",
        ),
        pytest.param([(1, 1), (1.5, 2.6), (3.6, 3.7)], [(0, 0)], id="behind for one look"),
        pytest.param(
            [(5, 5), (5, 6), (5, 20), (9, 21), (22, 22)], [(0, 0)], id="all of it came in two goes"
        ),
        pytest.param(
            [(5, 5), (5, 6), (5, 20), (9, 21), (16, 22)],
            [(0, 0), (5, 11)],
            id="some of it was late and some lost",
        ),
        pytest.param(
            [(2, 2), (2, 3), (3, 9), (3, 10), (5, 20)],
            [(0, 0), (2, 8), (3, 18)],
            id="two breaks",
        ),
        pytest.param(
            [(2, 2), (2, 3), (3, 9), (20, 20)], [(0, 0)], id="two breaks, both of them late"
        ),
    ],
)
def test_sound_is_heard_from_the_looks_at_its_file(looks, marks):
    assert _heard(*looks) == marks


def test_no_sound_is_heard_before_its_recorder_was_started():
    assert _heard((4, 3.5), spawned=3.0) == [(0, 3.0)]


@pytest.mark.parametrize(
    ("looks", "began"),
    [
        ([(0, 1)], None),
        ([(0.25, 2)], 1.75),
        ([(2, 2), (3, 3)], 2.0),
        ([(2, 2), (2, 3)], None),
        ([(2, 2), (2, 8), (3, 9)], 8.0),
        ([(2, 2), (2, 8), (9, 9)], 2.0),
    ],
    ids=["nothing", "the first", "more of it", "no more", "after a break", "late"],
)
def test_a_look_says_since_when_what_is_new_was_heard(looks, began):
    heard = _Heard("mic.wav", 0.0, RATE)

    said = [heard.look(round(seconds * RATE), now) for seconds, now in looks]

    assert said[-1] == began


class _Sound:
    """Sound a microphone gives without a break but for what is lost, and its file: a buffer
    late, later on a busy machine, and as late as a sound server hangs."""

    def __init__(self, rnd: np.random.Generator, *, loses: bool, hangs: bool) -> None:
        self._rnd = rnd
        self._began = rnd.uniform(0.0, 20.0)
        self.length = self._began + rnd.uniform(60, 200)
        self.lost = self._times(loses, (1.3, 30.0))
        self._hung = self._times(hangs, (0.5, 20.0))

    def _times(self, any_at_all: bool, lasts: tuple[float, float]) -> list[tuple[float, float]]:
        times, at = [], self._began + self._rnd.uniform(3, 20)
        while any_at_all and at < self.length - 40:
            ends = at + self._rnd.uniform(*lasts)
            times.append((at, ends))
            at = ends + self._rnd.uniform(5, 30)
        return times

    def heard_by(self, now: float) -> float:
        lost = sum(max(0.0, min(ends, now) - begins) for begins, ends in self.lost)
        return max(0.0, now - self._began - lost)

    def in_the_file(self, now: float) -> float:
        for begins, ends in self._hung:
            if begins <= now < ends:
                return self.heard_by(begins)
        return self.heard_by(now - self._rnd.uniform(0, 0.1) - self._rnd.exponential(0.125))

    def was_heard_at(self, second: float) -> float:
        at = self._began + second
        for begins, ends in self.lost:
            at += ends - begins if at >= begins else 0.0
        return at


@pytest.mark.parametrize(
    "trouble", [{}, {"hangs": True}, {"loses": True}], ids=["none", "a server that hangs", "losses"]
)
def test_every_second_of_a_random_recording_stands_where_it_was_heard(trouble):
    """A break that was not there would put silence into a good recording."""
    rnd = np.random.default_rng(20261231)
    for _ in range(150):
        sound = _Sound(rnd, loses="loses" in trouble, hangs="hangs" in trouble)
        heard, now, size = _Heard("mic.wav", 0.0, 1000), 0.0, 0
        while now < sound.length:
            now += 1.0 + rnd.uniform(0, 0.1) + (rnd.exponential() if rnd.random() < 0.1 else 0)
            size = max(size, round(sound.in_the_file(now) * 1000))
            heard.look(size, now)

        assert len(heard.marks) == len(sound.lost) + 1
        broke = [sound.heard_by(begins) for begins, _ends in sound.lost]
        for second in range(size // 1000):
            # Where a break fell is known to a look or two.
            if all(abs(second - at) > 4 for at in broke):
                byte, since = next(m for m in reversed(heard.marks) if m[0] <= second * 1000)
                stands = since + second - byte / 1000
                assert stands == pytest.approx(sound.was_heard_at(second), abs=1.0)
