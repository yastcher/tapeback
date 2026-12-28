"""A call in a language GigaAM does not know is told by the words it wrote (ADR-024)."""

import pytest

from tapeback._foreign import reads_foreign
from tapeback.models import Segment

COMMON, OTHER = "the", "wir"


def said(common: int, other: int) -> list[Segment]:
    """One channel's words, in two segments."""
    return [
        Segment(0.0, 9.0, " ".join([COMMON] * common)),
        Segment(9.0, 30.0, " ".join([OTHER] * other)),
    ]


@pytest.mark.parametrize(
    ("common", "other", "foreign"),
    [
        (9, 41, True),
        (10, 40, False),  # a fifth of the words
        (11, 39, False),
        (9, 40, False),  # one word fewer than can be judged
        (200, 801, True),
        (200, 800, False),
    ],
)
def test_a_text_without_the_commonest_words_is_in_another_language(common, other, foreign):
    assert reads_foreign([said(common, other)], speech=25.0) is foreign


def test_each_side_of_the_call_is_judged_by_itself():
    """A lesson: the teacher's German is lost however much Russian the pupil speaks."""
    assert reads_foreign([said(500, 100), said(0, 50)], speech=300.0)
    assert not reads_foreign([said(500, 100), said(0, 49)], speech=300.0)


@pytest.mark.parametrize(
    ("words", "speech", "foreign"),
    [
        (9, 30.0, True),
        (10, 30.0, False),  # a word in three seconds
        (0, 30.0, True),
        (0, 29.9, False),  # too little to go by
    ],
)
def test_speech_with_next_to_no_words_is_in_another_language(words, speech, foreign):
    assert reads_foreign([said(words, 0)], speech=speech) is foreign


def test_a_side_that_hardly_speaks_is_no_sign():
    """Somebody who only listened: an hour of their coughs is half a minute of "speech"."""
    assert not reads_foreign([said(2, 0), said(3000, 3000)], speech=3035.0)


def test_punctuation_case_and_numbers_are_not_words():
    text = " ".join(["The, 2026 - 15%"] * 50)

    assert not reads_foreign([[Segment(0.0, 30.0, text)]], speech=25.0)


RUSSIAN, GERMAN = "выручка", "wir"  # neither is a common word of GigaAM's two languages


@pytest.mark.parametrize(
    ("russian", "german", "foreign"),
    [(50, 0, False), (30, 30, False), (29, 31, True)],
    ids=["a dry report", "as much of either", "mostly German"],
)
def test_a_dry_text_in_cyrillic_is_russian_all_the_same(russian, german, foreign):
    """A report or a list has few of the common words, and no language but a Slavic one, which they
    do not tell either, comes out in Cyrillic."""
    words = " ".join([RUSSIAN] * russian + [GERMAN] * german)

    assert reads_foreign([[Segment(0.0, 25.0, words)]], speech=25.0) is foreign


def test_a_list_of_figures_is_judged_by_its_words_alone():
    """Of 55 words 15 are common ones; the 50 numbers are of no language."""
    figures = " ".join(["the"] * 15 + ["revenue"] * 40 + ["2026"] * 50)

    assert not reads_foreign([[Segment(0.0, 60.0, figures)]], speech=60.0)


@pytest.mark.parametrize(("numbers", "foreign"), [(8, True), (9, False)])
def test_dictated_numbers_are_words_heard(numbers, foreign):
    """The model writes them in digits."""
    said = " ".join(["Счётчик", *["4512"] * numbers])

    assert reads_foreign([[Segment(0.0, 30.0, said)]], speech=30.0) is foreign
