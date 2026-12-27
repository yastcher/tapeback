"""From what GigaAM and Parakeet give, parts of words with their times, to a note's words and
segments."""

import pytest

from tapeback._transducer import segments_of, words_of


def words(*tokens: tuple[str, int, int]) -> list[tuple[str, float, float]]:
    return [(word.word, word.start, word.end) for word in words_of(tokens)]


def test_a_word_lasts_from_its_first_letter_to_its_last():
    """Parakeet puts a comma where the pause after the word ends: counted in, the pause would
    hide from the note, and the word would reach into another person's turn."""
    found = words(
        ("▁Hel", 0, 80), ("lo", 80, 160), (",", 900, 940), ("▁wor", 1000, 1080), ("ld", 1080, 1200)
    )

    assert found == [(" Hello,", 0.0, 0.16), (" world", 1.0, 1.2)]


def test_a_space_on_its_own_opens_the_word_after_it():
    assert words(("▁", 0, 40), ("9", 700, 800), (" a", 900, 940), ("m", 940, 990)) == [
        (" 9", 0.7, 0.8),
        (" am", 0.9, 0.99),
    ]


def test_an_opening_quote_is_part_of_the_word_and_not_of_its_time():
    assert words(('▁"', 0, 40), ("Yes", 100, 200), ('"', 300, 340)) == [(' "Yes"', 0.1, 0.2)]


@pytest.mark.parametrize(
    ("tokens", "text"),
    [
        ([("▁So", 0, 100), ("▁—", 200, 240), ("▁go", 300, 400)], [" So —", " go"]),
        ([("▁—", 0, 40), ("▁So", 100, 200), ("▁go", 300, 400)], [" — So", " go"]),
        ([("▁—", 0, 40), ("▁", 100, 140), (".", 200, 240)], []),
    ],
    ids=["after a word", "first of all", "nothing else"],
)
def test_a_dash_is_not_a_word(tokens, text):
    """It would have a speaker of its own, by the silence it stands in."""
    assert [word for word, _, _ in words(*tokens)] == text


def test_every_word_counts_as_sure():
    """Neither model says how sure it is, and a doubtful word is in italics in the note."""
    assert [word.probability for word in words_of([("▁So", 0, 100), ("▁go", 300, 400)])] == [
        1.0
    ] * 2


@pytest.mark.parametrize(
    ("pause_ms", "text"), [(499, ["so go"]), (500, ["so", "go"]), (501, ["so", "go"])]
)
def test_a_pause_of_half_a_second_ends_a_segment(pause_ms, text):
    """A reply of the other side stands in it, and not after everything this one said."""
    end = 100 + pause_ms
    segments = segments_of(words_of([("▁so", 0, 100), ("▁go", end, end + 100)]))

    assert [segment.text for segment in segments] == text


@pytest.mark.parametrize("mark", [".", "!", "?", "…", '."', "?»", ".)"])
def test_the_end_of_a_sentence_ends_a_segment(mark):
    segments = segments_of(words_of([("▁So", 0, 100), (mark, 100, 110), ("▁Go,", 120, 200)]))

    assert [(s.text, s.start, s.end) for s in segments] == [
        (f"So{mark}", 0.0, 0.1),
        ("Go,", 0.12, 0.2),
    ]
    assert [[word.word for word in s.words or ()] for s in segments] == [[f" So{mark}"], [" Go,"]]


def test_a_point_inside_a_word_does_not():
    segments = segments_of(words_of([("▁v2.5", 0, 100), ("▁is", 120, 200), ("▁out", 220, 300)]))

    assert [segment.text for segment in segments] == ["v2.5 is out"]


def test_no_words_no_segments():
    assert segments_of([]) == []
