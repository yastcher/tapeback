"""A call in a language GigaAM does not know.

It writes what it heard in the letters it has, or next to nothing, and gives no sign of it. The
words tell: whatever people talk about in Russian or English, half of what they say is a few
hundred little words. Measured in docs/spec/2026-12-27-speech-models.md (ADR-024).
"""

import re
from collections.abc import Callable, Iterable

from tapeback._stt_models import GIGAAM
from tapeback.models import Segment
from tapeback.settings import Settings

READS_FOREIGN = f"This reads like neither Russian nor English, the languages {GIGAAM.title} knows"

COMMON_WORDS = frozenset(
    """
    а без был была были было быть будет будут бы в вам вас вообще вот все вы где да два для до его
    ее если есть еще ещё ей ему за значит знаю и из или им их к как какая какие какое какой когда
    короче которая которые который кто ладно ли м меня мне много может можно мы на надо нам нас не
    него нет ни них но ну о он она они от очень по под понятно потом потому почему при про просто
    раз с сам себя сейчас так такой там тебе тебя то тоже только тот тут ты у уже хорошо чего чем
    через что чтобы эта эти это этого этот я

    a about all also an and any are as at be because been but by can could did do does for from get
    go going good got had has have he her here his how i if in into is it its just know like make me
    more my need no not now of okay on one only or other our out over really right see she should so
    some than that the their them then there these they thing think this those time to up us very
    want was we well were what when where which who will with would yeah yes you your
    """.split()  # noqa: RUF001, SIM905 -- Russian, and a list would be a page long
)
# Of any fifty words in a row on recorded calls at least 28% were among these, of a text read
# aloud 20%, and of what it made of the languages it does not know at most 17%. All of that stood in
# Latin letters: in Cyrillic it writes Russian, however dry, and the Slavic languages, which these
# words do not tell from it.
ENOUGH_WORDS = 50
COMMON_SHARE = 0.2
# On calls people say two words a second; where it writes next to nothing, one in three or fewer.
ENOUGH_SPEECH_SECONDS = 30.0
SECONDS_A_WORD = 3.0


def doubt_language(
    settings: Settings,
    channels: Iterable[Iterable[Segment]],
    info: dict[str, str | float],
    on_status: Callable[[str], None],
) -> None:
    """Marks a transcript in another language. A language somebody named is not doubted."""
    if settings.stt_model != GIGAAM.name or settings.language != "auto":
        return
    if reads_foreign(channels, float(info.get("speech", 0.0))):
        on_status(f"Warning: {READS_FOREIGN}: the note says how to make it again.")
        info["foreign"] = True
        info["language"] = "unknown"


def reads_foreign(channels: Iterable[Iterable[Segment]], speech: float) -> bool:
    """Whether a side of the call has the words of another language, or its hours of speech
    hardly any."""
    sides = [
        re.findall(r"[^\W_]+", " ".join(segment.text for segment in side).lower())
        for side in channels
    ]
    if any(map(_strange, sides)):
        return True
    return speech >= ENOUGH_SPEECH_SECONDS and sum(map(len, sides)) * SECONDS_A_WORD < speech


def _strange(heard: list[str]) -> bool:
    words = [word for word in heard if not word.isdecimal()]
    if len(words) < ENOUGH_WORDS:
        return False
    latin = sum(bool(re.search("[a-z]", word)) for word in words)
    common = sum(word in COMMON_WORDS for word in words)
    return latin > len(words) / 2 and common / len(words) < COMMON_SHARE
