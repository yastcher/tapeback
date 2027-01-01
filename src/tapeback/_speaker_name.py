"""What may stand as a speaker's name in a note: one rule for the user's own name, a
voice profile's and the one given in advance."""

import re
from collections.abc import Iterable

from tapeback import const

_NUMBERED_LABEL = re.compile(
    re.escape(const.SPEAKER_LABEL_FMT).replace(r"\{\}", r"\d+"), re.IGNORECASE
)
_ROOM_LABEL = re.compile(
    re.escape(const.SPEAKER_ROOM_LABEL_FMT).replace(r"\{\}", r"\d+"), re.IGNORECASE
)


def is_room_label(name: str) -> bool:
    """A microphone label, not a name a voice can go by."""
    return (
        name.casefold() == const.SPEAKER_ROOM.casefold() or _ROOM_LABEL.fullmatch(name) is not None
    )


def is_numbered_label(name: str) -> bool:
    """A remote speaker's label, for a voice tapeback does not know."""
    return _NUMBERED_LABEL.fullmatch(name) is not None


def speaker_name_problem(name: str, *, reserved: Iterable[str] = ()) -> str | None:
    """Why name cannot stand as a speaker in a note, or None when it can.

    tapeback's own labels are refused, "Other" and "Speaker N" always and `reserved`
    besides: a person under one of them would read as a speaker tapeback did not know.
    """
    if not name or name != name.strip():
        return "it is empty, or starts or ends with a space"
    try:
        name.encode()
    except UnicodeEncodeError:
        return "it is not valid UTF-8"
    if any(char in const.SPEAKER_NAME_FORBIDDEN for char in name):
        return "it holds one of * : [ ] , or a line break"
    own = {label.casefold() for label in (const.SPEAKER_OTHER, *reserved)}
    if name.casefold() in own or is_numbered_label(name):
        return "it is one of tapeback's own labels"
    return None


def other_name_problem(name: str, your_name: str) -> str | None:
    """Why name cannot stand for the other side of a call, or None when it can."""
    if is_room_label(name):
        return "it is a room label"
    return speaker_name_problem(name, reserved=[const.SPEAKER_YOU, your_name])
