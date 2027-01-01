"""Domain models — data structures shared across modules."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Self

# What tells the speakers apart (ADR-023). Each engine errs in its own way, so each has its
# own rules after it (speaker_merge.py, diarizer.py).
type DiarizeEngine = Literal["nemotron", "pyannote"]


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class Segment:
    start: float  # seconds
    end: float  # seconds
    text: str
    words: list[Word] | None = None
    speaker: str | None = None  # None in phase 1, filled in phase 2
    # Length of the Whisper segment diarization rebuilt this one from; None if it was
    # not rebuilt. Its words can span less than that segment, which was speech.
    source_duration: float | None = None

    def cut_to(self, words: list[Word]) -> Self:
        """The same person's phrase with these of its words, one at least."""
        text = "".join(word.word for word in words).strip()
        return replace(self, start=words[0].start, end=words[-1].end, text=text, words=words)


@dataclass
class DiarizationSegment:
    """A continuous speech segment from one speaker."""

    speaker: str  # "SPEAKER_00", "SPEAKER_01", ...
    start: float  # seconds
    end: float  # seconds


@dataclass(frozen=True)
class Diarization:
    """What the diarizer found: who spoke when, and how each speaker sounds.

    voices maps a speaker to the embedding of their voice, compared by cosine; a speaker
    the engine could give none is absent.
    """

    segments: list[DiarizationSegment]
    voices: Mapping[str, tuple[float, ...]]
    engine: DiarizeEngine
    # The share of the speech that is anyone's: pyannote's clusters made people by a guess, or a
    # voice the speech model heard no word of.
    unsure: float = 0.0


@dataclass(frozen=True)
class VoiceSample:
    """One hearing of a person's voice: the embedding of a speaker in a session, kept with
    where it came from, so a profile can be rebuilt from the recording."""

    vector: tuple[float, ...]
    session: str
    speaker: str  # the diarizer's label in that session


@dataclass(frozen=True)
class VoiceProfile:
    """A person tapeback can name in a note, by the samples of their voice it keeps."""

    id: str
    name: str
    samples: tuple[VoiceSample, ...]


# Why nothing was recorded: the recorder died, and another took over or none could; or it
# ran, and no sound came to it (ADR-022).
GapCause = Literal["restarted", "not restarted", "no sound"]


@dataclass(frozen=True)
class Gap:
    """A stretch of a channel nothing recorded. Seconds from the start of the recording."""

    channel: str
    start: float
    end: float
    cause: GapCause


@dataclass
class ActionItem:
    assignee: str
    action: str
    deadline: str | None = None


@dataclass
class Summary:
    brief: str
    action_items: list[ActionItem] = field(default_factory=list)
    key_decisions: list[str] = field(default_factory=list)
    is_trivial: bool = False
