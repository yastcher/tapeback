"""Domain models — data structures shared across modules."""

from collections.abc import Mapping
from dataclasses import dataclass, field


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


@dataclass
class DiarizationSegment:
    """A continuous speech segment from one speaker (from pyannote)."""

    speaker: str  # "SPEAKER_00", "SPEAKER_01", ...
    start: float  # seconds
    end: float  # seconds


@dataclass(frozen=True)
class Diarization:
    """What the diarizer found: who spoke when, and how each speaker sounds.

    voices maps a speaker to the embedding pyannote gives its voice, compared by cosine;
    a speaker pyannote gave none, or an empty one, is absent.
    """

    segments: list[DiarizationSegment]
    voices: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class VoiceSample:
    """One hearing of a person's voice: pyannote's embedding of a speaker in a session,
    kept with where it came from, so a profile can be rebuilt from the recording."""

    vector: tuple[float, ...]
    session: str
    speaker: str  # pyannote's label in that session


@dataclass(frozen=True)
class VoiceProfile:
    """A person tapeback can name in a note, by the samples of their voice it keeps."""

    id: str
    name: str
    samples: tuple[VoiceSample, ...]


@dataclass(frozen=True)
class Gap:
    """A stretch of a channel nothing recorded: its recorder died, and either a restarted
    one took over or none could (ADR-022). Seconds from the start of the recording."""

    channel: str
    start: float
    end: float
    restarted: bool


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
