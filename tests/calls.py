"""A recorded call through `tapeback process`: its sound, the words Whisper gives, the note.

People are tones, which the fakes of tests/fake_engine hear; everything between the recording and
the note is real.
"""

import json
from pathlib import Path
from unittest.mock import patch

from tapeback import _voice
from tapeback.cli import cli
from tapeback.models import DiarizationSegment
from tapeback.voice_profiles import profiles_path
from tests.fake_engine.tones import record
from tests.fixtures import mock_whisper_by_channel

SESSION = "2026-12-26_10-30-00"
AGAIN = f"{SESSION}_1"  # the note of the same recording processed once more
LOUD = 0.5


def said(*words: tuple[float, float, str]) -> tuple:
    """A Whisper segment of these words."""
    text = " ".join(word for _, _, word in words)
    return words[0][0], words[-1][1], text, list(words)


def talk(start: float, end: float, text: str) -> tuple:
    """A Whisper segment of these words, one after another."""
    words = text.split()
    share = (end - start) / len(words)
    return said(*((start + n * share, start + (n + 1) * share, w) for n, w in enumerate(words)))


def process(runner, audio: Path, mic: list, monitor: list, *args: str):
    model = mock_whisper_by_channel(mic, monitor)
    with patch("tapeback._whisper.WhisperModel", return_value=model):
        result = runner.invoke(
            cli, ["process", str(audio), "--name", SESSION, "--no-summarize", *args]
        )
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result


def note(vault: Path, name: str = SESSION) -> str:
    return (vault / "meetings" / f"{name}.md").read_text()


def lines(vault: Path, name: str = SESSION) -> list[str]:
    return [line for line in note(vault, name).splitlines() if line.startswith("[00:")]


MINE = said((0.0, 2.0, "Shall we start?"))
CALL = [
    said((2.0, 5.0, "The report is ready.")),
    said((5.0, 8.0, "Then we ship on Friday.")),
]
TWO_PEOPLE = [
    "[00:00:00] **You:** Shall we start?",
    "[00:00:02] **Speaker 1:** The report is ready.",
    "[00:00:05] **Speaker 2:** Then we ship on Friday.",
]

WITHOUT_SPEAKERS = [
    "[00:00:00] **You:** Shall we start?",
    "[00:00:02] **Other:** The report is ready. Then we ship on Friday.",
]
LONG_CALL = [
    said((2.0, 20.0, "I will start with the numbers.")),
    said((20.0, 38.0, "And I with the plan.")),
]


def two_people(tmp_path: Path) -> Path:
    """You, then two people on the other side."""
    return record(
        tmp_path / "call.wav",
        8.5,
        [(0.0, 2.0, "Me", LOUD)],
        [(2.0, 5.0, "Ann", LOUD), (5.0, 8.0, "Boris", LOUD)],
    )


def two_long_speeches(tmp_path: Path) -> Path:
    """You, then two people who each speak long enough to have a voice."""
    return record(
        tmp_path / "long-call.wav",
        38.5,
        [(0.0, 2.0, "Me", LOUD)],
        [(2.0, 20.0, "Boris", LOUD), (20.0, 38.0, "Ann", LOUD)],
    )


def old_profile(vector: list[float]) -> str:
    """The file as tapeback 0.12 wrote it, naming pyannote's pipeline."""
    sample = {"session": "2026-10-01_10-00-00", "speaker": "SPEAKER_01", "vector": vector}
    profile = {"id": "ann", "name": "Ann", "samples": [sample]}
    return json.dumps({"model": "pyannote/speaker-diarization-3.1", "profiles": [profile]})


def voice(who: str, tmp_path) -> list[float]:
    """Somebody's voice in another call, as the voice model gives it."""
    other = record(tmp_path / f"{who}.wav", 8.0, [(0.0, 8.0, who, 0.2)], rate=16000)
    turns = [DiarizationSegment("SPEAKER_00", 0.0, 8.0)]
    return list(_voice.voices_of(other, turns, lambda _line: None)["SPEAKER_00"])


def know_ann(tmp_path: Path) -> Path:
    """A profile file of the previous version, with Ann's voice in it."""
    path = profiles_path()
    path.parent.mkdir(parents=True, mode=0o700)
    path.write_text(old_profile(voice("Ann", tmp_path)))
    return path
