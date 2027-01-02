"""Who speaks when, by NVIDIA's Nemotron-3-Diarization on transcribe.cpp (ADR-023).

The model hears up to eight people, needs no account, and tells short replies apart. It gives
no voices: `_voice` makes them from each speaker's own speech, for the profiles and for two
labels that are one person.
"""

import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tapeback import _engine, _voice
from tapeback._models import PinnedModel, pinned_file
from tapeback._timing import ProgressReporter
from tapeback.models import Diarization, DiarizationSegment
from tapeback.settings import Settings
from tapeback.speaker_merge import join_same_voices

ENGINE = _engine.Engine(
    model="Nemotron-3-Diarization",
    work="diarization",
    module="tapeback._nemotron_worker",
    # The model and its working memory take about 140 MiB of a card.
    vram_floor_mib=300,
)
MODEL = PinnedModel(
    what="speaker model",
    repo="handy-computer/Nemotron-3-Diarization-gguf",
    filename="Nemotron-3-Diarization-Q8_0.gguf",
    revision="dfb4385f5adcd8a108821404b787dbf3835b4590",
    sha256="8bb6dbb3de10c94f2b413e83e0219f6a7c4a86e3a9be3074e2b46e17b9770028",
    size=108664384,
)


def diarize(settings: Settings, audio_path: Path, report: Callable[[str], None]) -> Diarization:
    """The speakers of a 16 kHz mono WAV, one label a person, with their voices.

    Raises ModelUnavailable when the model cannot be fetched, and EngineFailed when it runs
    neither on the card nor on the CPU.
    """
    model = pinned_file(MODEL, report)
    turns = _turns(model, audio_path, settings, report)
    try:
        return _by_voice(audio_path, turns, report)
    except Exception as exc:
        # The turns are good without them, whatever the Hub or onnxruntime died of.
        why = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        report(f"Warning: speakers are not compared by voice: {why}.")
        return Diarization(turns, {}, "nemotron")


def _by_voice(
    audio_path: Path, turns: list[DiarizationSegment], report: Callable[[str], None]
) -> Diarization:
    found = Diarization(turns, _voice.voices_of(audio_path, turns, report), "nemotron")
    people = join_same_voices(found)
    if people == turns:
        return found
    # Somebody had two labels: their voice is made of what they said under both.
    return Diarization(people, _voice.voices_of(audio_path, people, report), "nemotron")


def _turns(
    model: Path, audio_path: Path, settings: Settings, report: Callable[[str], None]
) -> list[DiarizationSegment]:
    def run_on(device: str) -> dict[str, Any]:
        with wave.open(str(audio_path), "rb") as wav:
            progress = ProgressReporter("diarize", wav.getnframes() / wav.getframerate(), report)
        return _engine.run(
            ENGINE,
            [str(model), str(audio_path)],
            device,
            lambda event: progress.update(event["seconds"]),
            report,
        )

    answer = _engine.card_then_cpu(ENGINE, settings, report, run_on)
    speakers = {speaker for speaker, _start, _end in answer["turns"]}
    if len(speakers) >= answer["most"]:
        report(
            f"Diarization found {len(speakers)} speakers, the most {ENGINE.model} can tell apart. "
            "If more people spoke, set TAPEBACK_DIARIZE_ENGINE=pyannote (README, Speaker "
            "diarization)."
        )
    # In time order: a word inside two people's turns goes to whoever began first.
    return sorted(
        (
            DiarizationSegment(f"SPEAKER_{speaker - 1:02d}", start / 1000, end / 1000)
            for speaker, start, end in answer["turns"]
        ),
        key=lambda turn: turn.start,
    )
