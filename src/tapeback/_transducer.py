"""GigaAM and Parakeet, on transcribe.cpp in a process of its own (ADR-024).

They give the parts of words with their times, and nothing else tapeback takes from Whisper: no
language, and no word of how sure they are. So every word counts as sure.
"""

import re
import wave
from collections.abc import Callable, Iterable
from itertools import groupby
from pathlib import Path
from typing import Any

from tapeback import _engine
from tapeback._isolated import Workers
from tapeback._models import pinned_file
from tapeback._quality import has_speech
from tapeback._stt_models import WHISPER_SETTINGS, EngineModel, in_words
from tapeback._timing import ProgressReporter
from tapeback.models import Segment, Word
from tapeback.settings import Settings, env_name

# Words this far apart are two segments, and so are two sentences: a reply of the other side
# stands between them, not after the last.
PAUSE_SECONDS = 0.5
SENTENCE_END = re.compile(r"[.!?…][\"'»”)]*$")

type Token = tuple[str, int, int]  # its text, "▁" for a space, and its start and end in ms


class Transducer:
    def __init__(self, settings: Settings, model: EngineModel) -> None:
        self._settings = settings
        self._model = model
        self._engine = _engine.Engine(
            model=model.title,
            work="transcription",
            module="tapeback._transducer_worker",
            vram_floor_mib=model.vram_floor_mib,
        )
        self.device = "cpu"  # "cuda" after a channel the card transcribed
        self._workers = Workers()

    def describe(self) -> str:
        said = f"Speech model: {in_words(self._model.name)}"
        whispers = sorted(self._settings.model_fields_set & set(WHISPER_SETTINGS))
        if not whispers:
            return said
        names = ", ".join(map(env_name, whispers))
        return f"{said}\n{self._model.title} does not take Whisper's settings: {names}"

    def give_up(self) -> None:
        self._workers.give_up()

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str,
        on_status: Callable[[str], None],
        language_override: str | None = None,
    ) -> tuple[list[Segment], dict[str, str | float | bool]]:
        """The words of one channel, with its language, its seconds in all and of speech, and
        whether it is only a part.

        Raises ModelUnavailable when the model cannot be fetched, and EngineFailed when it runs
        neither on the card nor on the CPU.
        """
        file = pinned_file(self._model.file, on_status)
        with wave.open(str(audio_path), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()

        furthest: list[Word] = []  # of the runs that broke off

        def run_on(device: str) -> tuple[list[Word], dict[str, float | bool]]:
            """The words, and how the run ended."""
            nonlocal furthest
            words: list[Word] = []
            progress = ProgressReporter(stage, duration, on_status)

            def heard(event: dict[str, Any]) -> None:
                words.extend(words_of(event["tokens"]))
                progress.update(event["seconds"])

            try:
                files = [str(file), str(audio_path)]
                answer = _engine.run(self._engine, files, device, heard, on_status, self._workers)
            except KeyboardInterrupt:
                words = _further(words, furthest)
                on_status(f"Interrupted during '{stage}': keeping the {len(words)} words heard.")
                return words, {"partial": True, "interrupted": True}
            except _engine.EngineFailed as exc:
                words = furthest = _further(words, furthest)
                if device == "gpu" or not words:
                    raise
                on_status(
                    f"Warning: transcription stopped early, keeping the {len(words)} words "
                    f"heard: {exc}"
                )
                return words, {"partial": True}
            self.device = "cuda" if device == "gpu" else device
            return words, {"speech": answer["speech"], "partial": False}

        words, end = _engine.card_then_cpu(self._engine, self._settings, on_status, run_on)
        language = self._language(words)
        return segments_of(words), {"language": language, "duration": duration, "speech": 0.0} | end

    def _language(self, words: list[Word]) -> str:
        """The pinned one. Else the alphabet, which tells Russian from English and no more."""
        if self._settings.language != "auto":
            return self._settings.language
        text = "".join(word.word for word in words).lower()
        cyrillic = len(re.findall("[а-яё]", text))  # noqa: RUF001 -- Cyrillic
        latin = len(re.findall("[a-z]", text))
        if self._model.languages != {"ru", "en"} or not cyrillic + latin:
            return "unknown"
        # English terms stand in Latin letters in a Russian sentence.
        return "ru" if cyrillic >= latin else "en"


def _further(words: list[Word], others: list[Word]) -> list[Word]:
    """Whichever gets further into the recording: the CPU begins from the start where the card
    failed."""
    return max(words, others, key=lambda heard: heard[-1].end if heard else 0.0)


def words_of(tokens: Iterable[Token]) -> list[Word]:
    """The words of one piece of speech. A word lasts from its first letter to its last: the
    pause after its comma is not a part of it. A dash that stands alone goes with the word
    before it, or with the first one."""
    words: list[Word] = []
    lead = ""
    for _, group in groupby(_numbered(tokens), key=lambda pair: pair[0]):
        parts = [token for _, token in group]
        text = " " + "".join(part for part, _, _ in parts).replace("▁", " ").strip()
        spoken = [(start, end) for part, start, end in parts if has_speech(part)]
        if spoken:
            start, end = spoken[0][0] / 1000, spoken[-1][1] / 1000
            words.append(Word(start=start, end=end, word=lead + text, probability=1.0))
            lead = ""
        elif words:
            words[-1].word += text.rstrip()
        else:
            lead += text.rstrip()
    return words


def _numbered(tokens: Iterable[Token]) -> Iterable[tuple[int, Token]]:
    """Each token with the number of its word: a space opens the next one."""
    number = 0
    for token in tokens:
        number += token[0].startswith(("▁", " "))
        yield number, token


def segments_of(words: Iterable[Word]) -> list[Segment]:
    runs: list[list[Word]] = []
    for word in words:
        last = runs[-1][-1] if runs else None
        if last is None or word.start - last.end >= PAUSE_SECONDS or SENTENCE_END.search(last.word):
            runs.append([])
        runs[-1].append(word)
    return [
        Segment(
            start=run[0].start,
            end=run[-1].end,
            text="".join(word.word for word in run).strip(),
            words=run,
        )
        for run in runs
    ]
