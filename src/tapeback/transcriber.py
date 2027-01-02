"""A recording through the local speech model: what it heard before, one channel after the
other, and what is kept when the user stops it half-way."""

import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from tapeback import _resume, const
from tapeback._engine import EngineFailed
from tapeback._interrupts import interrupts_let_in
from tapeback._isolated import IsolatedWhisper, WorkerFailed
from tapeback._models import ModelUnavailable
from tapeback._stt_models import ENGINE_MODELS, no_whisper_in
from tapeback._timing import stage_timer
from tapeback._transducer import Transducer
from tapeback.models import Segment
from tapeback.settings import Settings


def _noop_status(_message: str) -> None:
    """Default status sink — used when transcribe_stereo gets no reporter."""


class SpeechModel(Protocol):
    """What makes words of one channel."""

    device: str

    def describe(self) -> str: ...

    def give_up(self) -> None: ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str,
        on_status: Callable[[str], None],
        language_override: str | None = None,
    ) -> tuple[list[Segment], dict[str, str | float | bool]]: ...


def _speech_model(settings: Settings) -> SpeechModel:
    if model := ENGINE_MODELS.get(settings.stt_model):
        return Transducer(settings, model)
    if problem := no_whisper_in(settings.stt_model):
        raise ModelUnavailable(problem)
    if settings.isolate_transcription:
        return IsolatedWhisper(settings)
    from tapeback._whisper import Whisper  # noqa: PLC0415 -- seconds to import

    return Whisper(settings)


class Transcriber:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = _speech_model(settings)

    def describe(self) -> str:
        return self._model.describe()

    def give_up(self) -> None:
        """From another thread: end the work at hand, and begin no other."""
        self._model.give_up()

    def transcribe(
        self,
        audio_path: Path,
        *,
        stage: str = "transcribe",
        on_status: Callable[[str], None] = _noop_status,
        language_override: str | None = None,
    ) -> tuple[list[Segment], dict[str, str | float | bool]]:
        """Transcribe audio file.

        Returns (list of Segments, info dict with language/duration/etc).
        """
        # Checked before the model is asked, so a cache hit costs no process at all.
        key = self._resume_key(audio_path, stage)
        if key is not None:
            cached = _resume.load(key, _resume.resume_dir(self._settings))
            if cached is not None:
                on_status(f"Reusing the '{stage}' result from an earlier run.")
                return cached

        with interrupts_let_in():
            segments, info = self._model.transcribe(
                audio_path, stage=stage, on_status=on_status, language_override=language_override
            )
        if "duration" not in info:  # stopped before the model said a thing about the channel
            with wave.open(str(audio_path), "rb") as wav:
                info |= {"language": "unknown", "duration": wav.getnframes() / wav.getframerate()}
        if not segments and not info.get("partial"):
            on_status(const.NO_SPEECH)
        self._store_resume(key, segments, info)
        return segments, info

    def _resume_key(self, audio_path: Path, stage: str) -> _resume.ResumeKey | None:
        if not self._settings.resume_cache:
            return None
        return _resume.resume_key(audio_path, self._settings, stage)

    def _store_resume(
        self,
        key: _resume.ResumeKey | None,
        segments: list[Segment],
        info: dict[str, Any],
    ) -> None:
        """Cache a channel, but only a complete one.

        Storing a partial result would make the next run reuse the truncated version
        and call it done — the opposite of what resuming is for.
        """
        if key is None or info.get("partial") or not segments:
            return
        _resume.store(key, _resume.resume_dir(self._settings), segments, info)

    def transcribe_stereo(
        self,
        mic_16k: Path,
        monitor_16k: Path,
        *,
        on_status: Callable[[str], None] = _noop_status,
    ) -> tuple[list[Segment], list[Segment], dict[str, str | float | bool]]:
        """Transcribe both channels separately.

        Returns (mic_segments, monitor_segments, info).
        mic_segments get speaker="You" automatically.
        info from the channel with more total speech duration.

        Each channel is timed separately via on_status so the cost of the mic
        pass (mostly silence while the user listens) is visible on its own.

        The monitor channel goes first so its detected language can be reused for the
        mic. Both channels are one conversation, but the mic is gated to near silence
        while the user listens, leaving auto-detection almost nothing to work from — it
        guessed wrong often enough to produce notes labelled `language: en` whose text
        was Russian.
        """
        with stage_timer("transcribe monitor", on_status):
            monitor_segments, monitor_info = self.transcribe(
                monitor_16k, stage="transcribe monitor", on_status=on_status
            )

        detected = monitor_info.get("language")
        mic_language = str(detected) if detected else None

        mic_segments: list[Segment] = []
        mic_info: dict[str, str | float | bool] = {}
        if monitor_info.get("interrupted"):
            # Ctrl+C means stop, not "stop this channel". Starting the second one would
            # make the user interrupt twice; the monitor's work is already kept.
            on_status("Skipping the mic channel — transcription was interrupted.")
        else:
            try:
                self._pace(on_status)
                with stage_timer("transcribe mic", on_status):
                    mic_segments, mic_info = self.transcribe(
                        mic_16k,
                        stage="transcribe mic",
                        on_status=on_status,
                        language_override=mic_language,
                    )
            except KeyboardInterrupt:  # between the two, or before a word of this one
                mic_info = {"partial": True, "interrupted": True}
            except (EngineFailed, WorkerFailed) as exc:
                if not monitor_info.get("partial"):
                    raise  # the next run finds the whole monitor in the cache
                on_status(f"Warning: your side is not transcribed: {exc}")

        # Assign speaker="You" to mic segments
        mic_segments = [
            Segment(
                start=s.start,
                end=s.end,
                text=s.text,
                words=s.words,
                speaker=const.SPEAKER_YOU,
            )
            for s in mic_segments
        ]

        # Pick info from channel with more speech
        mic_speech = sum(s.end - s.start for s in mic_segments)
        monitor_speech = sum(s.end - s.start for s in monitor_segments)
        info = mic_info if mic_info and mic_speech >= monitor_speech else monitor_info
        # Partiality belongs to the run, not to whichever channel happened to be
        # picked for its language — a transcript missing one channel is partial.
        info = dict(info)
        for cut in ("partial", "interrupted"):
            info[cut] = bool(monitor_info.get(cut) or mic_info.get(cut))
        info["speech"] = sum(float(one.get("speech", 0.0)) for one in (mic_info, monitor_info))

        return mic_segments, monitor_segments, info

    def _pace(self, on_status: Callable[[str], None]) -> None:
        """Idle between stages so the chassis sheds heat instead of latching the clamp.

        Cheaper than recovering from a clamp: once latched it needs minutes of idle,
        and after sustained load it stayed latched past 900 s. Off by default because
        it costs wall-clock on a machine that cools adequately.
        """
        pause = self._settings.stage_pause_seconds
        if pause <= 0 or self._model.device != "cuda":
            return
        on_status(f"Pausing {pause:.0f}s to let the GPU cool...")
        with interrupts_let_in():
            time.sleep(pause)
