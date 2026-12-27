"""Processing pipeline shared between CLI and tray."""

from __future__ import annotations

import contextlib
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tapeback.live import LiveTranscriber

from tapeback import _session, const
from tapeback._gpu import free_gpu_memory, sample_gpu
from tapeback._lazy import load_transcriber
from tapeback._other_side import label_the_rest, name_only_voice, why_unnamed
from tapeback._runlog import run_log
from tapeback._speaker_name import is_room_label
from tapeback._stt_caps import OPENAI_MODEL_GPT_TRANSCRIBE, allows_local_diarize
from tapeback._takes import merge_takes
from tapeback._timing import stage_timer
from tapeback._told import at_the_stop, what_was_held
from tapeback.audio import (
    convert_to_mono16k,
    filter_mic_channel,
    filter_monitor_segments,
    gate_wav_inactive,
    get_channel_count,
    split_channels_16k,
)
from tapeback.channel import identify_user_speaker, load_stereo_channels
from tapeback.diarizer import (
    Diarizer,
    assign_speakers,
    diarization_available,
    merge_channel_segments,
)
from tapeback.formatter import TranscriptMeta, format_markdown
from tapeback.models import Diarization, DiarizationSegment, Segment
from tapeback.recorder import (
    ProcessingFailed,
    Recorder,
    RecordingTooShort,
    validate_session_name,
)
from tapeback.settings import Settings
from tapeback.speaker_merge import merge_speakers_by_voice
from tapeback.summarizer import maybe_summarize
from tapeback.vault import remove_live_markdown, save_audio_to_vault, save_markdown_to_vault
from tapeback.voice_profiles import ProfileError, load_profiles, name_speakers

StatusCallback = Callable[[str], None]


def _noop_status(msg: str) -> None:
    pass


def _gpu_telemetry_enabled(settings: Settings) -> bool:
    """GPU sampling is only meaningful for a run that actually asked for the GPU."""
    return settings.gpu_telemetry and settings.device == "cuda"


@contextlib.contextmanager
def _says_where_the_audio_stays(directory: Path) -> Iterator[None]:
    """A failure once the recording has stopped becomes one line naming where its audio
    stays (ADR-022); the run log keeps the error itself."""
    try:
        yield
    except RecordingTooShort:
        raise
    except Exception as error:
        raise ProcessingFailed(directory, error) from error


def stop_and_process(
    recorder: Recorder,
    settings: Settings,
    *,
    live_transcriber: LiveTranscriber | None = None,
    diarize: bool = True,
    do_summarize: bool = True,
    on_status: StatusCallback = _noop_status,
) -> Path:
    """Stop recording and free any live model's memory before processing the note."""
    if live_transcriber is not None:
        on_status("Stopping live transcription...")
        live_transcriber.stop()

    on_status("Stopping recording...")
    session = recorder.stop()
    own, settings = settings, at_the_stop(settings, session)
    output_dir = _session.directory(session)
    session_name = session["session_name"]

    with (
        _says_where_the_audio_stays(output_dir),
        run_log(session_name, settings, on_status) as report,
    ):
        if said := what_was_held(own, settings):
            report(said)
        report("Merging audio channels...")
        with stage_timer("merge", report):
            stereo_path, gaps = merge_takes(session, output_dir, settings.sample_rate)

        audio_dest = save_audio_to_vault(stereo_path, settings, session_name)
        report(f"Audio saved: {audio_dest}")

        segments, info = process_stereo_file(
            stereo_path, output_dir, settings, diarize=diarize, on_status=report
        )

        audio_rel_path = f"{settings.attachments_dir}/{audio_dest.name}"

        markdown = format_markdown(
            segments=segments,
            meta=TranscriptMeta(
                session_name=session_name,
                audio_rel_path=audio_rel_path,
                duration_seconds=float(info.get("duration", 0.0)),
                language=str(info.get("language", settings.language)),
                partial=bool(info.get("partial")),
                monitor_silent=bool(info.get("monitor_silent")),
                gaps=tuple(gaps),
                room_speakers=bool(info.get("room_speakers")),
            ),
        )

        md_path = _save_note(markdown, info, settings, session_name, report)

        if live_transcriber is not None:
            remove_live_markdown(settings, output_dir.name)

        if do_summarize:
            _maybe_summarize(md_path, settings, report)

    shutil.rmtree(output_dir, ignore_errors=True)
    return md_path


def process_file(
    audio_path: Path,
    settings: Settings,
    *,
    name: str | None = None,
    diarize: bool = True,
    do_summarize: bool = True,
    on_status: StatusCallback = _noop_status,
) -> Path:
    """Process an existing audio file. Returns path to saved markdown."""
    if name is None:
        name = audio_path.stem
    validate_session_name(name)

    with _working_folder() as tmp_dir, run_log(name, settings, on_status) as report:
        audio_dest = save_audio_to_vault(audio_path, settings, name)
        report(f"Audio saved: {audio_dest}")

        if is_stereo(audio_path):
            report("Stereo file detected, using dual-channel pipeline...")
            segments, info = process_stereo_file(
                audio_path, tmp_dir, settings, diarize=diarize, on_status=report
            )
        else:
            segments, info = process_mono_file(
                audio_path, tmp_dir, settings, diarize=diarize, on_status=report
            )

        audio_rel_path = f"{settings.attachments_dir}/{audio_dest.name}"

        markdown = format_markdown(
            segments=segments,
            meta=TranscriptMeta(
                session_name=name,
                audio_rel_path=audio_rel_path,
                duration_seconds=float(info.get("duration", 0.0)),
                language=str(info.get("language", settings.language)),
                partial=bool(info.get("partial")),
                monitor_silent=bool(info.get("monitor_silent")),
                room_speakers=bool(info.get("room_speakers")),
            ),
        )

        md_path = _save_note(markdown, info, settings, name, report)

        if do_summarize:
            _maybe_summarize(md_path, settings, report)

    return md_path


@contextlib.contextmanager
def _working_folder() -> Iterator[Path]:
    """Where a recording's 16 kHz copies lie while it is worked on. They are the meeting's
    sound, so they go however the work ends."""
    with tempfile.TemporaryDirectory(prefix="tapeback_", ignore_cleanup_errors=True) as folder:
        yield Path(folder)


def _save_note(
    markdown: str,
    info: dict[str, str | float],
    settings: Settings,
    name: str,
    on_status: StatusCallback,
) -> Path:
    path = save_markdown_to_vault(markdown, settings, name)
    if why := why_unnamed(markdown, settings, str(info.get("why_unnamed", ""))):
        on_status(why)
    on_status(f"Saved: {path}")
    return path


def is_stereo(audio_path: Path) -> bool:
    """Check if an audio file is a stereo WAV."""
    return _get_stereo_source(audio_path) is not None


def _get_stereo_source(audio_path: Path) -> Path | None:
    try:
        return audio_path if get_channel_count(audio_path) == const.STEREO_CHANNELS else None
    except Exception:  # A non-WAV or unreadable file is handled by the mono path.
        return None


def process_stereo_file(
    stereo_path: Path,
    output_dir: Path,
    settings: Settings,
    *,
    diarize: bool,
    on_status: StatusCallback = _noop_status,
) -> tuple[list[Segment], dict[str, str | float]]:
    """Process a stereo WAV with optional, independent room-speaker labels."""
    with stage_timer("load channels", on_status):
        mic_raw, monitor_raw, raw_sr = load_stereo_channels(stereo_path)

    on_status("Splitting channels...")
    with stage_timer("split", on_status):
        mic_16k, monitor_16k = split_channels_16k(stereo_path, output_dir)

    if settings.gate_mic_silence:
        # Silence the mic where the user only listens, so Whisper doesn't loop on it.
        with stage_timer("gate mic", on_status):
            gate_wav_inactive(mic_16k, mic_raw, monitor_raw, raw_sr)

    on_status("Transcribing (this may take a few minutes)...")
    with stage_timer("load model", on_status):
        transcriber = load_transcriber(settings)
    on_status(transcriber.describe())
    try:
        with sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)):
            mic_segments, monitor_segments, info = transcriber.transcribe_stereo(
                mic_16k, monitor_16k, on_status=on_status
            )
    finally:
        # Release VRAM even when the stage raised, so a failure here does not starve
        # the diarizer that runs next.
        del transcriber
        free_gpu_memory()

    upload_spans = (
        settings.stt_backend == "openai" and settings.stt_model == OPENAI_MODEL_GPT_TRANSCRIBE
    )
    mic_segments = filter_mic_channel(
        mic_segments,
        mic_raw,
        monitor_raw,
        raw_sr,
        settings.pause_threshold,
        upload_spans=upload_spans,
    )
    monitor_segments, monitor_silent = filter_monitor_segments(
        monitor_segments, monitor_raw, raw_sr, monitor_16k, on_status, upload_spans=upload_spans
    )

    want_diarize = diarize and settings.diarize
    room = want_diarize and settings.diarize_mic and bool(mic_segments)
    room_turns: list[DiarizationSegment] = []
    if want_diarize and _can_diarize_stereo(settings, room, monitor_silent, on_status):
        if not monitor_silent:
            on_status("Diarizing speakers...")
            with stage_timer("diarize", on_status):
                diarization = _diarize(settings, monitor_16k, on_status)
                turns = merge_speakers_by_voice(diarization)
                names = _known_speakers(turns, diarization, on_status, room=room)
                names, info["why_unnamed"] = name_only_voice(names, turns, diarization, settings)
                monitor_segments = assign_speakers(monitor_segments, turns, names=names)
        if room:
            on_status("Diarizing room speakers...")
            with stage_timer("diarize mic", on_status):
                room_turns = merge_speakers_by_voice(_diarize(settings, mic_16k, on_status))
    if room:
        mic_segments = assign_speakers(mic_segments, room_turns, room=True)
        info["room_speakers"] = True

    monitor_segments = label_the_rest(monitor_segments, settings)
    info["monitor_silent"] = monitor_silent
    merged = merge_channel_segments(mic_segments, monitor_segments, settings.pause_threshold)
    return _with_your_name(merged, settings), info


def _can_diarize_stereo(
    settings: Settings, room: bool, monitor_silent: bool, on_status: StatusCallback
) -> bool:
    if monitor_silent:
        scope = "system-audio " if room else ""
        on_status(f"Skipping {scope}diarization: the system audio is silent.")
        if not room:
            return False
    if not allows_local_diarize(settings.stt_backend, settings.stt_model):
        on_status(
            "Skipping local diarization — remote STT model "
            f"'{settings.stt_model}' provides text only or remote speakers."
        )
        return False
    if not settings.hf_token.get_secret_value():
        if room:
            on_status("Warning: set TAPEBACK_HF_TOKEN to diarize the microphone.")
        return False
    if not diarization_available():
        on_status(
            "Warning: pyannote-audio not installed, skipping diarization. "
            "Install with: uv pip install tapeback[diarize]"
        )
        return False
    return True


def _known_speakers(
    turns: list[DiarizationSegment],
    diarization: Diarization,
    on_status: StatusCallback,
    *,
    room: bool = False,
) -> dict[str, str]:
    """The speakers whose voices are in the voice profiles, by name.

    Reported by label and similarity, never by name: the run record keeps status lines
    as they are, and is meant to be shareable.
    """
    try:
        profiles = load_profiles()
        if not profiles:
            return {}
        names, closest = name_speakers(turns, diarization.voices, profiles)
        if room:
            names = {label: name for label, name in names.items() if not is_room_label(name)}
    except ProfileError as exc:
        on_status(f"Warning: voice profiles not used: {exc}")
        return {}
    if closest:
        heard = ", ".join(
            f"{label} {closest[label]:.2f}{' known' if label in names else ''}"
            for label in sorted(closest)
        )
        on_status(f"Voice profiles: {heard}")
    return names


def _with_your_name(segments: list[Segment], settings: Settings) -> list[Segment]:
    """The mic side under the user's own name, when they set one."""
    if settings.your_name == const.SPEAKER_YOU:
        return segments
    return [
        replace(s, speaker=settings.your_name) if s.speaker == const.SPEAKER_YOU else s
        for s in segments
    ]


def process_mono_file(
    audio_path: Path,
    output_dir: Path,
    settings: Settings,
    *,
    diarize: bool,
    on_status: StatusCallback = _noop_status,
) -> tuple[list[Segment], dict[str, str | float]]:
    """Process a mono/non-stereo audio file through the single-channel pipeline.

    Returns (segments, info), diarized when diarization ran.
    """
    on_status("Converting audio...")
    with stage_timer("convert", on_status):
        mono_16k_path = convert_to_mono16k(audio_path, output_dir)

    on_status("Transcribing (this may take a few minutes)...")
    with stage_timer("load model", on_status):
        transcriber = load_transcriber(settings)
    on_status(transcriber.describe())
    try:
        with (
            sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)),
            stage_timer("transcribe", on_status),
        ):
            segments, info = transcriber.transcribe(mono_16k_path, on_status=on_status)
    finally:
        # Release VRAM even when the stage raised — see the stereo path.
        del transcriber
        free_gpu_memory()

    segments = _maybe_diarize_segments(
        segments,
        settings,
        mono_16k_path,
        _get_stereo_source(audio_path),
        diarize=diarize,
        on_status=on_status,
    )
    return _with_your_name(segments, settings), info


def _maybe_diarize_segments(
    segments: list[Segment],
    settings: Settings,
    mono_16k_path: Path,
    stereo_path: Path | None,
    *,
    diarize: bool,
    on_status: StatusCallback = _noop_status,
) -> list[Segment]:
    """Run diarization if enabled, configured, and token available."""
    if not diarize or not settings.diarize:
        return segments

    if not allows_local_diarize(settings.stt_backend, settings.stt_model):
        on_status(
            "Skipping local diarization — remote STT model "
            f"'{settings.stt_model}' provides text only or remote speakers."
        )
        return segments

    if not settings.hf_token.get_secret_value():
        on_status(
            "Warning: TAPEBACK_HF_TOKEN not set, skipping diarization. "
            "See README for setup instructions."
        )
        return segments

    if not diarization_available():
        on_status(
            "Warning: pyannote-audio not installed, skipping diarization. "
            "Install with: uv pip install tapeback[diarize]"
        )
        return segments

    on_status("Diarizing speakers...")
    with stage_timer("diarize", on_status):
        diarization_segments = _diarize(settings, mono_16k_path, on_status).segments

        user_speaker = None
        if stereo_path is not None:
            user_speaker = identify_user_speaker(diarization_segments, stereo_path)

        result = assign_speakers(segments, diarization_segments, user_speaker, stereo_path)
    return result


def voices_of_recording(
    stereo_path: Path, settings: Settings, on_status: StatusCallback = _noop_status
) -> tuple[list[DiarizationSegment], Diarization]:
    """The other side of a recording diarized as for its note: the speakers after the
    voice merge, and pyannote's own output with their voices."""
    with _working_folder() as tmp_dir:
        _mic_16k, monitor_16k = split_channels_16k(stereo_path, tmp_dir)
        diarization = _diarize(settings, monitor_16k, on_status)
    return merge_speakers_by_voice(diarization), diarization


def _diarize(settings: Settings, audio_path: Path, on_status: StatusCallback) -> Diarization:
    """Run pyannote, with the GPU sampled as for Whisper, then give its VRAM back.

    The Diarizer is the only reference to the pyannote pipeline, so it is garbage as
    soon as diarize() returns, but torch's caching allocator keeps its memory until
    asked. A long-lived process, the tray, would sit on it, and the next recording's
    Whisper would find too little VRAM and fall back to the CPU.
    """
    try:
        with sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)):
            return Diarizer(settings, on_status).diarize(audio_path)
    finally:
        free_gpu_memory()


def _maybe_summarize(md_path: Path, settings: Settings, on_status: StatusCallback) -> None:
    """Run summarization if available."""
    if not settings.summarize:
        return
    on_status("Summarizing...")
    with stage_timer("summarize", on_status):
        maybe_summarize(md_path, settings)
