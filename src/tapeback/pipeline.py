"""Processing pipeline shared between CLI and tray."""

from __future__ import annotations

import contextlib
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import numpy as np

if TYPE_CHECKING:
    from tapeback.live import LiveTranscriber

from tapeback import _session, const
from tapeback._crosstalk import Channel, drop_crosstalk
from tapeback._foreign import doubt_language
from tapeback._gpu import free_gpu_memory, sample_gpu
from tapeback._lazy import TranscriberLike, engine_ignores, engine_lacks, load_transcriber
from tapeback._note import command_again, save_note
from tapeback._other_side import label_the_rest, name_only_voice
from tapeback._runlog import run_log
from tapeback._speaker_name import is_room_label
from tapeback._stt_caps import allows_local_diarize, given_to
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
from tapeback.channel import identify_user_speaker, load_stereo_channels, times_louder
from tapeback.diarizer import (
    Louder,
    SpeakersUnknown,
    assign_speakers,
    drop_echo,
    find_speakers,
    likely_echoes,
    merge_channel_segments,
)
from tapeback.models import Diarization, Segment
from tapeback.recorder import (
    ProcessingFailed,
    Recorder,
    RecordingTooShort,
    validate_session_name,
)
from tapeback.settings import Settings, SettingsRefused
from tapeback.summarizer import maybe_summarize
from tapeback.vault import remove_live_markdown, save_audio_to_vault
from tapeback.voice_profiles import ProfileError, load_profiles, name_speakers

StatusCallback = Callable[[str], None]


def _noop_status(msg: str) -> None:
    pass


def _gpu_telemetry_enabled(settings: Settings) -> bool:
    """GPU sampling is only meaningful for a run that actually asked for the GPU."""
    return settings.gpu_telemetry and settings.device == "cuda"


@contextlib.contextmanager
def _says_where_the_audio_stays(
    directory: Path, session_name: str, settings: Settings, *, there: bool
) -> Iterator[list[Path]]:
    """A failure once the recording has stopped becomes one line naming where its audio
    stays (ADR-022) and what makes the note of the last file the body has given, if it gave one;
    the run log keeps the error itself. `there`: what the note is to be made with is set where the
    recording started, and not here."""
    files: list[Path] = []
    try:
        yield files
    except RecordingTooShort:
        raise
    except Exception as error:
        again = ""
        if files:
            # The copy in the vault has the name of the recording already.
            name = ("--name", session_name) if files[-1].parent == directory else ()
            again = f"run `{command_again(str(files[-1]), settings, *name)}`"
            again += " where the recording started" if there else ""
        raise ProcessingFailed(directory, error, again) from error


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
    own = _without(settings, diarize=diarize, summarize=do_summarize)
    settings = at_the_stop(own, session)
    held = what_was_held(own, settings)
    output_dir = _session.directory(session)
    session_name = session["session_name"]

    with (
        _says_where_the_audio_stays(output_dir, session_name, settings, there=bool(held)) as files,
        run_log(session_name, settings, on_status) as report,
    ):
        if held:
            report(held)
        report("Merging audio channels...")
        with stage_timer("merge", report):
            stereo_path, gaps = merge_takes(session, output_dir, settings.sample_rate)
        files.append(stereo_path)

        audio_dest = save_audio_to_vault(stereo_path, settings, session_name)
        files.append(audio_dest)
        report(f"Audio saved: {audio_dest}")

        transcript = process_stereo_file(
            stereo_path, output_dir, settings, diarize=settings.diarize, on_status=report
        )
        transcript[1]["held"] = held

        md_path = save_note(session_name, audio_dest, transcript, settings, report, gaps)

        remove_live_markdown(settings, output_dir.name)  # whichever process has written it

        _maybe_summarize(md_path, settings, report)

    shutil.rmtree(output_dir, ignore_errors=True)
    return md_path


def end_without_a_note(
    recorder: Recorder, refused: SettingsRefused, on_status: StatusCallback
) -> NoReturn:
    """The settings are the note's: where they are refused, the recording ends all the same, and
    its sound waits for a run that has others (ADR-022)."""
    on_status("Stopping recording...")
    session = recorder.stop()
    directory = _session.directory(session)
    told = at_the_stop(Settings.model_construct(), session)
    with _says_where_the_audio_stays(directory, session["session_name"], told, there=True) as files:
        stereo_path, _gaps = merge_takes(session, directory, told.sample_rate)
        files.append(stereo_path)
        raise refused


def _without(settings: Settings, *, diarize: bool, summarize: bool) -> Settings:
    """The settings, less what was refused on the command line."""
    left = {
        "diarize": diarize and settings.diarize,
        "summarize": summarize and settings.summarize,
    }
    return settings.model_copy(update=left)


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
    settings = _without(settings, diarize=diarize, summarize=do_summarize)

    with _working_folder() as tmp_dir, run_log(name, settings, on_status) as report:
        audio_dest = save_audio_to_vault(audio_path, settings, name)
        report(f"Audio saved: {audio_dest}")

        if is_stereo(audio_path):
            report("Stereo file detected, using dual-channel pipeline...")
            transcript = process_stereo_file(
                audio_path, tmp_dir, settings, diarize=diarize, on_status=report
            )
        else:
            transcript = process_mono_file(
                audio_path, tmp_dir, settings, diarize=diarize, on_status=report
            )

        md_path = save_note(name, audio_dest, transcript, settings, report)

        _maybe_summarize(md_path, settings, report)

    return md_path


@contextlib.contextmanager
def _working_folder() -> Iterator[Path]:
    """Where a recording's 16 kHz copies lie while it is worked on. They are the meeting's
    sound, so they go however the work ends."""
    with tempfile.TemporaryDirectory(prefix="tapeback_", ignore_cleanup_errors=True) as folder:
        yield Path(folder)


def is_stereo(audio_path: Path) -> bool:
    """Check if an audio file is a stereo WAV."""
    return _get_stereo_source(audio_path) is not None


def _get_stereo_source(audio_path: Path) -> Path | None:
    try:
        return audio_path if get_channel_count(audio_path) == const.STEREO_CHANNELS else None
    except Exception:  # A non-WAV or unreadable file is handled by the mono path.
        return None


def _hear[Heard](
    settings: Settings, on_status: StatusCallback, transcribe: Callable[[TranscriberLike], Heard]
) -> Heard:
    """What the speech model makes of the recording. Its memory is given back even when it
    raised, so that a failure here does not starve the diarizer that runs next."""
    on_status("Transcribing (this may take a few minutes)...")
    with stage_timer("load model", on_status):
        transcriber = load_transcriber(settings)
    on_status(transcriber.describe())
    try:
        with sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)):
            return transcribe(transcriber)
    finally:
        del transcriber
        free_gpu_memory()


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

    given = given_to(settings.stt_backend, settings.stt_model)
    if settings.gate_mic_silence:
        # Silence the mic where the user only listens, so Whisper doesn't loop on it.
        with stage_timer("gate mic", on_status):
            gate_wav_inactive(mic_16k, mic_raw, monitor_raw, raw_sr, given=given)

    mic_segments, monitor_segments, info = _hear(
        settings,
        on_status,
        lambda model: model.transcribe_stereo(mic_16k, monitor_16k, on_status=on_status),
    )
    doubt_language(settings, [mic_segments, monitor_segments], info, on_status)
    mic_segments = filter_mic_channel(
        mic_segments,
        mic_raw,
        monitor_raw,
        raw_sr,
        settings.pause_threshold,
        given=given,
    )
    monitor_segments, monitor_silent = filter_monitor_segments(
        monitor_segments, monitor_raw, raw_sr, monitor_16k, on_status, given=given
    )
    mic_segments, monitor_segments = drop_crosstalk(
        Channel(mic_segments, mic_raw), Channel(monitor_segments, monitor_raw), raw_sr, on_status
    )

    want_diarize = diarize and settings.diarize
    room = want_diarize and settings.diarize_mic and bool(mic_segments)
    in_room = Diarization([], {}, settings.diarize_engine)
    who = "speakers"
    try:
        if want_diarize and _can_diarize_stereo(settings, room, monitor_silent, on_status):
            if not monitor_silent:
                on_status("Diarizing speakers...")
                with stage_timer("diarize", on_status):
                    found = _diarize(settings, monitor_16k, on_status)
                    monitor_segments, found = drop_echo(
                        monitor_segments, found, _louder(mic_raw, monitor_raw, raw_sr), on_status
                    )
                    names = _known_speakers(found, on_status, room=room)
                    names, info["why_unnamed"] = name_only_voice(names, found, settings)
                    monitor_segments = assign_speakers(monitor_segments, found, names=names)
            if room:
                who = "people at the microphone"
                on_status("Diarizing room speakers...")
                with stage_timer("diarize mic", on_status):
                    in_room = _diarize(settings, mic_16k, on_status)
                    mic_segments, in_room = drop_echo(
                        mic_segments, in_room, _louder(monitor_raw, mic_raw, raw_sr), on_status
                    )
    except SpeakersUnknown as exc:
        _go_on_without_speakers(who, exc, info, on_status)
    if room:
        mic_segments = assign_speakers(mic_segments, in_room, room=True)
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
    return _can_diarize(settings, on_status)


def _can_diarize(settings: Settings, on_status: StatusCallback) -> bool:
    """Whether the STT model leaves anything to diarize. Raises SpeakersUnknown when the engine
    chosen has not all it needs."""
    if not allows_local_diarize(settings.stt_backend, settings.stt_model):
        on_status(
            "Skipping local diarization — remote STT model "
            f"'{settings.stt_model}' provides text only or remote speakers."
        )
        return False
    if lack := engine_lacks(settings):
        raise SpeakersUnknown(lack)
    if ignored := engine_ignores(settings):
        on_status(ignored)
    return True


def _go_on_without_speakers(
    who: str, why: SpeakersUnknown, info: dict[str, str | float], on_status: StatusCallback
) -> None:
    """The transcript is worth its note without speakers; both say why there are none."""
    on_status(f"Warning: {who} are not told apart: {why}.")
    info["speakers_unknown"] = f"The {who} are not told apart: {why}"


def _known_speakers(
    diarization: Diarization, on_status: StatusCallback, *, room: bool = False
) -> dict[str, str]:
    """The speakers whose voices are in the voice profiles, by name.

    Reported by label and similarity, never by name: the run record keeps status lines
    as they are, and is meant to be shareable.
    """
    try:
        profiles = load_profiles()
        if not profiles:
            return {}
        names, closest = name_speakers(diarization.segments, diarization.voices, profiles)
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

    with stage_timer("transcribe", on_status):
        segments, info = _hear(
            settings, on_status, lambda model: model.transcribe(mono_16k_path, on_status=on_status)
        )
    doubt_language(settings, [segments], info, on_status)

    try:
        segments = _maybe_diarize_segments(
            segments,
            settings,
            mono_16k_path,
            _get_stereo_source(audio_path),
            diarize=diarize,
            on_status=on_status,
        )
    except SpeakersUnknown as exc:
        _go_on_without_speakers("speakers", exc, info, on_status)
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
    """Run diarization if it is enabled. Raises SpeakersUnknown when the engine cannot run."""
    if not diarize or not settings.diarize or not _can_diarize(settings, on_status):
        return segments

    on_status("Diarizing speakers...")
    with stage_timer("diarize", on_status):
        found = _diarize(settings, mono_16k_path, on_status)
        segments, found = drop_echo(segments, found, None, on_status)
        user_speaker = None
        if stereo_path is not None:
            user_speaker = identify_user_speaker(found.segments, stereo_path)
        return assign_speakers(segments, found, user_speaker, stereo_path)


def voices_of_recording(
    recording: Path, settings: Settings, on_status: StatusCallback = _noop_status
) -> tuple[Diarization, set[str]]:
    """The other side of a recording diarized as for its note, and the labels which are likely the
    user's own echo. In a file of one channel there is nothing to tell them by."""
    with _working_folder() as tmp_dir:
        _mic_16k, monitor_16k = split_channels_16k(recording, tmp_dir)
        found = _diarize(settings, monitor_16k, on_status)
    if not is_stereo(recording):
        return found, set()
    return found, likely_echoes(found.segments, _louder(*load_stereo_channels(recording)))


def _louder(channel: np.ndarray, than: np.ndarray, sample_rate: int) -> Louder:
    return partial(times_louder, channel=channel, than=than, sample_rate=sample_rate)


def _diarize(settings: Settings, audio_path: Path, on_status: StatusCallback) -> Diarization:
    """Run the engine, with the GPU sampled as for Whisper, then give its VRAM back.

    pyannote's pipeline is garbage as soon as its run returns, but torch's caching allocator
    keeps its memory until asked. A long-lived process, the tray, would sit on it, and the
    next recording's Whisper would find too little VRAM and fall back to the CPU.

    Ctrl+C here ends the diarization, not the note: its words are there by then.
    """
    try:
        with sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)):
            return find_speakers(settings, audio_path, on_status)
    except KeyboardInterrupt as pressed:
        raise SpeakersUnknown("stopped with Ctrl+C") from pressed
    finally:
        free_gpu_memory()


def _maybe_summarize(md_path: Path, settings: Settings, on_status: StatusCallback) -> None:
    """Run summarization if available."""
    if not settings.summarize:
        return
    on_status("Summarizing...")
    with stage_timer("summarize", on_status):
        maybe_summarize(md_path, settings)
