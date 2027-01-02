"""Processing pipeline shared between CLI and tray."""

from __future__ import annotations

import contextlib
import shlex
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback._crosstalk import Channel, drop_crosstalk
from tapeback._foreign import doubt_language
from tapeback._gpu import free_gpu_memory, sample_gpu
from tapeback._interrupts import interrupts_held, interrupts_let_in
from tapeback._lazy import TranscriberLike, engine_ignores, engine_lacks, load_transcriber
from tapeback._note import holds_here_alone, save_note
from tapeback._other_side import label_the_rest, name_only_voice
from tapeback._runlog import run_log
from tapeback._speaker_name import is_room_label
from tapeback._stt_caps import allows_local_diarize, given_to
from tapeback._timing import stage_timer
from tapeback.audio import (
    convert_to_mono16k,
    filter_mic_channel,
    filter_monitor_segments,
    gate_wav_inactive,
    get_channel_count,
    in_16_bits,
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
from tapeback.recorder import validate_session_name
from tapeback.settings import Settings
from tapeback.summarizer import maybe_summarize
from tapeback.vault import make_folders
from tapeback.voice_profiles import ProfileError, load_profiles, name_speakers

StatusCallback = Callable[[str], None]


def no_status(msg: str) -> None:
    pass


def _gpu_telemetry_enabled(settings: Settings) -> bool:
    """GPU sampling is only meaningful for a run that actually asked for the GPU."""
    return settings.gpu_telemetry and settings.device == "cuda"


def without(settings: Settings, *, diarize: bool, summarize: bool) -> Settings:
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
    on_status: StatusCallback = no_status,
) -> Path:
    """Process an existing audio file. Returns path to saved markdown."""
    if name is None:
        name = audio_path.stem
    validate_session_name(name)
    settings = without(settings, diarize=diarize, summarize=do_summarize)

    with (
        working_folder() as tmp_dir,
        run_log(name, settings, on_status) as report,
        interrupts_held(),
    ):
        make_folders(settings)
        if is_stereo(audio_path):
            report("Stereo file detected, using dual-channel pipeline...")
            with interrupts_let_in():
                both = in_16_bits(audio_path, tmp_dir)
            transcript = process_stereo_file(
                both, tmp_dir, settings, diarize=diarize, on_status=report
            )
        else:
            transcript = process_mono_file(
                audio_path, tmp_dir, settings, diarize=diarize, on_status=report
            )

        md_path = save_note(name, audio_path, transcript, settings, report)
        add_summary(md_path, settings, transcript[1], report)

    return md_path


@contextlib.contextmanager
def working_folder(beside: Path | None = None) -> Iterator[Path]:
    """Where a recording's 16 kHz copies lie while it is worked on. They are the meeting's
    sound, so they go however the work ends."""
    with tempfile.TemporaryDirectory(
        prefix="tapeback_", dir=beside, ignore_cleanup_errors=True
    ) as folder:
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
    with interrupts_let_in(), stage_timer("load model", on_status):
        transcriber = load_transcriber(settings)
    on_status(transcriber.describe())
    try:
        with sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)):
            return transcribe(transcriber)
    finally:
        del transcriber
        free_gpu_memory()


def _unless_stopped_before_a_word(info: Mapping[str, object], *heard: list[Segment]) -> None:
    """A note without one says nothing: the recording waits for another run."""
    if info.get("interrupted") and not any(heard):
        raise KeyboardInterrupt


def process_stereo_file(
    stereo_path: Path,
    output_dir: Path,
    settings: Settings,
    *,
    diarize: bool,
    on_status: StatusCallback = no_status,
) -> tuple[list[Segment], dict[str, str | float]]:
    """Process a stereo WAV with optional, independent room-speaker labels."""
    given = given_to(settings.stt_backend, settings.stt_model)
    with interrupts_let_in():
        with stage_timer("load channels", on_status):
            mic_raw, monitor_raw, raw_sr = load_stereo_channels(stereo_path)

        on_status("Splitting channels...")
        with stage_timer("split", on_status):
            mic_16k, monitor_16k = split_channels_16k(stereo_path, output_dir)

        if settings.gate_mic_silence:
            # Silence the mic where the user only listens, so Whisper doesn't loop on it.
            with stage_timer("gate mic", on_status):
                gate_wav_inactive(mic_16k, mic_raw, monitor_raw, raw_sr, given=given)

    mic_segments, monitor_segments, info = _hear(
        settings,
        on_status,
        lambda model: model.transcribe_stereo(mic_16k, monitor_16k, on_status=on_status),
    )
    _unless_stopped_before_a_word(info, mic_segments, monitor_segments)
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

    want_diarize = diarize and settings.diarize and not info.get("interrupted")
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
                    names = _known_speakers(found, settings, on_status, room=room)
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
    except (SpeakersUnknown, KeyboardInterrupt) as exc:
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
    who: str,
    why: SpeakersUnknown | KeyboardInterrupt,
    info: dict[str, str | float],
    on_status: StatusCallback,
) -> None:
    """The transcript is worth its note without speakers; both say why there are none."""
    if isinstance(why, KeyboardInterrupt):
        info["interrupted"] = True
        why = SpeakersUnknown("stopped with Ctrl+C")
    on_status(f"Warning: {who} are not told apart: {why}.")
    info["speakers_unknown"] = f"The {who} are not told apart: {why}"


def _known_speakers(
    diarization: Diarization, settings: Settings, on_status: StatusCallback, *, room: bool = False
) -> dict[str, str]:
    """The speakers whose voices are in the voice profiles, by name. Under the user's own name
    somebody else would be the user.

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
    mine = settings.your_name.casefold()
    for label in [label for label, name in names.items() if name.casefold() == mine]:
        del names[label]
        on_status(
            "Somebody there is known by your own name, and is a Speaker N in the note. To give "
            'them another: tapeback voices learn NOTE "Speaker N=NAME", with the N of their lines'
        )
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
    on_status: StatusCallback = no_status,
) -> tuple[list[Segment], dict[str, str | float]]:
    """Process a mono/non-stereo audio file through the single-channel pipeline.

    Returns (segments, info), diarized when diarization ran.
    """
    on_status("Converting audio...")
    with interrupts_let_in(), stage_timer("convert", on_status):
        mono_16k_path = convert_to_mono16k(audio_path, output_dir)

    with stage_timer("transcribe", on_status):
        segments, info = _hear(
            settings, on_status, lambda model: model.transcribe(mono_16k_path, on_status=on_status)
        )
    _unless_stopped_before_a_word(info, segments)
    doubt_language(settings, [segments], info, on_status)

    try:
        segments = _maybe_diarize_segments(
            segments,
            settings,
            mono_16k_path,
            _get_stereo_source(audio_path),
            diarize=diarize and not info.get("interrupted"),
            on_status=on_status,
        )
    except (SpeakersUnknown, KeyboardInterrupt) as exc:
        _go_on_without_speakers("speakers", exc, info, on_status)
    return _with_your_name(segments, settings), info


def _maybe_diarize_segments(
    segments: list[Segment],
    settings: Settings,
    mono_16k_path: Path,
    stereo_path: Path | None,
    *,
    diarize: bool,
    on_status: StatusCallback = no_status,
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
    recording: Path, settings: Settings, on_status: StatusCallback = no_status
) -> tuple[Diarization, set[str]]:
    """The other side of a recording diarized as for its note, and the labels which are likely the
    user's own echo. In a file of one channel there is nothing to tell them by."""
    with working_folder() as tmp_dir:
        _mic_16k, monitor_16k = split_channels_16k(recording, tmp_dir)
        found = _diarize(settings, monitor_16k, on_status)
        if not is_stereo(recording):
            return found, set()
        both = load_stereo_channels(in_16_bits(recording, tmp_dir))
    return found, likely_echoes(found.segments, _louder(*both))


def _louder(channel: np.ndarray, than: np.ndarray, sample_rate: int) -> Louder:
    return partial(times_louder, channel=channel, than=than, sample_rate=sample_rate)


def _diarize(settings: Settings, audio_path: Path, on_status: StatusCallback) -> Diarization:
    """Run the engine, with the GPU sampled as for Whisper, then give its VRAM back.

    pyannote's pipeline is garbage as soon as its run returns, but torch's caching allocator
    keeps its memory until asked. A long-lived process, the tray, would sit on it, and the
    next recording's Whisper would find too little VRAM and fall back to the CPU.
    """
    try:
        with (
            interrupts_let_in(),
            sample_gpu(on_status, enabled=_gpu_telemetry_enabled(settings)),
        ):
            return find_speakers(settings, audio_path, on_status)
    finally:
        free_gpu_memory()


def add_summary(
    md_path: Path, settings: Settings, info: Mapping[str, object], on_status: StatusCallback
) -> None:
    """Unless Ctrl+C has come: the note is there, and the person waits for nothing more."""
    if not info.get("interrupted"):
        try:
            with interrupts_let_in():
                if settings.summarize:
                    on_status("Summarizing...")
                    with stage_timer("summarize", on_status):
                        maybe_summarize(md_path, settings)
            return
        except KeyboardInterrupt:
            pass
    if settings.summarize and not info.get("partial"):
        command = shlex.join(["tapeback", "summarize", str(md_path)])
        where = ""
        if info.get("held"):
            where = ", with the settings the recording started with"
        elif holds_here_alone(settings, None):
            where = " here, where your settings for that hold"
        on_status(f"No summary: stopped with Ctrl+C. To add it, run `{command}`{where}.")
