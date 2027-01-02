import contextlib
import os
import re
import shutil
import subprocess
import wave
from collections.abc import Callable
from math import ceil
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._stt_caps import Given
from tapeback.channel import (
    _rms_for_range,
    _user_speaks,
    filter_mic_segments,
    filter_silent_segments,
    gate_inactive_regions,
    is_silent_throughout,
    split_on_silence,
)
from tapeback.models import Segment

_MAX_ERROR_CHARS = 500
# A WAV says what it holds at its beginning; some programs put their own notes before that.
_WAV_HEAD_BYTES = 4096
# Whose complaint it is, and an address in memory: `[in#0 @ 0x55dfaf4abd80] `.
_FFMPEG_PART = re.compile(r"^\[[^\]]* @ 0x[0-9a-f]+\] ")


def _ffmpeg(doing: str, args: list[str], files: dict[Path, str]) -> None:
    """Run it. A failure is told by its first line, with its command left out and the files called
    what `files` calls them: the run log keeps the error and may be shared."""
    if not shutil.which("ffmpeg"):
        raise TapebackError("ffmpeg not found. Install: sudo apt install ffmpeg")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    try:
        # What is typed in the terminal it takes for commands, and "q" for the end of the file. Its
        # Ctrl+C is for tapeback, which ends ffmpeg itself.
        subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr or b""
        for path, called in files.items():
            stderr = stderr.replace(os.fsencode(path.absolute()), called.encode())
            stderr = stderr.replace(os.fsencode(path), called.encode())
        first = next((line for line in stderr.splitlines() if line.strip()), b"")
        printable = "".join(
            ch if ch.isprintable() else " " for ch in first.decode(errors="replace")
        )
        why = _FFMPEG_PART.sub("", " ".join(printable.split()))[:_MAX_ERROR_CHARS].rstrip()
        message = f"ffmpeg failed to {doing} (exit {exc.returncode})"
        raise TapebackError(f"{message}: {why}" if why else message) from None


def merge_channels(monitor_wav: Path, mic_wav: Path, output_dir: Path, frames: int) -> Path:
    """Merge two mono WAVs into a stereo WAV (left=mic, right=monitor), `frames` long: a
    shorter channel is padded with silence, never a longer one cut (ADR-022).

    The stereo file is the vault archive and the source for per-channel RMS
    analysis. The dual-channel pipeline derives its 16 kHz Whisper inputs
    separately via split_channels_16k(), so no mixed-down mono is produced here.

    Returns the stereo WAV path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stereo_path = output_dir / const.FILE_STEREO
    _ffmpeg(
        "merge audio",
        [
            "-i",
            str(mic_wav),
            "-i",
            str(monitor_wav),
            "-filter_complex",
            f"[0:a]apad=whole_len={frames}[mic];[1:a]apad=whole_len={frames}[monitor];"
            "[mic][monitor]amerge=inputs=2[stereo]",
            "-map",
            "[stereo]",
            str(stereo_path),
        ],
        {
            mic_wav: "microphone input",
            monitor_wav: "system audio input",
            stereo_path: "stereo output",
        },
    )
    return stereo_path


def split_channels_16k(stereo_wav: Path, output_dir: Path) -> tuple[Path, Path]:
    """Split stereo WAV into two mono 16kHz WAVs.

    Each channel gets independent loudnorm before downsampling.

    The filter order is load-bearing and must not be "optimised" by resampling
    first: ffmpeg's loudnorm upsamples internally to 192 kHz for EBU R128 true-peak
    measurement and emits at that rate, so it has to be followed by aresample or the
    output is a 192 kHz WAV. Measured on a 16-minute recording, resampling first is
    also marginally SLOWER (32.4 s vs 31.6 s) — loudnorm's cost does not scale with
    its input rate. Of that 32 s, loudnorm is ~31 s: the split without it takes 0.5 s,
    and `-filter_threads` does not help.

    Returns (mic_16k_path, monitor_16k_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    mic_16k_path = output_dir / const.FILE_MIC_16K
    monitor_16k_path = output_dir / const.FILE_MONITOR_16K
    _ffmpeg(
        "split the channels",
        [
            "-i",
            str(stereo_wav),
            "-filter_complex",
            "channelsplit=channel_layout=stereo[left][right];"
            f"[left]loudnorm={const.LOUDNORM_PARAMS},aresample={const.SAMPLE_RATE_16K}[mic];"
            f"[right]loudnorm={const.LOUDNORM_PARAMS},aresample={const.SAMPLE_RATE_16K}[mon]",
            "-map",
            "[mic]",
            str(mic_16k_path),
            "-map",
            "[mon]",
            str(monitor_16k_path),
        ],
        {
            stereo_wav: "stereo input",
            mic_16k_path: "microphone output",
            monitor_16k_path: "system audio output",
        },
    )

    return mic_16k_path, monitor_16k_path


def get_channel_count(audio_path: Path) -> int:
    """Return the number of channels in a WAV file. Raises ValueError for any other file."""
    return int.from_bytes(_wav_format(audio_path)[2:4], "little")


def seconds_of(audio_path: Path) -> float | None:
    """How long a WAV file is, by its size; None for any other file."""
    try:
        bytes_per_second = int.from_bytes(_wav_format(audio_path)[8:12], "little")
    except ValueError:
        return None
    return audio_path.stat().st_size / bytes_per_second if bytes_per_second else None


def _wav_format(audio_path: Path) -> bytes:
    """What a WAV file says of its sound, one of numbers with a fraction too, which the wave module
    does not open."""
    with audio_path.open("rb") as file:
        head = file.read(_WAV_HEAD_BYTES)
    about = head.find(b"fmt ")
    if head[:4] != b"RIFF" or about < 0:
        raise ValueError(f"{audio_path.name} is not a WAV file")
    return head[about + 8 :]


def in_16_bits(stereo_wav: Path, folder: Path) -> Path:
    """The file, or a copy of it: recorders and sound editors save 24 bits a sample and 32 too."""
    with contextlib.suppress(wave.Error), wave.open(str(stereo_wav), "rb") as wf:
        if wf.getsampwidth() == const.BYTES_PER_SAMPLE:
            return stereo_wav
    copy = folder / const.FILE_STEREO
    _ffmpeg(
        f"convert {stereo_wav.name}",
        ["-i", str(stereo_wav), "-c:a", "pcm_s16le", str(copy)],
        {stereo_wav: stereo_wav.name, copy: "stereo output"},
    )
    return copy


def convert_to_mono16k(input_file: Path, output_dir: Path) -> Path:
    """Convert any audio file to 16kHz mono WAV for Whisper.

    Used by `tapeback process` for pre-recorded files.
    """
    if input_file.stat().st_size == 0:
        raise TapebackError(f"{input_file.name} is empty.")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / const.FILE_MONO_16K
    _ffmpeg(
        f"convert {input_file.name}",
        ["-i", str(input_file), "-ac", "1", "-ar", str(const.SAMPLE_RATE_16K), str(output_path)],
        {input_file: input_file.name, output_path: "mono output"},
    )

    return output_path


def gate_wav_inactive(
    wav_path: Path,
    target_raw: np.ndarray,
    other_raw: np.ndarray,
    raw_sr: int,
    *,
    given: Given = "sound",
) -> None:
    """Silence the listening regions of a 16 kHz mono WAV in place.

    Reads the WAV, zeroes windows where the speaker is inactive (see
    channel.gate_inactive_regions), and writes it back — so Whisper never sees the
    mic channel's pauses and can't hallucinate loops on them. From a model given speech
    alone it keeps only the other side, heard out of the loudspeakers.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    bars = (0.0, const.LEAK_MONITOR_FACTOR) if given == "speech" else ()
    gated = gate_inactive_regions(samples, target_raw, other_raw, raw_sr, *bars)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(gated.astype(np.int16).tobytes())


# BACKLOG §15: most of the words the mic's floor dropped were louder than -50 dBFS.
_QUIET_MONITOR_RMS = 100.0
_RATE = const.SAMPLE_RATE_16K
_WINDOW = 30 * _RATE
# Give the detector context beyond the window edges; cut from the same timeline as ASR.
_CONTEXT = _RATE // 2
_PCM16_SCALE = 32768.0
# End a span on a pause, but leave five 32 ms frames for quiet edges of spoken words.
_PAUSE_MS = 500
_SPEECH_PAD_MS = 160
# With no word timings, a VAD false start could keep a whole upload. Five 32 ms
# frames of unpadded speech reject the short detector onset on a quiet, steady hum.
_UPLOAD_MIN_SPEECH_MS = 160


class _QuietSpeech:
    """A per-recording cache of bounded windows, only where a quiet answer needs checking."""

    def __init__(
        self, audio: Path, frames: int, report: Callable[[str], None], *, min_speech_ms: int = 0
    ) -> None:
        self._audio = audio
        self._frames = frames
        self._report = report
        self._min_speech_ms = min_speech_ms
        self._windows: dict[int, tuple[tuple[int, int], ...]] = {}
        self._unavailable = False

    def confirm(self, start: float, end: float, rms: float) -> bool:
        if self._unavailable or rms < _QUIET_MONITOR_RMS:
            return False
        first = max(0, int(start * _RATE))
        last = min(self._frames, int(end * _RATE))
        if last <= first:
            return False
        try:
            for block in range(first // _WINDOW, (last - 1) // _WINDOW + 1):
                if block not in self._windows:
                    self._windows[block] = self._read_window(block)
                if any(first < stop and last > begin for begin, stop in self._windows[block]):
                    return True
        except Exception:
            # This is extra evidence, not the recorder or transcriber. An unavailable
            # detector must not discard an otherwise usable note or log SDK internals.
            self._unavailable = True
            self._report(
                "Warning: could not check quiet system audio for speech. "
                "Using the normal level for the remaining audio."
            )
        return False

    def _read_window(self, block: int) -> tuple[tuple[int, int], ...]:
        offset = max(0, block * _WINDOW - _CONTEXT)
        with wave.open(str(self._audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                1,
                const.BYTES_PER_SAMPLE,
                _RATE,
            ):
                raise ValueError("Expected mono 16-bit, 16 kHz audio")
            if offset >= wav.getnframes():
                return ()
            wav.setpos(offset)
            samples = np.frombuffer(
                wav.readframes((block + 1) * _WINDOW + _CONTEXT - offset), dtype="<i2"
            ).astype(np.float32)
        samples /= _PCM16_SCALE
        # An ordinary remote STT run should not import faster-whisper and CTranslate2.
        # A missing local VAD is handled by the optional check in confirm().
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

        spans = get_speech_timestamps(
            samples,
            VadOptions(
                min_silence_duration_ms=_PAUSE_MS,
                speech_pad_ms=_SPEECH_PAD_MS,
                min_speech_duration_ms=self._min_speech_ms,
            ),
        )
        return tuple((offset + span["start"], offset + span["end"]) for span in spans)


def _keep_active_uploads(
    segments: list[Segment], active: Callable[[float, float], bool]
) -> list[Segment]:
    """Cloud text spans an upload, not a speech turn. Look for speech within it;
    keep its text once with the original offset, never guess where the words go."""
    width = const.SILENCE_WINDOW_SEC
    kept = []
    for segment in segments:
        for i in range(ceil((segment.end - segment.start) / width)):
            start = segment.start + i * width
            if active(start, min(segment.end, start + width)):
                kept.append(segment)
                break
    return kept


def filter_mic_channel(
    segments: list[Segment],
    mic: np.ndarray,
    monitor: np.ndarray,
    rate: int,
    pause_threshold: float,
    *,
    given: Given,
) -> list[Segment]:
    """Check the mic against the monitor. Only timed words can be cut at a pause. A model given
    speech alone has cut it there itself, and has made nothing up over silence."""
    if given == "speech":
        return segments
    if given == "uploads":
        return _keep_active_uploads(segments, lambda a, b: _user_speaks(a, b, mic, monitor, rate))
    split = split_on_silence(segments, mic, rate, pause_threshold, monitor_samples=monitor)
    return filter_mic_segments(split, mic, monitor, rate, pause_threshold)


def filter_monitor_segments(
    segments: list[Segment],
    raw: np.ndarray,
    raw_rate: int,
    normalized: Path,
    report: Callable[[str], None],
    *,
    given: Given = "sound",
) -> tuple[list[Segment], bool]:
    """Filter the remote side and say whether the audio was missing throughout. Text that rests
    on speech alone is kept whole: by the level a quiet call loses one word in seven."""
    speech = _QuietSpeech(
        normalized,
        len(raw) * _RATE // raw_rate,
        report,
        min_speech_ms=_UPLOAD_MIN_SPEECH_MS if given == "uploads" else 0,
    )
    if given == "uploads":

        def active(start: float, end: float) -> bool:
            rms = _rms_for_range(start, end, raw, raw_rate)
            return rms >= const.SILENCE_RMS_THRESHOLD or speech.confirm(start, end, rms)

        kept = _keep_active_uploads(segments, active)
    elif given == "speech":
        kept = segments
    else:
        kept = filter_silent_segments(segments, raw, raw_rate, confirm_quiet=speech.confirm)
    missing = not kept and is_silent_throughout(raw, raw_rate)
    if missing:
        report(
            "Warning: the system audio is silent for the whole recording, so the other "
            "side was not recorded."
        )
    return kept, missing
