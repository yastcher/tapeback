import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback.channel import gate_inactive_regions

_MAX_MERGE_ERROR_CHARS = 500


def _check_ffmpeg() -> None:
    """Raise RuntimeError if ffmpeg is not found."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Install: sudo apt install ffmpeg")


def merge_channels(monitor_wav: Path, mic_wav: Path, output_dir: Path, frames: int) -> Path:
    """Merge two mono WAVs into a stereo WAV (left=mic, right=monitor), `frames` long: a
    shorter channel is padded with silence, never a longer one cut (ADR-022).

    The stereo file is the vault archive and the source for per-channel RMS
    analysis. The dual-channel pipeline derives its 16 kHz Whisper inputs
    separately via split_channels_16k(), so no mixed-down mono is produced here.

    Returns the stereo WAV path.
    """
    _check_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    stereo_path = output_dir / const.FILE_STEREO
    merge_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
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
    ]
    try:
        subprocess.run(merge_cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        # The run log is shareable. Keep one error line, not ffmpeg's command or metadata.
        stderr = exc.stderr or b""
        for path, label in (
            (mic_wav, b"microphone input"),
            (monitor_wav, b"system audio input"),
            (stereo_path, b"stereo output"),
        ):
            stderr = stderr.replace(os.fsencode(path.absolute()), label)
            stderr = stderr.replace(os.fsencode(path), label)
        first = next((line for line in stderr.splitlines() if line.strip()), b"")
        printable = "".join(
            ch if ch.isprintable() else " " for ch in first.decode(errors="replace")
        )
        detail = " ".join(printable.split())[:_MAX_MERGE_ERROR_CHARS].rstrip()
        message = f"ffmpeg failed to merge audio (exit {exc.returncode})"
        raise RuntimeError(f"{message}: {detail}" if detail else message) from None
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
    _check_ffmpeg()

    output_dir.mkdir(parents=True, exist_ok=True)
    mic_16k_path = output_dir / const.FILE_MIC_16K
    monitor_16k_path = output_dir / const.FILE_MONITOR_16K

    subprocess.run(
        [
            "ffmpeg",
            "-y",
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
        capture_output=True,
        check=True,
    )

    return mic_16k_path, monitor_16k_path


def get_channel_count(audio_path: Path) -> int:
    """Return the number of channels in a WAV file."""
    with wave.open(str(audio_path), "rb") as wf:
        return wf.getnchannels()


def convert_to_mono16k(input_file: Path, output_dir: Path) -> Path:
    """Convert any audio file to 16kHz mono WAV for Whisper.

    Used by `tapeback process` for pre-recorded files.
    """
    _check_ffmpeg()

    if not input_file.exists():
        raise RuntimeError(f"File not found: {input_file}")
    if input_file.stat().st_size == 0:
        raise RuntimeError("No audio recorded. Check your audio devices.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / const.FILE_MONO_16K

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_file),
            "-ac",
            "1",
            "-ar",
            str(const.SAMPLE_RATE_16K),
            str(output_path),
        ],
        capture_output=True,
        check=True,
    )

    return output_path


def gate_wav_inactive(
    wav_path: Path,
    target_raw: np.ndarray,
    other_raw: np.ndarray,
    raw_sr: int,
) -> None:
    """Silence the listening regions of a 16 kHz mono WAV in place.

    Reads the WAV, zeroes windows where the speaker is inactive (see
    channel.gate_inactive_regions), and writes it back — so Whisper never sees the
    mic channel's pauses and can't hallucinate loops on them.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    gated = gate_inactive_regions(samples, target_raw, other_raw, raw_sr)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(gated.astype(np.int16).tobytes())
