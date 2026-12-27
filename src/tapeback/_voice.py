"""A speaker's voice: the mean embedding of their own clean speech (ADR-023).

The model is WeSpeaker's ResNet34, the one inside pyannote's pipeline, so a voice learned with
either engine compares with the other's. It hears Kaldi's filterbank, computed here in numpy;
tests/test_voice.py and the e2e suite hold both to what the torch stack gave.
"""

import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime

from tapeback import const
from tapeback._models import PinnedModel, pinned_file
from tapeback.models import DiarizationSegment
from tapeback.speaker_merge import unit, voice_pieces

MODEL = PinnedModel(
    what="voice model",
    repo=const.VOICE_MODEL,
    filename="voxceleb_resnet34_LM.onnx",
    revision="f0c48c298fd835726c27956a5d617bad7115627e",
    sha256="7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
    size=26530309,
)

# On this much of a person's own speech a stranger's voice came to 0.68 of a known one's at
# most, against the 0.8 a name needs; on less it is not a voice to compare.
ENOUGH_SECONDS = 6.0

# Kaldi's filterbank as the model was trained on it: 25 ms Hamming windows every 10 ms.
FRAME = 400
SHIFT = 160
FFT = 512
BANDS = 80
LOWEST_HZ = 20.0
PREEMPHASIS = 0.97


def _mel(hz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)


def _bank() -> np.ndarray:
    """Kaldi's triangles, straight in mel, over the bins below Nyquist: (bins, bands)."""
    edges = np.linspace(_mel(LOWEST_HZ), _mel(const.SAMPLE_RATE_16K / 2), BANDS + 2)
    bins = _mel(np.arange(FFT // 2) * const.SAMPLE_RATE_16K / FFT)[:, None]
    rise = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    fall = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    return np.maximum(0.0, np.minimum(rise, fall)).astype(np.float32)


_BANK = _bank()
_WINDOW = (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(FRAME) / (FRAME - 1))).astype(np.float32)


def fbank(samples: np.ndarray) -> np.ndarray:
    """Log-mel features of 16 kHz speech as a WAV holds it, (frames, bands), each band's mean
    taken out."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::SHIFT]
    frames = frames - frames.mean(axis=1, keepdims=True)
    first = frames[:, :1] * (1 - PREEMPHASIS)
    frames = np.concatenate([first, frames[:, 1:] - PREEMPHASIS * frames[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(frames * _WINDOW, FFT)[:, : FFT // 2]) ** 2
    features = np.log(np.maximum(power @ _BANK, np.finfo(np.float32).eps)).astype(np.float32)
    return features - features.mean(axis=0)


def voices_of(
    audio_path: Path, turns: list[DiarizationSegment], report: Callable[[str], None]
) -> dict[str, tuple[float, ...]]:
    """Each speaker's voice in a 16 kHz mono WAV, by label. A speaker with less than
    ENOUGH_SECONDS of speech of their own has none, and nobody's words but theirs are in it."""
    pieces = {label: voice_pieces(turns, label) for label in {t.speaker for t in turns}}
    pieces = {
        label: cuts
        for label, cuts in sorted(pieces.items())
        if sum(seconds for _, seconds in cuts) >= ENOUGH_SECONDS
    }
    if not pieces:
        return {}
    session = onnxruntime.InferenceSession(
        str(pinned_file(MODEL, report)), providers=["CPUExecutionProvider"]
    )
    with wave.open(str(audio_path), "rb") as wav:
        return {
            label: _mean_voice(session, [_samples(wav, *cut) for cut in cuts])
            for label, cuts in pieces.items()
        }


def _samples(wav: wave.Wave_read, start: float, seconds: float) -> np.ndarray:
    rate = wav.getframerate()
    wav.setpos(min(int(start * rate), wav.getnframes()))
    return np.frombuffer(wav.readframes(int(seconds * rate)), dtype=np.int16)


def _mean_voice(
    session: onnxruntime.InferenceSession, pieces: list[np.ndarray]
) -> tuple[float, ...]:
    vectors = [
        unit(np.asarray(session.run(None, {"feats": fbank(piece)[None]})[0])[0]) for piece in pieces
    ]
    return tuple(unit(np.mean(vectors, axis=0)).tolist())
