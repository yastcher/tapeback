"""People as tones: a recording in which a fake can really hear who speaks, and when.

Everyone is a tone of their own pitch, so the sound itself carries the truth through
ffmpeg, the channel split and the cutting of pieces: speech taken from the wrong channel or a
second too early sounds like somebody else. The tone warbles, never the same way twice, over a
noise as breath is: a steady one would be its own copy at every period. Used on both sides of the
process boundary, by the tests as `tests.fake_engine.tones` and by the fake engine as `tones`.
"""

import wave
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

PEOPLE = ("Me", "Ann", "Boris", "Cyril", "Dora", "Egor", "Fay", "Gleb", "Hugo")
PHONE = "a ringing phone"  # a sound, and nobody's voice
# Under half of the engine's 16 kHz, and high enough for bands narrower than the steps.
PITCH = {PHONE: 350.0} | {who: 760.0 * 1.32**i for i, who in enumerate(PEOPLE)}
WARBLE = 0.06  # part of the pitch, about five times a second: a steady tone has no features
BREATH = 0.2  # of the tone, and lower than anyone's pitch
BREATHES_IN = 20  # seconds, and begins again
FRAME_SECONDS = 0.1
QUIETEST = 0.004  # of full scale
FULL_SCALE = 32768.0

type Speech = tuple[float, float, str, float]  # from, to, who, how loud (0..1)


def record(path: Path, seconds: float, *channels: Iterable[Speech], rate: int = 48000) -> Path:
    """A WAV with a channel for each list of speech, digital silence elsewhere."""
    tracks = np.zeros((int(seconds * rate), len(channels)), dtype=np.float64)
    for track, speech in zip(tracks.T, channels, strict=True):
        for start, end, who, level in speech:
            first, last = int(start * rate), int(end * rate)
            said = np.resize(voice(who, rate), last - first)
            # Cut short, a tone clicks, and a click is heard at every pitch.
            edge = np.minimum(np.arange(len(said)), np.arange(len(said))[::-1]) / (0.01 * rate)
            track[first:last] += level * said * np.minimum(edge, 1)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((len(channels), 2, rate, 0, "NONE", ""))
        wav.writeframes((tracks * (FULL_SCALE - 1)).astype(np.int16).tobytes())
    return path


@cache
def voice(who: str, rate: int) -> np.ndarray:
    """Somebody's voice from the moment they begin to speak, the same every time."""
    chance = np.random.default_rng(list(PITCH).index(who))

    def noise(lowest: float, highest: float) -> np.ndarray:
        hz = np.arange(BREATHES_IN * rate // 2 + 1) / BREATHES_IN
        turned = np.exp(2j * np.pi * chance.random(len(hz)))
        out = np.fft.irfft(np.where((hz > lowest) & (hz < highest), turned, 0))
        return out / out.std()

    def swing(times_a_second: np.ndarray) -> np.ndarray:
        return np.sin(2 * np.pi * np.cumsum(times_a_second) / rate)

    warble = swing(5 + noise(0.2, 1))
    return swing(PITCH[who] * (1 + WARBLE * warble)) + BREATH * noise(60, 600)


def who_speaks(samples: np.ndarray, rate: int) -> list[tuple[str, float, float]]:
    """Everyone's turns in one channel, in time order: (who, from, to). Two at once are two."""
    size = int(FRAME_SECONDS * rate)
    frames = samples[: len(samples) // size * size].reshape(-1, size)
    window = np.hanning(size)  # so that a loud voice does not leak into another's band
    power = np.abs(np.fft.rfft(frames * window)) ** 2
    hz = np.arange(power.shape[1]) / FRAME_SECONDS
    turns: list[tuple[str, float, float]] = []
    for who, pitch in PITCH.items():
        if who == PHONE:
            continue
        band = power[:, np.abs(hz / pitch - 1) < 2 * WARBLE].sum(axis=1)
        heard = np.sqrt(2 * band / size / np.square(window).sum()) >= QUIETEST
        changes = np.flatnonzero(np.diff(heard, prepend=False, append=False))
        for first, last in changes.reshape(-1, 2):
            turns.append((who, float(first * FRAME_SECONDS), float(last * FRAME_SECONDS)))
    return sorted(turns, key=lambda turn: turn[1])
