"""The process of GigaAM and Parakeet (`_engine`): the model, the recording and the device.

It says what it hears a piece of speech at a time, {"seconds": 21.4, "tokens": [["▁Hel", 1200,
1280], ["lo", 1280, 1400]]}: how far it has got, and the parts of words, each with its start and
end in milliseconds of the recording. Its answer is {"speech": 812.4}: how many seconds of the
recording are speech.
"""

import os
import sys
import wave
from collections.abc import Iterable, Iterator

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from tapeback._engine_worker import open_model, read, say

RATE = 16000  # of the models, of the voice detector and of the channels tapeback splits
# The recording is read by the window, so that memory does not grow with it.
WINDOW_SECONDS = 300
# GigaAM was made for no more, and Parakeet's memory grows with the piece, 4.3 MB a second.
LONGEST_SECONDS = 25.0
# Speech this close together goes to the model in one piece: it hears a word better among others.
# Further apart, the silence between would cost as much as speech and add nothing.
JOIN_SECONDS = 3.0
PAD_MS = 160
# The decoder's steps are tiny and go through the processor, on the card too, and the engine shares
# each out among nearly all of it. On a busy machine those threads wait for one another many times
# longer than the work takes: docs/spec/2026-12-27-speech-models.md, "Threads".
THREADS_BESIDE_THE_CARD = 2
SPEECH = VadOptions(
    min_silence_duration_ms=500, speech_pad_ms=PAD_MS, max_speech_duration_s=LONGEST_SECONDS
)


def main(model_file: str, audio: str, device: str) -> None:
    model, where = open_model(model_file, device)
    threads = THREADS_BESIDE_THE_CARD if where == "vulkan" else _cores()
    with model, model.session(n_threads=threads) as session, wave.open(audio, "rb") as wav:
        say(device=where)
        speech = 0.0
        for start, sound in _pieces(wav):
            at = round(start / RATE * 1000)
            # A numpy array is taken, whatever the package's types say.
            result = session.run(sound, timestamps="token")  # ty: ignore[invalid-argument-type]
            say(
                seconds=(start + len(sound)) / RATE,
                tokens=[[t.text, at + t.t0_ms, at + t.t1_ms] for t in result.tokens],
            )
            speech += len(sound) / RATE
        say(speech=speech)


def _cores() -> int:
    """The processor's cores, each counted by the system as two. One that counts them singly gets a
    thread for every other core: with one for each, the engine would wait for itself beside anything
    else that runs."""
    return max(1, (os.process_cpu_count() or 1) // 2)


def _pieces(wav: wave.Wave_read) -> Iterator[tuple[int, np.ndarray]]:
    """The speech of a recording, piece by piece: the first sample of each and its sound."""
    window = 0
    while window < wav.getnframes():
        wav.setpos(window)
        sound = read(wav, WINDOW_SECONDS)
        spans = [(s["start"], s["end"]) for s in get_speech_timestamps(sound, SPEECH)]
        heard = len(sound)
        if window + heard < wav.getnframes():
            # The window may have ended in the middle of a word. Speech that reaches its end is
            # heard with the next one; after silence, one that begins there keeps its onset.
            cut = bool(spans) and spans[-1][1] == heard
            heard = spans.pop()[0] if cut else heard - PAD_MS * RATE // 1000
        for start, end in _joined(spans):
            yield window + start, sound[start:end]
        window += heard


def _joined(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    for start, end in spans:
        near = pieces and start - pieces[-1][1] <= JOIN_SECONDS * RATE
        if near and end - pieces[-1][0] <= LONGEST_SECONDS * RATE:
            pieces[-1] = (pieces[-1][0], end)
        else:
            pieces.append((start, end))
    return pieces


if __name__ == "__main__":
    main(*sys.argv[1:])
