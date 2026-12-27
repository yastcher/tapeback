"""faster-whisper's voice detector as `_transducer_worker` uses it, on the engine's PYTHONPATH.

The tones of `tones.py` are speech, but for the phone's. It works in their frames, so a stretch
is padded to a whole one; tests/test_transducer_engine.py holds it to the real package.
"""

from dataclasses import dataclass
from math import ceil, inf

import numpy as np
from tones import FRAME_SECONDS, who_speaks  # ty: ignore[unresolved-import] -- on that path

FRAME = round(FRAME_SECONDS * 16000)


@dataclass
class VadOptions:
    max_speech_duration_s: float = inf
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400


def get_speech_timestamps(audio: np.ndarray, vad_options: VadOptions) -> list[dict[str, int]]:
    assert audio.dtype == np.float32
    silence = vad_options.min_silence_duration_ms * 16
    pad = ceil(vad_options.speech_pad_ms * 16 / FRAME) * FRAME
    longest = min(vad_options.max_speech_duration_s * 16000 - 2 * pad, len(audio) + 1)
    stretches: list[list[int]] = []
    for _who, start, end in who_speaks(audio, 16000):
        first, last = round(start * 16000), round(end * 16000)
        if stretches and first - stretches[-1][1] < silence:
            stretches[-1][1] = max(stretches[-1][1], last)
        else:
            stretches.append([first, last])
    if stretches and len(audio) - stretches[-1][1] < silence:
        stretches[-1][1] = len(audio)  # nobody knows yet that it has ended
    whole = [
        (first, min(first + int(longest), end))
        for start, end in stretches
        for first in range(start, end, int(longest))
    ]
    edges = [0, *(edge for stretch in whole for edge in stretch), len(audio)]
    return [
        {
            "start": start - min(pad, (start - edges[2 * i]) // 2 if i else start),
            "end": end + min(pad, (edges[2 * i + 3] - end) // (2 if i < len(whole) - 1 else 1)),
        }
        for i, (start, end) in enumerate(whole)
    ]
