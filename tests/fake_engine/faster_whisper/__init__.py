"""faster-whisper as tapeback's processes use it, first on their import path: the voice detector in
`vad`, and a Whisper that hears the tones of `tones.py` and gives a phrase for every turn, the lines
of FAKE_SPEECH. FAKE_ENGINE spoils it at the second phrase: "dies later", "hangs later", or
"hangs later, and ends slowly", as one with a graphics card to give back.
"""

import json
import os
import signal
import sys
import time
import wave
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from tones import FULL_SCALE, who_speaks  # ty: ignore[unresolved-import] -- on that path

MOOD = os.environ.get("FAKE_ENGINE", "")


def _end_slowly(_signal: int, _frame: object) -> None:
    print("fake whisper: ending", file=sys.stderr, flush=True)
    time.sleep(1.0)
    os._exit(0)


def download_model(name: str, *, local_files_only: bool = False) -> str:
    return name


@dataclass
class WhisperModel:
    name: str
    device: str
    compute_type: str
    local_files_only: bool

    def transcribe(self, audio: str, **_options):
        with wave.open(audio, "rb") as wav:
            rate, seconds = wav.getframerate(), wav.getnframes() / wav.getframerate()
            sound = np.frombuffer(wav.readframes(wav.getnframes()), np.int16) / FULL_SCALE
        info = SimpleNamespace(language="en", language_probability=0.9, duration=seconds)
        return self._phrases(who_speaks(sound.astype(np.float32), rate)), info

    def _phrases(self, turns):
        lines = {who: iter(said) for who, said in json.loads(os.environ["FAKE_SPEECH"]).items()}
        for number, (who, start, end) in enumerate(turns, start=1):
            if number > 1 and MOOD == "dies later":
                os._exit(3)
            if number > 1 and MOOD.startswith("hangs later"):
                if MOOD.endswith("slowly"):
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                    signal.signal(signal.SIGTERM, _end_slowly)
                print("fake whisper: one phrase is out", file=sys.stderr, flush=True)
                time.sleep(60)
            text = " " + next(lines[who])
            word = SimpleNamespace(start=start, end=end, word=text, probability=0.9)
            yield SimpleNamespace(start=start, end=end, text=text, words=[word])


class BatchedInferencePipeline:
    pass
