"""The process the diarization engine runs in: `python -m tapeback._nemotron_worker` with
three arguments, the model, the recording and the device.

A process of its own, as Whisper's is (ADR-003). The engine is native code on a graphics
driver: a crash there ends this process, not the one that holds the transcript. Part of the
card stays taken until the process ends, which in the tray would be for good. And the
engine's own log goes to stderr, which `_nemotron` quotes only when the run fails.

The device is "gpu", the graphics card if there is one, or "cpu". stdout is a JSON object a line:
{"device": "vulkan"} once the model is loaded, {"seconds": 60.0} after each minute of sound,
and last {"turns": [[1, 0, 2500]], "most": 8}: a speaker's number, from 1, with the start and
end of their turn in milliseconds, and how many speakers the model can tell apart.
"""

import json
import sys
import wave

import numpy as np
import transcribe_cpp

# Fed by the minute, the engine holds 284 MB for a call of 90 minutes instead of 2.5 GB and
# gives the same turns.
FEED_SECONDS = 60
FULL_SCALE = 32768.0


def _say(**event: object) -> None:
    print(json.dumps(event), flush=True)


def _graphics_card() -> transcribe_cpp.BackendDevice | None:
    """A card of its own memory, through Vulkan. An integrated one shares the CPU's memory and
    heat, and the CPU alone is already 20 times faster than the call."""
    devices = transcribe_cpp.backends()
    return next((d for d in devices if d.kind == "vulkan" and d.device_type == "gpu"), None)


def main(model_file: str, audio: str, device: str) -> None:
    card = _graphics_card() if device == "gpu" else None
    model = (
        transcribe_cpp.Model(model_file, device=card)
        if card
        else transcribe_cpp.Model(model_file, backend="cpu")
    )
    with model, model.diarize_session() as session, wave.open(audio, "rb") as wav:
        _say(device="vulkan" if card else "cpu")
        stream = session.stream()
        while piece := wav.readframes(wav.getframerate() * FEED_SECONDS):
            stream.feed(np.frombuffer(piece, dtype=np.int16).astype(np.float32) / FULL_SCALE)
            _say(seconds=wav.tell() / wav.getframerate())
        turns = [[t.speaker_id, t.t0_ms, t.t1_ms] for t in stream.flush().segments]
        _say(turns=turns, most=model.diarize_info.max_speakers)


if __name__ == "__main__":
    main(*sys.argv[1:])
