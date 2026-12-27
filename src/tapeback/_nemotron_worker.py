"""The diarization engine's process (`_engine`): the model, the recording and the device.

Its answer is {"turns": [[1, 0, 2500]], "most": 8}: a speaker's number, from 1, with the start and
end of their turn in milliseconds, and how many speakers the model can tell apart.
"""

import sys
import wave

from tapeback._engine_worker import open_model, read, say

# Fed by the minute, the engine holds 284 MB for a call of 90 minutes instead of 2.5 GB and
# gives the same turns.
FEED_SECONDS = 60


def main(model_file: str, audio: str, device: str) -> None:
    model, where = open_model(model_file, device)
    with model, model.diarize_session() as session, wave.open(audio, "rb") as wav:
        say(device=where)
        stream = session.stream()
        while (sound := read(wav, FEED_SECONDS)).size:
            # A numpy array is taken, whatever the package's types say.
            stream.feed(sound)  # ty: ignore[invalid-argument-type]
            say(seconds=wav.tell() / wav.getframerate())
        turns = [[t.speaker_id, t.t0_ms, t.t1_ms] for t in stream.flush().segments]
        say(turns=turns, most=model.diarize_info.max_speakers)


if __name__ == "__main__":
    main(*sys.argv[1:])
