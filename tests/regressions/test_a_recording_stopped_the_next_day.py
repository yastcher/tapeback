"""A recording that is stopped the next day keeps its times (ADR-022).

The terminal was closed on a call, or the power went, and `tapeback stop` comes hours later, over
a sleep of the machine or its restart. What was said after a break in the sound, or by a device
that woke up late, still stands where it was said, though the clocks may no longer tell when the
recorders ended.

Faked: `parecord` (a script on PATH) and the Whisper model. What the clocks had done is told by
the files' times and by the session's own.
"""

import json
import os
import signal
import time
from unittest.mock import patch

import numpy as np
import pytest

from tapeback.cli import cli
from tapeback.recorder import Recorder
from tests.fake_parecord import gone, wait_until
from tests.fixtures import create_mono_wav_segments, mock_whisper_by_channel, wav_samples

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-12-28_23-10-45"
RATE = 48000
HOUR = 3600.0


def _gap(channel: str, begins: str, ends: str, why: str = "no sound reached its recorder") -> str:
    return f"> [!warning] {channel} was not recorded from 00:00:{begins} to 00:00:{ends}: {why}."


BREAK = _gap("The microphone", "05", "09")


@pytest.fixture
def stopped_later(runner, vault_env, fake_audio, fake_parecord, recording_started):
    """A call of 11 seconds: the microphone is heard from second 2 to 5 and from 9 on, the other
    side all along. Then the recorders end, `ran_on` seconds after the sound, and nobody sees it.

    By the machine's clock the recording began `clock` seconds before that and the stop comes
    `since` seconds after it; the seconds of the recording are at `ticks` by then. With `mic_died`
    the microphone's recorder was seen to die at that second, before the break ended; of its file
    `on_disk` seconds are left. Returns the saved audio, a column for each side, and what the note
    says was not recorded."""

    def stop(*, ran_on=0.5, clock=None, since=60.0, ticks=None, mic_died=None, on_disk=None):
        mic = [(3, 0.4), (2, 0.8)][: 1 if mic_died else 2]
        create_mono_wav_segments(fake_audio / "fake.mic.wav", RATE, mic)
        create_mono_wav_segments(fake_audio / "fake.monitor.wav", RATE, [(11, 0.6)])
        recording_started(SESSION, diarize=False)
        ended, wrote = 11 + ran_on, time.time() - since
        file = Recorder().session_file
        session = json.loads(file.read_text())
        heard = {"mic": [[0, 2.0], [3 * RATE * 2, 9.0]][: len(mic)], "monitor": [[0, 0.0]]}
        if on_disk:
            os.truncate(session["takes"]["mic"][0]["path"], 44 + on_disk * RATE * 2)
        for channel, (take,) in session["takes"].items():
            os.kill(take["pid"], signal.SIGKILL)
            assert wait_until(lambda pid=take["pid"]: gone(pid))
            os.utime(take["path"], (wrote, wrote))
            take["heard"] = heard[channel]
        if mic_died:
            session["takes"]["mic"][0]["ended"] = mic_died
        session["clock"] = wrote - (ended if clock is None else clock)
        session["ticks"] = time.monotonic() - (ended + since if ticks is None else ticks)
        file.write_text(json.dumps(session))

        model = mock_whisper_by_channel([(2, 5, "Hello.")], [(5, 9, "Good evening.")])
        with patch("tapeback.transcriber.WhisperModel", return_value=model):
            result = runner.invoke(cli, ["stop"])
        assert result.exit_code == 0, result.output + repr(result.exception)

        note = (vault_env / "meetings" / f"{SESSION}.md").read_text()
        audio = wav_samples(vault_env / "attachments" / "audio" / f"{SESSION}.wav")
        callouts = [line for line in note.splitlines() if line.startswith("> [!warning]")]
        return audio.reshape(-1, 2), callouts

    return stop


@pytest.mark.parametrize(
    ("clocks", "callouts"),
    [
        pytest.param({}, [BREAK], id="a minute later"),
        pytest.param({"since": 8 * HOUR, "ticks": 71.5}, [BREAK], id="the machine slept since"),
        pytest.param({"since": 8 * HOUR, "ticks": -4e4}, [BREAK], id="it was restarted since"),
        pytest.param({"since": 8 * HOUR, "ticks": 2e4}, [BREAK], id="and has run for longer"),
        pytest.param({"clock": 11.5 + HOUR}, [BREAK], id="it slept during the call"),
        pytest.param({"clock": 11.5 - HOUR}, [BREAK], id="its clock was set back an hour"),
        pytest.param(
            {"ran_on": 20.5},
            [BREAK, _gap("The microphone", "11", "31"), _gap("The system audio", "11", "31")],
            id="the sound had ended long before the recorders",
        ),
    ],
)
def test_what_was_said_stands_where_it_was_however_late_the_stop_comes(
    stopped_later, fake_audio, clocks, callouts
):
    audio, said = stopped_later(**clocks)

    mic = wav_samples(fake_audio / "fake.mic.wav")
    woke, broke = (np.zeros(seconds * RATE, dtype=np.int16) for seconds in (2, 4))
    assert np.array_equal(
        audio[:, 0], np.concatenate([woke, mic[: 3 * RATE], broke, mic[3 * RATE :]])
    )
    assert np.array_equal(audio[:, 1], wav_samples(fake_audio / "fake.monitor.wav"))
    assert said == callouts


@pytest.mark.parametrize("ticks", [None, 2e4], ids=["hours later", "after a restart"])
def test_a_side_that_was_lost_is_told_of_up_to_the_end_of_the_call_not_to_the_stop(
    stopped_later, ticks
):
    _audio, said = stopped_later(mic_died=5.5, since=8 * HOUR, ticks=ticks)

    why = "its recorder stopped and could not be restarted"
    assert said == [_gap("The microphone", "05", "11", why)]


def test_what_was_not_on_the_disk_yet_when_the_power_went_is_lost_and_nothing_else(
    stopped_later, fake_audio
):
    """The file holds less than what had been noted of it."""
    audio, said = stopped_later(on_disk=2, since=8 * HOUR, ticks=-4e4)

    mic = wav_samples(fake_audio / "fake.mic.wav")
    woke, lost = (np.zeros(seconds * RATE, dtype=np.int16) for seconds in (2, 7))
    assert np.array_equal(audio[:, 0], np.concatenate([woke, mic[: 2 * RATE], lost]))
    why = "its recorder stopped and could not be restarted"
    assert said == [_gap("The microphone", "04", "11", why)]
