"""GigaAM's and Parakeet's process: what of a recording it hears, how it fails, and what is kept
of a run that did not reach the end (ADR-024).

The process, its protocol and tapeback's side of it are real; in it, transcribe.cpp and the voice
detector are tests/fake_engine.
"""

import itertools
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from tapeback import _transducer as transducer_module
from tapeback._engine import EngineFailed
from tapeback._stt_models import ENGINE_MODELS
from tapeback._transducer import Transducer
from tapeback.settings import Settings
from tests.fake_engine import they_say, worker
from tests.fake_engine.tones import PHONE, record
from tests.fixtures import REPO_ROOT

IDLE = "0x0000000000000001"
ON_CARD = "Transcription: GigaAM v4 on vulkan"
ON_CPU = "Transcription: GigaAM v4 on cpu"


def hear(audio: Path, settings: Settings, on_status=print):
    return Transducer(settings, ENGINE_MODELS["gigaam-v4"]).transcribe(
        audio, stage="transcribe mic", on_status=on_status
    )


def texts(segments) -> list[str]:
    return [segment.text for segment in segments]


@pytest.fixture
def two_replies(tmp_path, nemotron, monkeypatch) -> Path:
    """Two pieces of speech, too far apart to be one."""
    they_say(monkeypatch, Ann=["The first one.", "The second one."])
    speech = [(1.0, 3.0, "Ann", 0.5), (40.0, 42.0, "Ann", 0.5)]
    return record(tmp_path / "mic_16k.wav", 43.0, speech, rate=16000)


def test_speech_alone_is_heard_and_a_word_on_the_edge_of_a_window_whole(
    tmp_path, monkeypatch, capsys
):
    """A recording is read five minutes at a time. Of eleven minutes the model gets the three
    stretches somebody speaks in, and the one that lies across the edge comes once, whole."""
    they_say(monkeypatch, Ann=["Yes.", "The report is ready."], Boris=["Go on."])
    speech = [
        (1.5, 3.5, "Ann", 0.5),
        (100.0, 110.0, PHONE, 0.5),
        (299.5, 301.5, "Ann", 0.5),
        (650.54, 652.54, "Boris", 0.5),  # on the tenths of the third window
    ]
    audio = record(tmp_path / "mic_16k.wav", 660.0, speech, rate=16000)

    worker(monkeypatch, "tapeback._transducer_worker").main(str(audio), str(audio), "cpu")

    device, *heard, answer = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert device == {"device": "cpu"}
    assert [event["seconds"] for event in heard] == [3.7, 301.7, 652.74]
    assert ["".join(text for text, _, _ in event["tokens"]) for event in heard] == [
        "▁Yes.",
        "▁The▁report▁is▁ready.",
        "▁Go▁on.",
    ]
    assert [(e["tokens"][0][1], e["tokens"][-1][2]) for e in heard] == [
        (1500, 3500),
        (299500, 301500),
        (650540, 652540),
    ]
    assert answer == {"speech": pytest.approx(7.2)}


@pytest.mark.parametrize(
    ("device", "processors", "threads"),
    [("gpu", 12, 2), ("cpu", 12, 6), ("cpu", 1, 1)],
)
def test_the_engine_leaves_room_for_the_rest_of_the_machine(
    tmp_path, monkeypatch, device, processors, threads
):
    """Left to itself, beside eight busy processes it was 25 times slower on the card."""
    monkeypatch.setattr(os, "process_cpu_count", lambda: processors)
    audio = record(tmp_path / "silence.wav", 1.0, [], rate=16000)
    module = worker(monkeypatch, "tapeback._transducer_worker")
    session = Mock(return_value=MagicMock())
    monkeypatch.setattr(sys.modules["transcribe_cpp"].Model, "session", session)

    module.main(str(audio), str(audio), device)

    session.assert_called_once_with(n_threads=threads)


def test_no_piece_is_longer_than_the_models_take(tmp_path, monkeypatch):
    """GigaAM was made for 25 s, and Parakeet's memory grows with the piece."""
    pieces = worker(monkeypatch, "tapeback._transducer_worker")._pieces
    audio = record(tmp_path / "mic_16k.wav", 61.0, [(0.0, 60.0, "Ann", 0.5)], rate=16000)

    with wave.open(str(audio), "rb") as wav:
        lengths = [len(sound) / 16000 for _start, sound in pieces(wav)]

    assert lengths == [24.6, 24.6, 11.0]


@pytest.mark.parametrize(("again", "lengths"), [(5.3, [5.7]), (5.4, [5.8]), (5.5, [1.4, 1.4])])
def test_replies_up_to_three_seconds_apart_are_one_piece(tmp_path, monkeypatch, again, lengths):
    """A model hears a word better among others, and the silence between two costs as much as
    speech. Each stretch comes with 0.2 s of what surrounds it, so 5.4 s begins 3.0 s after 2.0."""
    pieces = worker(monkeypatch, "tapeback._transducer_worker")._pieces
    speech = [(1.0, 2.0, "Ann", 0.5), (again, again + 1.0, "Ann", 0.5)]
    audio = record(tmp_path / "mic_16k.wav", 8.0, speech, rate=16000)

    with wave.open(str(audio), "rb") as wav:
        assert [len(sound) / 16000 for _start, sound in pieces(wav)] == lengths


def test_an_empty_recording_has_no_words(tmp_path, tmp_vault, nemotron, monkeypatch):
    they_say(monkeypatch)
    audio = record(tmp_path / "mic_16k.wav", 0.0, [], rate=16000)

    segments, info = hear(audio, Settings(vault_path=tmp_vault, device="cpu"))

    assert segments == []
    assert info == {"language": "unknown", "duration": 0.0, "speech": 0.0, "partial": False}


def test_a_card_that_fails_half_way_leaves_every_word_once(
    tmp_vault, two_replies, fake_nvidia_smi, monkeypatch
):
    """Scenario: the card is broken. The CPU hears it from the beginning, and says so."""
    fake_nvidia_smi(4096, IDLE)
    monkeypatch.setenv("FAKE_ENGINE", "the card crashes later")
    reported: list[str] = []

    segments, info = hear(
        two_replies, Settings(vault_path=tmp_vault, device="cuda"), reported.append
    )

    assert texts(segments) == ["The first one.", "The second one."]
    assert info["partial"] is False
    assert reported == [
        ON_CARD,
        "Warning: transcription failed, trying again on the CPU: the engine ended with code -6: "
        "fake engine: vk::DeviceLostError",
        ON_CPU,
    ]


def test_ctrl_c_on_the_cpu_leaves_what_the_card_heard(
    tmp_vault, two_replies, fake_nvidia_smi, monkeypatch
):
    """The card may have failed forty minutes in, and the CPU begins from the start."""
    fake_nvidia_smi(4096, IDLE)
    monkeypatch.setenv("FAKE_ENGINE", "the card crashes later")
    read, ctrl_c = json.loads, iter([KeyboardInterrupt()])

    def loads(line, **options):
        event = read(line, **options)
        if event.get("device") == "cpu":
            for pressed in ctrl_c:
                raise pressed
        return event

    monkeypatch.setattr("tapeback._engine.json.loads", loads)

    segments, info = hear(two_replies, Settings(vault_path=tmp_vault, device="cuda"))

    assert next(ctrl_c, None) is None
    assert texts(segments) == ["The first one."]
    assert (info["partial"], info["interrupted"]) == (True, True)


def test_a_cpu_that_fails_by_itself_leaves_what_the_card_heard_too(
    tmp_vault, two_replies, fake_nvidia_smi, monkeypatch
):
    """Memory ran out for both: forty minutes of the card's words went with the CPU's none."""
    fake_nvidia_smi(4096, IDLE)
    monkeypatch.setenv("FAKE_ENGINE", "the card crashes later, the CPU fails")

    segments, info = hear(two_replies, Settings(vault_path=tmp_vault, device="cuda"))

    assert texts(segments) == ["The first one."]
    assert info["partial"] is True


def test_an_engine_at_work_has_all_the_time_it_needs(tmp_vault, two_replies, monkeypatch):
    """It is ended after two minutes unless it has loaded its model by then, and hours of a call
    take a processor longer than that."""
    timers, at_work = [], []

    class Timer:
        def __init__(self, _seconds: float, _kill) -> None:
            self.cancelled = False
            timers.append(self)

        def start(self) -> None:
            pass

        def cancel(self) -> None:
            self.cancelled = True

    monkeypatch.setattr("tapeback._engine.threading.Timer", Timer)
    words = transducer_module.words_of
    monkeypatch.setattr(
        transducer_module,
        "words_of",
        lambda tokens: at_work.append(timers[-1].cancelled) or words(tokens),
    )

    hear(two_replies, Settings(vault_path=tmp_vault, device="cpu"))

    assert at_work == [True, True]


@pytest.mark.usefixtures("nemotron")
def test_an_english_call_with_a_russian_name_in_it_is_english(tmp_path, tmp_vault, monkeypatch):
    they_say(monkeypatch, Ann=["The report goes to Иван tomorrow."])
    audio = record(tmp_path / "mic_16k.wav", 6.0, [(1.0, 5.0, "Ann", 0.5)], rate=16000)

    _segments, info = hear(audio, Settings(vault_path=tmp_vault, device="cpu"))

    assert info["language"] == "en"


@pytest.mark.parametrize(("asked", "landed"), [("cuda", "cuda"), ("cpu", "cpu")])
def test_the_transcriber_knows_whether_the_card_has_to_cool(
    tmp_vault, two_replies, fake_nvidia_smi, asked, landed
):
    """TAPEBACK_STAGE_PAUSE_SECONDS idles between the channels when the card did the first one."""
    fake_nvidia_smi(4096, IDLE)
    model = Transducer(Settings(vault_path=tmp_vault, device=asked), ENGINE_MODELS["gigaam-v4"])

    model.transcribe(two_replies, stage="transcribe mic", on_status=print)

    assert model.device == landed


def test_words_heard_before_the_engine_died_are_kept(tmp_vault, two_replies, monkeypatch):
    """As with Whisper: a process the system killed for want of memory leaves what it said."""
    monkeypatch.setenv("FAKE_ENGINE", "dies later")
    reported: list[str] = []

    segments, info = hear(
        two_replies, Settings(vault_path=tmp_vault, device="cpu"), reported.append
    )

    assert texts(segments) == ["The first one."]
    assert info["partial"] is True
    assert reported == [
        ON_CPU,
        "Warning: transcription stopped early, keeping the 3 words heard: the engine ended with "
        "code 3: fake engine: loading the model",
    ]


def test_an_engine_that_hears_nothing_fails(tmp_vault, two_replies, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE", "fails")

    with pytest.raises(EngineFailed, match="out of memory"):
        hear(two_replies, Settings(vault_path=tmp_vault, device="cpu"))


def test_ctrl_c_keeps_what_was_heard_by_then(tmp_vault, two_replies):
    reported: list[str] = []

    def interrupt(line: str) -> None:
        reported.append(line)
        if "%" in line:
            raise KeyboardInterrupt

    with patch("tapeback._timing.time.monotonic", side_effect=itertools.count(step=100.0)):
        segments, info = hear(two_replies, Settings(vault_path=tmp_vault, device="cpu"), interrupt)

    assert texts(segments) == ["The first one."]
    assert info["partial"] is True
    assert reported == [
        ON_CPU,
        "  transcribe mic: 7% (0:03 / 0:43)",
        "Interrupted during 'transcribe mic': keeping the 3 words heard.",
    ]


_REAL_PIECES = """
import json, sys, wave
from tapeback._transducer_worker import _pieces
with wave.open(sys.argv[1]) as wav:
    print(json.dumps([[start, len(sound)] for start, sound in _pieces(wav)]))
"""


def test_the_real_voice_detector_finds_the_speech(tmp_path):
    """The fake one hears tones. This is faster-whisper's own, asked by the worker, on the
    microphone of the packages' smoke test: two sentences, then the other side's turn."""
    with wave.open(str(REPO_ROOT / "tests" / "smoke" / "speech.wav"), "rb") as stereo:
        sound = np.frombuffer(stereo.readframes(stereo.getnframes()), np.int16)
    audio = tmp_path / "mic_16k.wav"
    with wave.open(str(audio), "wb") as mono:
        mono.setparams((1, 2, 16000, 0, "NONE", ""))
        mono.writeframes(sound[::2].tobytes())

    result = subprocess.run(
        [sys.executable, "-c", _REAL_PIECES, str(audio)],
        env=os.environ | {"TRANSCRIBE_BACKENDS": "cpu"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == [[5632, 53760]]  # 0.35 s to 3.71 s, in samples
