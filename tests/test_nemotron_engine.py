"""The engine's process: where it runs, how it fails, and what it is fed (ADR-023).

The process, its protocol and tapeback's side of it are real; in it, transcribe.cpp is
tests/fake_engine, which the last test holds to the real package.
"""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tapeback._engine import EngineFailed
from tapeback._nemotron import diarize
from tapeback.models import DiarizationSegment
from tapeback.settings import Settings
from tests.fake_engine import worker
from tests.fake_engine.tones import record
from tests.fixtures import REPO_ROOT

IDLE = "0x0000000000000001"
CLAMPED = "0x0000000000000024"  # SwPowerCap + SwThermalSlowdown, as caught live
ON_CARD = "Diarization: Nemotron-3-Diarization on vulkan"
ON_CPU = "Diarization: Nemotron-3-Diarization on cpu"

# Ann, a reply of Boris's inside her turn's pause, Ann again.
EXCHANGE = [(0.0, 2.0, "Ann", 0.5), (2.2, 2.6, "Boris", 0.5), (2.8, 5.0, "Ann", 0.5)]
TURNS = [
    DiarizationSegment("SPEAKER_00", 0.0, 2.0),
    DiarizationSegment("SPEAKER_01", 2.2, 2.6),
    DiarizationSegment("SPEAKER_00", 2.8, 5.0),
]


@pytest.fixture
def exchange(tmp_path, nemotron) -> Path:
    return record(tmp_path / "monitor_16k.wav", 5.0, EXCHANGE, rate=16000)


def test_turns_come_in_time_order(tmp_vault, exchange):
    """The engine lists one speaker's turns after another's. A word inside two turns goes to
    the first in the list, which has to be whoever began first."""
    found = diarize(Settings(vault_path=tmp_vault, device="cpu"), exchange, print)

    assert found.segments == TURNS
    assert found.engine == "nemotron"


@pytest.mark.parametrize(
    ("card", "said"),
    [
        ((4096, IDLE, ""), [ON_CARD]),
        ((300, IDLE, ""), [ON_CARD]),
        (
            (299, IDLE, ""),
            [
                "Warning: only 299 MiB VRAM free, below the 300 MiB diarization needs — using "
                "CPU. A previous CUDA out-of-memory leaks VRAM until the process restarts.",
                ON_CPU,
            ],
        ),
        (
            (4096, CLAMPED, ""),
            [
                "GPU still thermally clamped after 0s — proceeding anyway. It clears on idle, so "
                "a busy machine may never release it.",
                "Warning: GPU is thermally clamped and did not release — diarization runs on "
                "the CPU, which is faster in this state. Let the machine idle to clear it.",
                ON_CPU,
            ],
        ),
        ((4096, IDLE, "no card"), [f"{ON_CPU}: Vulkan finds no graphics card"]),
        ((4096, IDLE, "a chatty driver"), [ON_CARD]),
        (
            (4096, IDLE, "the card fails"),
            [
                "Warning: diarization failed, trying again on the CPU: the engine ended with "
                "code 1: transcribe_cpp.TranscribeError: loading the model: out of memory "
                "(status 9)",
                ON_CPU,
            ],
        ),
        (
            (4096, IDLE, "the card crashes"),
            [
                ON_CARD,
                "Warning: diarization failed, trying again on the CPU: the engine ended with "
                "code -6: fake engine: vk::DeviceLostError",
                ON_CPU,
            ],
        ),
        (
            (4096, IDLE, "the driver crashes"),
            [
                "Warning: diarization failed, trying again on the CPU: the engine ended with "
                "code -6: fake engine: \ufffd vk_icdNegotiateLoaderICDInterfaceVersion",
                ON_CPU,
            ],
        ),
        (
            (4096, IDLE, "the driver hangs"),
            [
                "Warning: diarization failed, trying again on the CPU: the engine did not start "
                "in 2 s, or ran out of memory",
                ON_CPU,
            ],
        ),
    ],
    ids=[
        *("idle", "just enough", "busy", "hot", "missing", "chatty", "no memory", "crash"),
        *("driver crash", "driver hang"),
    ],
)
def test_the_turns_are_the_same_wherever_they_are_found(
    tmp_vault, exchange, fake_nvidia_smi, monkeypatch, card, said
):
    """Scenario: the card is hot, busy or missing. The CPU does it, and says so."""
    free_mib, reasons, mood = card
    fake_nvidia_smi(free_mib, reasons)
    monkeypatch.setenv("FAKE_ENGINE", mood)
    if mood == "the driver hangs":
        monkeypatch.setattr("tapeback._engine.START_SECONDS", 2.0)
    settings = Settings(
        vault_path=tmp_vault, device="cuda", thermal_clamp_check=True, thermal_clamp_wait=0.0
    )
    reported: list[str] = []

    found = diarize(settings, exchange, reported.append)

    assert found.segments == TURNS
    assert reported == said


def test_on_the_cpu_no_graphics_driver_is_started(tmp_vault, exchange, monkeypatch):
    """A broken one would take the CPU's run down as well."""
    monkeypatch.setenv("FAKE_ENGINE", "the driver crashes")
    reported: list[str] = []

    found = diarize(Settings(vault_path=tmp_vault, device="cpu"), exchange, reported.append)

    assert found.segments == TURNS
    assert reported == [ON_CPU]


@pytest.mark.parametrize(
    ("mood", "why"),
    [
        (
            "fails",
            "the engine ended with code 1: transcribe_cpp.TranscribeError: loading the model: out "
            "of memory (status 9)",
        ),
        ("dies", "the engine ended with code 3"),
    ],
)
def test_an_engine_that_fails_on_the_cpu_too_says_what_it_said_last(
    tmp_vault, exchange, monkeypatch, mood, why
):
    monkeypatch.setenv("FAKE_ENGINE", mood)

    with pytest.raises(EngineFailed) as failed:
        diarize(Settings(vault_path=tmp_vault, device="cpu"), exchange, print)

    assert str(failed.value) == why


def test_ctrl_c_ends_the_engine_as_well(tmp_vault, exchange, monkeypatch):
    """It holds the card: left behind, it would starve the next recording's Whisper."""
    monkeypatch.setenv("FAKE_ENGINE", "hangs")

    def interrupt(line: str) -> None:
        assert line == ON_CPU
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        diarize(Settings(vault_path=tmp_vault, device="cpu"), exchange, interrupt)

    left = subprocess.run(
        ["ps", "--ppid", str(os.getpid()), "-o", "args="], capture_output=True, text=True
    )
    assert "_nemotron_worker" not in left.stdout


@pytest.mark.parametrize(
    ("asked", "mood", "device"),
    [("cpu", "", "cpu"), ("gpu", "", "vulkan"), ("gpu", "no card", "cpu")],
)
def test_a_recording_is_fed_by_the_minute(tmp_path, monkeypatch, capsys, asked, mood, device):
    """Handed over whole, 90 minutes took 2.5 GB. The lines are what the parent reads. The
    worker runs in this process here, where its own lines are counted as tested."""
    monkeypatch.setenv("FAKE_ENGINE", mood)
    audio = record(tmp_path / "long.wav", 130.0, [(125.0, 127.0, "Ann", 0.5)], rate=16000)

    worker(monkeypatch, "tapeback._nemotron_worker").main(str(audio), str(audio), asked)

    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"device": device},
        {"seconds": 60.0},
        {"seconds": 120.0},
        {"seconds": 130.0},
        {"turns": [[1, 125000, 127000]], "most": 8},
    ]


def test_a_long_recording_says_how_far_the_engine_has_got(tmp_path, tmp_vault, nemotron):
    audio = record(tmp_path / "long.wav", 130.0, [(125.0, 127.0, "Ann", 0.5)], rate=16000)
    reported: list[str] = []

    with patch("tapeback._timing.time.monotonic", side_effect=itertools.count(step=100.0)):
        diarize(Settings(vault_path=tmp_vault, device="cpu"), audio, reported.append)

    assert reported == [
        ON_CPU,
        "  diarize: 46% (1:00 / 2:10)",
        "  diarize: 92% (2:00 / 2:10)",
        "  diarize: 100% (2:10 / 2:10)",
    ]


def test_an_empty_recording_has_no_speakers(tmp_path, tmp_vault, nemotron):
    audio = record(tmp_path / "empty.wav", 0.0, [], rate=16000)

    found = diarize(Settings(vault_path=tmp_vault, device="cpu"), audio, print)

    assert (found.segments, dict(found.voices)) == ([], {})


_SURFACE = """
import dataclasses, inspect, json
import transcribe_cpp as t

def names(cls, used):
    return [f.name for f in dataclasses.fields(cls) if f.name in used]

print(json.dumps({
    "segment": names(t.SpeakerSegment, ("t0_ms", "t1_ms", "speaker_id", "p")),
    "update": names(t.DiarizeUpdate, ("segments", "processed_ms")),
    "info": names(t.DiarizeInfo, ("sample_rate", "max_speakers")),
    "device": names(t.BackendDevice, ("kind", "device_type")),
    "devices": sorted({type(d).__name__ for d in t.backends()}),
    "model": [p for p in inspect.signature(t.Model).parameters if p in ("backend", "device")],
    "token": names(t.Token, ("text", "t0_ms", "t1_ms")),
    "result": names(t.Result, ("tokens",)),
    "run": [p for p in inspect.signature(t.Session.run).parameters if p in ("pcm", "timestamps")],
    "session": [p for p in inspect.signature(t.Model.session).parameters if p == "n_threads"],
    "calls": [
        hasattr(t.Model, "diarize_info"), hasattr(t.Model, "diarize_session"),
        hasattr(t.DiarizeSession, "stream"), hasattr(t.DiarizeStream, "feed"),
        hasattr(t.DiarizeStream, "flush"), hasattr(t.Model, "session"),
        issubclass(t.TranscribeError, RuntimeError),
    ],
}))
"""


def _surface(**env: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", _SURFACE],
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_the_fake_engine_has_the_real_ones_shape():
    """A fake that drifts from the package proves only itself."""
    real = _surface()

    assert _surface(PYTHONPATH=str(REPO_ROOT / "tests" / "fake_engine")) == real
    assert real == {
        "segment": ["t0_ms", "t1_ms", "speaker_id", "p"],
        "update": ["segments", "processed_ms"],
        "info": ["sample_rate", "max_speakers"],
        "device": ["kind", "device_type"],
        "devices": ["BackendDevice"],
        "model": ["backend", "device"],
        "token": ["text", "t0_ms", "t1_ms"],
        "result": ["tokens"],
        "run": ["pcm", "timestamps"],
        "session": ["n_threads"],
        "calls": [True] * 7,
    }
