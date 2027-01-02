"""Fixtures of the tests that stop a recording and make its note later (ADR-022). The call is one of
tones, recorded by the fake parecord and heard by the fake engine."""

from pathlib import Path

import pytest

from tapeback.cli import cli
from tests.calls import LOUD
from tests.fake_engine import they_say
from tests.fake_engine.tones import record


@pytest.fixture
def recorded_call(fake_audio, fake_parecord, monkeypatch):
    record(fake_audio / "fake.mic.wav", 5.5, [(0.0, 2.0, "Me", LOUD)])
    record(fake_audio / "fake.monitor.wav", 5.5, [(2.0, 5.0, "Ann", LOUD)])
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is ready."])
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")


@pytest.fixture
def run(runner):
    def invoke(*args: str | Path):
        result = runner.invoke(cli, list(map(str, args)))
        assert result.exit_code == 0, result.output + repr(result.exception)
        return result

    return invoke


@pytest.fixture
def refused(runner):
    """The last line of a command that could not do it."""

    def invoke(*args: str | Path) -> str:
        result = runner.invoke(cli, list(map(str, args)))
        assert result.exit_code == 1, result.output
        return result.output.splitlines()[-1]

    return invoke
