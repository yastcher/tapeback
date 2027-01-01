"""The live note and the speech model that writes it, GigaAM: what the terminal says of the model
while the call goes on, and what it does not.

The engine's process is real, and in it tests/fake_engine.
"""

import itertools
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tapeback import _engine
from tapeback import live as live_module
from tapeback.live import LiveTranscriber
from tapeback.settings import Settings
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_hub import hub
from tests.fake_parecord import wait_until

pytestmark = pytest.mark.usefixtures("cpu_only", "nemotron")


def _lines(live: LiveTranscriber) -> list[str]:
    return [line for line in live.live_md_path.read_text().splitlines() if line.startswith("[")]


def test_the_live_note_has_the_lines_the_finished_one_will(tmp_path, tmp_vault, monkeypatch):
    """GigaAM makes up no subtitles, so none are cut out of it, and it ends a segment at every
    pause, so a line goes on over one."""
    they_say(monkeypatch, Me=["To be continued.", "Thanks for watching."])
    record(tmp_path / "mic.wav", 9.0, [(0.0, 2.0, "Me", 0.5), (3.5, 5.5, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 9.0, [])
    settings = Settings(vault_path=tmp_vault, stt_model="gigaam-v4")

    live = LiveTranscriber(settings, "draft", tmp_path / "mic.wav", tmp_path / "monitor.wav")
    live._process_chunk()

    assert _lines(live) == ["[00:00:00] **You:** To be continued. Thanks for watching."]


def _my_side_of_a_call(tmp_path, vault, **options) -> LiveTranscriber:
    """Its first piece: you say one thing, and the other side is silent."""
    record(tmp_path / "mic.wav", 6.0, [(0.0, 2.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 6.0, [])
    settings = Settings(vault_path=vault, stt_model="gigaam-v4").model_copy(update=options)
    return LiveTranscriber(settings, "draft", tmp_path / "mic.wav", tmp_path / "monitor.wav")


def test_a_download_is_announced_once_and_the_pieces_after_it_are_silent(
    tmp_path, tmp_vault, monkeypatch, capsys
):
    """The first piece may wait for the model for minutes, and the draft is empty meanwhile."""
    hub(monkeypatch, tmp_path / "hub" / "model.gguf", cached=False)
    they_say(monkeypatch, Me=["Shall we start?", "Then we go on with it."])
    live = _my_side_of_a_call(tmp_path, tmp_vault)

    live._process_chunk()

    assert capsys.readouterr().err.splitlines() == [
        "Downloading the speech model gigaam-v4-e2e-rnnt-Q8_0.gguf (0 MiB), once...",
        "Transcription: GigaAM v4 on cpu",
    ]
    record(tmp_path / "mic.wav", 14.0, [(0.0, 2.0, "Me", 0.5), (9.0, 11.0, "Me", 0.5)])
    they_say(monkeypatch, Me=["Then we go on with it."])

    live._process_chunk()

    assert capsys.readouterr().err == ""
    assert [segment.text for segment in live._segments] == [
        "Shall we start?",
        "Then we go on with it.",
    ]


def test_a_draft_without_its_model_says_so_in_a_line_and_once(
    tmp_path, tmp_vault, monkeypatch, capsys
):
    """It tries again with every piece: a page of traceback a minute ran over the terminal."""
    tries = hub(monkeypatch, tmp_path, cached=False, down=ConnectionError("no route"))
    monkeypatch.setattr(live_module, "CTRL_C_SECONDS", 0.01)
    live = _my_side_of_a_call(tmp_path, tmp_vault, live_interval=0.01)

    live.start()
    assert wait_until(lambda: len(tries) >= 3)
    live.stop()

    assert capsys.readouterr().err.splitlines() == [
        "Downloading the speech model gigaam-v4-e2e-rnnt-Q8_0.gguf (0 MiB), once...",
        "Warning: the live note gets no words: the speech model could not be downloaded from "
        "huggingface.co (ConnectionError)",
    ]


def test_how_far_the_first_piece_has_got_is_no_news(tmp_path, tmp_vault, monkeypatch, capsys):
    """A minute of sound takes a slow machine longer than a progress line waits."""
    they_say(monkeypatch, Me=["Shall we start?"])
    a_minute_a_look = SimpleNamespace(monotonic=itertools.count(step=60).__next__)
    monkeypatch.setattr("tapeback._timing.time", a_minute_a_look)
    live = _my_side_of_a_call(tmp_path, tmp_vault)

    live._process_chunk()

    assert capsys.readouterr().err == "Transcription: GigaAM v4 on cpu\n"


def test_the_terminals_ctrl_c_ends_the_engine_too_and_that_is_no_news(
    tmp_path, tmp_vault, monkeypatch, capsys
):
    """It reaches every process the terminal started, a moment before stop() is called."""
    they_say(monkeypatch, Me=["Shall we start?"])
    monkeypatch.setenv("FAKE_ENGINE", "hangs")
    engines: list[subprocess.Popen] = []

    class Engine(subprocess.Popen):
        def __init__(self, args, **kwargs) -> None:
            super().__init__(args, **kwargs)
            if "tapeback._transducer_worker" in args:  # and not ffmpeg, nor another thread's
                engines.append(self)

    monkeypatch.setattr(_engine.subprocess, "Popen", Engine)
    live = _my_side_of_a_call(tmp_path, tmp_vault, live_interval=0.01)
    live.start()
    assert wait_until(lambda: "Transcription: GigaAM v4 on cpu" in live._said)
    monkeypatch.delenv("FAKE_ENGINE")

    engines[0].send_signal(signal.SIGINT)
    engines[0].wait(timeout=10)
    time.sleep(0.2)
    live.stop()

    assert capsys.readouterr().err == "Transcription: GigaAM v4 on cpu\n"
    assert [segment.text for segment in live._segments] == ["Shall we start?"]


def test_a_piece_is_not_kept_for_another_run(tmp_path, tmp_vault, monkeypatch):
    """Nobody asks for it again, and two hours of pieces pushed out the channels somebody will."""
    they_say(monkeypatch, Me=["Shall we start?"])

    _my_side_of_a_call(tmp_path, tmp_vault)._process_chunk()

    assert list(Path(os.environ["XDG_DATA_HOME"]).rglob("*.json")) == []
