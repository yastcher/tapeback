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


def test_a_side_that_fails_does_not_take_the_other_ones_words_along(
    tmp_path, tmp_vault, monkeypatch
):
    monkeypatch.setattr(live_module, "CTRL_C_SECONDS", 0.01)
    they_say(monkeypatch, Me=["Shall we start?"], Ann=[])  # no line for her: the engine fails
    live = _my_side_of_a_call(tmp_path, tmp_vault)
    record(tmp_path / "monitor.wav", 6.0, [(3.0, 5.0, "Ann", 0.5)])

    live._try_chunk()

    assert _lines(live) == ["[00:00:00] **You:** Shall we start?"]
    they_say(monkeypatch, Ann=["Yes, let us."])

    live._try_chunk()

    assert _lines(live) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:03] **Other:** Yes, let us.",
    ]


def test_a_reply_begun_along_with_the_other_side_is_not_taken_for_its_repeat(
    tmp_path, tmp_vault, monkeypatch
):
    """The end of a piece is read again with the next one, and what was in it already is left
    out: of the same side, for two people may begin at once."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=[""])  # too little of her for a word
    record(tmp_path / "mic.wav", 6.0, [(4.5, 6.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 6.0, [(4.7, 6.0, "Ann", 0.5)])
    settings = Settings(vault_path=tmp_vault, stt_model="gigaam-v4")
    live = LiveTranscriber(settings, "draft", tmp_path / "mic.wav", tmp_path / "monitor.wav")
    live._process_chunk()
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["Yes, let us."])
    record(tmp_path / "mic.wav", 14.0, [(4.5, 6.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 14.0, [(4.7, 7.0, "Ann", 0.5)])

    live._process_chunk()

    assert _lines(live) == [
        "[00:00:04] **You:** Shall we start?",
        "[00:00:04] **Other:** Yes, let us.",
    ]


def test_a_sentence_two_pieces_share_is_whole(tmp_path, tmp_vault, monkeypatch):
    """The first piece ends in the middle of it, and the next one begins a little earlier: the
    stump used to stand in the note, and the sentence was left out as its repeat."""
    they_say(monkeypatch, Me=["We should"])
    record(tmp_path / "mic.wav", 6.0, [(4.4, 6.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 6.0, [])
    settings = Settings(vault_path=tmp_vault, stt_model="gigaam-v4")
    live = LiveTranscriber(settings, "draft", tmp_path / "mic.wav", tmp_path / "monitor.wav")
    live._process_chunk()
    assert _lines(live) == ["[00:00:04] **You:** We should"]
    they_say(monkeypatch, Me=["We should ship it on Friday.", "Agreed?"])
    record(tmp_path / "mic.wav", 14.0, [(4.4, 8.6, "Me", 0.5), (11.0, 12.5, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 14.0, [])

    live._process_chunk()

    assert _lines(live) == [
        "[00:00:04] **You:** We should ship it on Friday.",
        "[00:00:11] **You:** Agreed?",
    ]


def test_a_piece_the_engine_did_not_finish_is_taken_up_where_it_stopped(
    tmp_path, tmp_vault, monkeypatch
):
    monkeypatch.setenv("FAKE_ENGINE", "dies later")  # at the second stretch of speech
    they_say(monkeypatch, Me=["The first thing.", "The second thing."])
    first, second = (1.0, 3.0, "Me", 0.5), (35.0, 38.0, "Me", 0.5)
    record(tmp_path / "mic.wav", 50.0, [first, second])
    record(tmp_path / "monitor.wav", 50.0, [])
    settings = Settings(vault_path=tmp_vault, stt_model="gigaam-v4")
    live = LiveTranscriber(settings, "draft", tmp_path / "mic.wav", tmp_path / "monitor.wav")
    live._try_chunk()
    assert _lines(live) == ["[00:00:01] **You:** The first thing."]

    monkeypatch.delenv("FAKE_ENGINE")
    they_say(monkeypatch, Me=["thing.", "The second thing.", "The third thing."])
    record(tmp_path / "mic.wav", 60.0, [first, second, (55.0, 57.0, "Me", 0.5)])
    record(tmp_path / "monitor.wav", 60.0, [])
    live._try_chunk()

    assert _lines(live) == [
        "[00:00:01] **You:** The first thing.",
        "[00:00:35] **You:** The second thing.",
        "[00:00:55] **You:** The third thing.",
    ]


def test_a_piece_is_not_kept_for_another_run(tmp_path, tmp_vault, monkeypatch):
    """Nobody asks for it again, and two hours of pieces pushed out the channels somebody will."""
    they_say(monkeypatch, Me=["Shall we start?"])

    _my_side_of_a_call(tmp_path, tmp_vault)._process_chunk()

    assert list(Path(os.environ["XDG_DATA_HOME"]).rglob("*.json")) == []
