"""Tests for out-of-process transcription."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tapeback._isolated import WorkerFailed, job_settings, transcribe_isolated
from tapeback._worker import (
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_INFO,
    EVENT_SEGMENT,
    EVENT_STATUS,
    emit,
    run_job,
)
from tapeback._worker import main as worker_main


class _FakeProcess:
    """Stands in for the worker: replays canned lines, records how it was stopped."""

    def __init__(self, lines: list[str], returncode: int = 0):
        self.stdin = io.StringIO()
        # A file, as the pipe is: the parent must close it.
        self.stdout = io.StringIO("".join(lines))
        self.returncode = returncode
        self.terminated = False
        self.killed = False
        self._alive = True

    def poll(self):
        return None if self._alive else self.returncode

    def terminate(self):
        self.terminated = True
        self._alive = False

    def kill(self):
        self.killed = True
        self._alive = False

    def wait(self, timeout=None):
        self._alive = False
        return self.returncode


def _line(event: str, **payload) -> str:
    return json.dumps({"type": event, **payload}) + "\n"


def _segment_line(start: float, end: float, text: str) -> str:
    return _line(
        EVENT_SEGMENT,
        data={
            "start": start,
            "end": end,
            "text": text,
            "speaker": None,
            "words": [{"start": start, "end": end, "word": text, "probability": 0.9}],
        },
    )


@pytest.fixture
def spawn(monkeypatch):
    """Replace Popen; returns a setter for the lines the fake worker will emit."""
    holder: dict[str, _FakeProcess] = {}

    def _install(lines: list[str], returncode: int = 0) -> _FakeProcess:
        process = _FakeProcess(lines, returncode)
        holder["process"] = process
        monkeypatch.setattr("tapeback._isolated.subprocess.Popen", lambda *_a, **_k: process)
        return process

    return _install


def test_credentials_never_reach_the_worker(settings):
    """A process that only transcribes audio has no business holding tokens."""
    payload = job_settings(settings)
    assert "hf_token" not in payload
    assert "llm_api_key" not in payload
    assert json.dumps(payload)  # must be JSON-serialisable


def test_segments_and_info_come_back(settings, spawn):
    spawn(
        [
            _line(EVENT_STATUS, message="Whisper: large-v3-turbo on cuda/int8_float16"),
            _line(EVENT_INFO, data={"language": "ru", "duration": 9.0}),
            _segment_line(0.0, 5.0, "первая"),
            _segment_line(5.0, 9.0, "вторая"),
            _line(EVENT_DONE),
        ]
    )
    messages: list[str] = []

    segments, info = transcribe_isolated(
        Path("/fake/audio.wav"), settings, on_status=messages.append
    )

    assert [s.text for s in segments] == ["первая", "вторая"]
    assert segments[0].words is not None
    assert segments[0].words[0].probability == 0.9
    assert info == {"language": "ru", "duration": 9.0, "partial": False}
    assert "cuda/int8_float16" in messages[0]


def test_worker_dying_midway_keeps_what_it_sent(settings, spawn):
    """The whole point: an out-of-memory kills the child, not the run's work.

    Each segment is a complete line, so everything decoded before the crash is
    already in the parent. Losing it would put us back where an in-process OOM left
    us — except the VRAM is at least reclaimed now.
    """
    heading = _line(EVENT_INFO, data={"language": "ru", "duration": 9.0})
    process = spawn([heading, _segment_line(0.0, 5.0, "успел")], returncode=137)
    messages: list[str] = []

    segments, info = transcribe_isolated(
        Path("/fake/audio.wav"), settings, on_status=messages.append
    )

    assert [s.text for s in segments] == ["успел"]
    assert info == {"language": "ru", "duration": 9.0, "partial": True}
    assert messages == [
        "Worker stopped early (transcription worker exited with code 137) — keeping the 1 "
        "segments it produced."
    ]
    assert process.terminated or process.returncode == 137


def test_ctrl_c_keeps_what_the_worker_had_sent_by_then(settings, spawn):
    """It comes while an earlier line is read, and a phrase waits behind that one."""
    heading = _line(EVENT_INFO, data={"language": "ru", "duration": 9.0})
    status = _line(EVENT_STATUS, message="Whisper: tiny on cpu/int8")
    process = spawn([status, heading, _segment_line(0.0, 5.0, "успел")], returncode=130)
    on_status = Mock(side_effect=[KeyboardInterrupt, None])

    segments, info = transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=on_status)

    assert [s.text for s in segments] == ["успел"]
    assert info == {"language": "ru", "duration": 9.0, "partial": True, "interrupted": True}
    assert on_status.call_args.args == ("Interrupted — keeping the 1 segments the worker sent.",)
    assert process.terminated


def test_worker_dying_with_nothing_raises(settings, spawn):
    spawn([], returncode=1)

    with pytest.raises(WorkerFailed):
        transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=lambda _m: None)


def test_worker_error_event_is_reported(settings, spawn):
    spawn([_line("error", message="RuntimeError: CUDA out of memory")], returncode=1)

    with pytest.raises(WorkerFailed, match="CUDA out of memory"):
        transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=lambda _m: None)


@pytest.mark.parametrize("noise", ["loading model...\n", "100\n"])
def test_noise_on_stdout_is_ignored(settings, spawn, noise):
    """Dependencies print to stdout; that must not derail the protocol."""
    spawn(
        [
            noise,
            _line(EVENT_INFO, data={"language": "ru", "duration": 5.0}),
            _segment_line(0.0, 5.0, "речь"),
            _line(EVENT_DONE),
        ]
    )

    segments, info = transcribe_isolated(
        Path("/fake/audio.wav"), settings, on_status=lambda _m: None
    )

    assert [s.text for s in segments] == ["речь"]
    assert info["duration"] == 5.0


def test_worker_is_always_stopped(settings, spawn):
    """Leaving a worker running would defeat the reason it exists."""
    process = spawn(
        [_line(EVENT_INFO, data={"language": "ru", "duration": 1.0}), _line(EVENT_DONE)]
    )

    transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=lambda _m: None)

    assert process.terminated
    # An open pipe outlived every transcription, one descriptor each.
    assert process.stdout.closed


def test_a_card_that_fails_half_way_leaves_every_segment_once(settings, spawn, monkeypatch):
    """The CPU begins from the start, after segments of the card have been sent already."""
    monkeypatch.setattr("tapeback._device.wait_for_clamp_release", lambda *_a, **_k: True)
    monkeypatch.setattr("tapeback._device.get_free_vram_mib", lambda: 4096)

    def decoded(device: str):
        yield SimpleNamespace(start=0.0, end=2.0, text=" The first.", words=None)
        if device == "cuda":
            raise RuntimeError("CUDA failed with error out of memory")
        yield SimpleNamespace(start=2.0, end=4.0, text=" The second.", words=None)

    def load(_model: str, *, device: str, **_options):
        about = SimpleNamespace(language="en", language_probability=0.9, duration=4.0)
        return Mock(transcribe=lambda _audio, **_how: (decoded(device), about))

    sent = io.StringIO()
    asked = settings.model_copy(update={"device": "cuda"})
    with patch("tapeback._whisper.WhisperModel", side_effect=load):
        run_job({"settings": job_settings(asked), "audio_path": "/fake/audio.wav"}, sent)

    lines = sent.getvalue().splitlines(keepends=True)
    events = [json.loads(line) for line in lines]
    assert [event["type"] for event in events if event["type"] != "status"] == [
        *("info", "segment"),
        *("info", "segment", "segment", "done"),
    ]
    warning = (
        "Warning: CUDA runtime error, falling back to CPU: CUDA failed with error out of memory"
    )
    assert warning in [event.get("message") for event in events]
    spawn(lines)
    segments, _info = transcribe_isolated(Path("/fake/audio.wav"), asked, on_status=print)
    assert [s.text for s in segments] == ["The first.", "The second."]


def test_the_reason_told_is_that_of_the_run_that_ended_it(settings, spawn):
    """And not the card's, whose phrases are kept."""
    info = _line(EVENT_INFO, data={"language": "en", "duration": 60.0})
    card = [_segment_line(at, at + 1.0, f"Phrase {at:.0f}.") for at in (0.0, 1.0)]
    spawn([info, *card, info, _line(EVENT_ERROR, message="no memory left")], returncode=1)
    said: list[str] = []

    transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=said.append)

    assert said == ["Worker stopped early (no memory left) — keeping the 2 segments it produced."]


def test_the_cpu_that_breaks_off_sooner_leaves_what_the_card_heard(settings, spawn):
    """Forty minutes on the card, and one on the CPU by the time it is stopped."""
    info = _line(EVENT_INFO, data={"language": "en", "duration": 60.0})
    card = [_segment_line(at, at + 1.0, f"Phrase {at:.0f}.") for at in (0.0, 1.0, 2.0)]
    spawn([info, *card, info, card[0]], returncode=-9)

    segments, heard = transcribe_isolated(Path("/fake/audio.wav"), settings, on_status=print)

    assert [s.text for s in segments] == ["Phrase 0.", "Phrase 1.", "Phrase 2."]
    assert heard == {"language": "en", "duration": 60.0, "partial": True}


def test_emit_writes_one_flushed_line():
    stream = io.StringIO()
    emit(stream, EVENT_STATUS, message="hello")
    assert stream.getvalue() == '{"type": "status", "message": "hello"}\n'


def test_malformed_job_is_reported_as_an_error_event(monkeypatch, capsys):
    """A bad job must come back as a parsable event, not a traceback on stderr."""
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))

    assert worker_main() == 2

    event = json.loads(capsys.readouterr().out.strip())
    assert event["type"] == "error"
    assert "invalid job" in event["message"]
