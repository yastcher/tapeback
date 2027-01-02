"""What ends a command before its time (ADR-022). Scenarios:
docs/spec/2027-01-02-what-a-stop-leaves.md."""

import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tapeback import _interrupts
from tapeback._interrupts import ends_as_asked, interrupts_held, interrupts_let_in
from tapeback._isolated import WorkerFailed, Workers
from tests.fake_parecord import gone


@pytest.fixture(params=[signal.SIGHUP, signal.SIGTERM])
def signum(request):
    before = signal.getsignal(request.param)
    yield request.param
    signal.signal(request.param, before)


def _ctrl_c() -> None:
    os.kill(os.getpid(), signal.SIGINT)


def test_a_press_within_two_seconds_of_an_answered_one_is_that_one(monkeypatch):
    """Of the answered one, and not of the last: whoever goes on pressing gets through."""
    now = [100.0]
    monkeypatch.setattr(_interrupts, "time", SimpleNamespace(monotonic=lambda: now[0]))
    answered = []

    with ends_as_asked():
        for second in (100.0, 100.1, 101.0, 101.9, 102.0, 103.9, 104.1):
            now[0] = second
            try:
                _ctrl_c()
            except KeyboardInterrupt:
                answered.append(second)

    assert answered == [100.0, 102.0, 104.1]


@pytest.mark.parametrize("answer", [signal.default_int_handler, signal.SIG_DFL])
def test_a_press_waits_for_the_end_of_what_holds_it(answer):
    before = signal.signal(signal.SIGINT, answer)
    done = []
    try:
        with pytest.raises(KeyboardInterrupt), interrupts_held():
            _ctrl_c()
            done.append("the rest")
        assert signal.getsignal(signal.SIGINT) is answer
    finally:
        signal.signal(signal.SIGINT, before)

    assert done == ["the rest"]


@pytest.mark.parametrize("early", [True, False], ids=["before the step", "in it"])
def test_a_step_that_may_end_lets_it_in_once(early):
    done = []

    with interrupts_held():
        if early:
            _ctrl_c()
        with pytest.raises(KeyboardInterrupt), interrupts_let_in():
            done.append("begun")
            _ctrl_c()
            done.append("the rest")
        done.append("what follows")

    assert done == ([] if early else ["begun"]) + ["what follows"]


def test_what_a_command_was_told_to_ignore_it_ignores(signum):
    """`nohup tapeback process call.wav &`, and the terminal is closed."""
    signal.signal(signum, signal.SIG_IGN)

    with ends_as_asked():
        os.kill(os.getpid(), signum)

    assert signal.getsignal(signum) is signal.SIG_IGN


def test_a_model_nobody_waits_for_begins_no_other_process():
    """On the CPU after the card, say, or for the other side of a call."""
    workers = Workers()
    workers.give_up()

    with pytest.raises(WorkerFailed):
        workers.start(["true"])


@pytest.mark.usefixtures("nemotron")  # and a copy of the tree runs its own tapeback
def test_a_process_that_ends_takes_the_models_of_its_threads_along():
    """The tray's Quit, while a note is being made."""
    code = """
import subprocess, threading
from tapeback._isolated import Workers

def transcribe():
    nowhere = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    with Workers().start(["sleep", "60"], **nowhere) as model:
        print(model.pid, flush=True)
        begun.set()

begun = threading.Event()
threading.Thread(target=transcribe, daemon=True).start()
begun.wait()
"""

    ended = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert gone(int(ended.stdout))
