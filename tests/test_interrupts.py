"""What ends a command before its time (ADR-022). Scenarios:
docs/spec/2027-01-02-what-a-stop-leaves.md."""

import os
import signal
import subprocess
import sys

import pytest

from tapeback._interrupts import ends_cleanly
from tapeback._isolated import WorkerFailed, Workers
from tests.fake_parecord import gone


@pytest.fixture(params=[signal.SIGHUP, signal.SIGTERM])
def signum(request):
    before = signal.getsignal(request.param)
    yield request.param
    signal.signal(request.param, before)


def test_what_a_command_was_told_to_ignore_it_ignores(signum):
    """`nohup tapeback process call.wav &`, and the terminal is closed."""
    signal.signal(signum, signal.SIG_IGN)

    with ends_cleanly():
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
