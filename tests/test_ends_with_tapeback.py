"""A program tapeback has started ends with it, whoever waits for it: the tray quits with the sound
of a long call being prepared, and ffmpeg went on for minutes, writing beside the recording."""

import os
import subprocess
import sys
import time

import pytest

from tapeback._isolated import run_program
from tests.fake_parecord import gone, wait_until

QUITS = """
import threading, time
from pathlib import Path
from tapeback._isolated import run_program
pid = Path("pid")
program = ["sh", "-c", f"echo $$ > {pid}; exec sleep 60"]
threading.Thread(target=run_program, args=(program,), daemon=True).start()
while not pid.exists() or not pid.read_text().strip():
    time.sleep(0.01)
"""


def test_a_program_at_work_ends_when_the_tray_quits(tmp_path):
    subprocess.run([sys.executable, "-c", QUITS], cwd=tmp_path, check=True, timeout=30)

    assert wait_until(lambda: gone(int((tmp_path / "pid").read_text())))


def test_it_reads_nothing_of_what_is_typed_and_no_ctrl_c_reaches_it(tmp_path):
    """In a session of its own, with an empty input."""
    done = run_program(["sh", "-c", "cat; ps -o sid= -p $$"])

    assert done.returncode == 0
    assert int(done.stdout) != os.getsid(0)


def test_one_that_takes_too_long_is_ended():
    began = time.monotonic()

    with pytest.raises(subprocess.TimeoutExpired):
        run_program(["sleep", "30"], timeout=0.2)

    assert time.monotonic() - began < 10


def test_what_it_says_comes_back():
    done = run_program(["sh", "-c", "echo out; echo err >&2; exit 3"])

    assert (done.returncode, done.stdout, done.stderr) == (3, b"out\n", b"err\n")
