"""Regression: a worker process imported from the directory tapeback was started in.

`python -m` puts the current directory first on the import path, so a json.py lying in
Downloads ran as the user when a recording there was transcribed.
"""

import json
import subprocess

from tapeback._isolated import worker_command


def test_a_worker_does_not_import_from_the_current_directory(tmp_path):
    (tmp_path / "json.py").write_text("raise SystemExit('a stranger wrote this')")

    worker = subprocess.run(
        worker_command("tapeback._worker"),
        cwd=tmp_path,
        input="not a job",
        capture_output=True,
        text=True,
    )

    assert "a stranger wrote this" not in worker.stderr
    assert json.loads(worker.stdout)["message"].startswith("invalid job")
