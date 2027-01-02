import importlib.util
import os
import signal
import tempfile
from pathlib import Path

import pytest

# A test run's temporary files, pytest's tmp_path and its subprocesses' mktemp alike, go
# under the repository's tmp/, never /tmp: on some machines /tmp is a small tmpfs with a
# per-user quota, and a full one makes every command fail. TMPDIR is what both read, and
# pytest has made no temporary directory yet when this file loads; gettempdir() caches
# its first answer, so the cache goes too.
_TMP = Path(__file__).resolve().parents[1] / "tmp"
_TMP.mkdir(exist_ok=True)
os.environ["TMPDIR"] = str(_TMP)
tempfile.tempdir = None

# HOME moves under tmp/ before tapeback is imported: a mutant that stops reading XDG falls back to
# it (test_settings_isolation.py). The model cache is pinned first, from the developer's home.
os.environ.setdefault("XDG_CACHE_HOME", str(Path.home() / ".cache"))
_HOME = _TMP / "home"
_HOME.mkdir(exist_ok=True)
os.environ["HOME"] = str(_HOME)

# A shell starts what runs in its background with Ctrl+C ignored, and every process below inherits
# that: a gate begun with `&` failed on the tests that press it.
signal.signal(signal.SIGINT, signal.default_int_handler)

# No test records the developer's microphone, and nor does a thread that outlives a failed one, once
# its own fake `parecord` is off PATH again.
os.environ["PATH"] = f"{Path(__file__).parent / 'no_sound_server'}{os.pathsep}{os.environ['PATH']}"

# mutmut counts which tests reach which function in this process alone, and goes by a copy of this
# word when it is gone. A tapeback started in another directory took it for its own and, with no
# configuration of mutmut's there, ended.
if os.environ.get("MUTANT_UNDER_TEST") == "stats":
    del os.environ["MUTANT_UNDER_TEST"]

pytest_plugins = [
    "tests.fixtures",
    "tests.kept_recordings",
]


def _pyannote_available() -> bool:
    """Whether pyannote is installed, asked without importing it: the import loads
    torch, about 760 MB in every pytest process, wanted or not."""
    try:
        return importlib.util.find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:  # no `pyannote` package at all
        return False


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the tests marked `pyannote` where pyannote is not installed."""
    if _pyannote_available():
        return
    skip = pytest.mark.skip(reason="pyannote-audio not installed (install tapeback[diarize])")
    for item in items:
        if item.get_closest_marker("pyannote"):
            item.add_marker(skip)
