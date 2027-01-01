"""Regression: pyannote told its authors how long every recording was.

pyannote.audio 4 posts statistics of its use to otel.pyannote.ai unless it is told not to: the
length of each recording, how many speakers were asked for, the pipeline's name, a session number.
"""

import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.fixtures import REPO_ROOT, create_mono_wav, requires_pyannote

# The real package with its real exporter, in a process of its own: it makes up its mind once, when
# it is imported. Only the pipeline's models are made up.
_A_CALL_IS_DIARIZED = """
import sys
from pathlib import Path
from tapeback._pyannote import Diarizer
from tapeback.settings import Settings
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment

class OneSpeaker(Pipeline):
    def apply(self, file, **_options):
        turns = Annotation()
        turns[Segment(0, 3)] = "SPEAKER_00"
        return turns

Pipeline.from_pretrained = lambda *_args, **_options: OneSpeaker()
settings = Settings(_env_file=None, hf_token="hf_fake", device="cpu")
print(len(Diarizer(settings).diarize(Path(sys.argv[1])).segments), "turn")
"""


@pytest.fixture
def proxy():
    """An HTTP proxy that lets nothing out and remembers who was asked for."""
    asked: list[str] = []

    class Refuses(BaseHTTPRequestHandler):
        def _refuse(self) -> None:
            asked.append(self.path)
            self.send_error(403)

        do_CONNECT = do_GET = do_POST = do_HEAD = _refuse

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Refuses) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}", asked
        server.shutdown()


def _diarize_a_call(tmp_path, proxy_url: str, **variables: str) -> str:
    call = tmp_path / "call.wav"
    create_mono_wav(call, duration=5)
    env = {name: value for name, value in os.environ.items() if "PROXY" not in name.upper()}
    env.pop("PYANNOTE_METRICS_ENABLED", None)
    env |= {"http_proxy": proxy_url, "https_proxy": proxy_url, **variables}
    env["OTEL_EXPORTER_OTLP_TIMEOUT"] = "1"  # refused, it tries again for ten seconds
    done = subprocess.run(
        [sys.executable, "-c", _A_CALL_IS_DIARIZED, str(call)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@requires_pyannote
def test_diarizing_with_pyannote_tells_nobody_about_the_recording(tmp_path, proxy):
    url, asked = proxy

    assert _diarize_a_call(tmp_path, url) == "1 turn\n"

    assert asked == []


@requires_pyannote
def test_whoever_wants_to_send_the_statistics_still_can(tmp_path, proxy):
    url, asked = proxy

    assert _diarize_a_call(tmp_path, url, PYANNOTE_METRICS_ENABLED="true") == "1 turn\n"

    assert set(asked) == {"otel.pyannote.ai:443"}
