"""The OpenAI STT migration through FFmpeg, the real SDK, and a loopback server."""

import json
import shutil
import threading
from collections import deque
from contextlib import contextmanager
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from openai import AuthenticationError, NotFoundError

from tapeback import const
from tapeback._stt_openai import OpenAITranscriber
from tapeback.cli import cli
from tapeback.settings import Settings
from tests.fixtures import create_mono_wav, mock_whisper_by_channel

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")

SYNTHETIC_STEREO = Path(__file__).resolve().parents[1] / "smoke" / "speech.wav"
ENDPOINT = "/v1/audio/transcriptions"
PRIVATE_DETAIL = "do not print this synthetic vendor error"
TEST_KEY = "sk-synthetic-stt"


@contextmanager
def _openai_stt_endpoint(monkeypatch, replies):
    """Collect the multipart fields actually sent by the SDK, never call a vendor."""
    calls: list[tuple[str, dict[str, list[bytes]]]] = []
    pending = deque(replies)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            mime = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + raw
            message = BytesParser(policy=policy.default).parsebytes(mime)
            assert isinstance(message, EmailMessage)
            fields: dict[str, list[bytes]] = {}
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                value = part.get_payload(decode=True)
                if isinstance(name, str) and isinstance(value, bytes):
                    fields.setdefault(name, []).append(value)
            calls.append((self.path, fields))

            status, payload = pending.popleft() if pending else (400, {"error": "unexpected call"})
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("TAPEBACK_STT_BACKEND", "openai")
        monkeypatch.setenv("TAPEBACK_STT_API_KEY", TEST_KEY)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.delenv("ALL_PROXY", raising=False)
        monkeypatch.delenv("all_proxy", raising=False)

        real_send = httpx.HTTPTransport.handle_request

        def send_here(transport, request):
            assert (request.url.host, request.url.port) == ("127.0.0.1", server.server_port)
            return real_send(transport, request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send_here)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield calls
        finally:
            server.shutdown()
            thread.join()


def _reply(text: str, language: str | None = "en") -> tuple[int, dict]:
    return 200, {"text": text, "languages": [{"code": language}] if language else []}


def _error(status: int, code: str) -> tuple[int, dict]:
    return status, {"error": {"code": code, "message": PRIVATE_DETAIL}}


def _process(runner, audio: Path):
    return runner.invoke(cli, ["process", str(audio), "--name", "stt-stand", "--no-summarize"])


def test_opt_in_default_uses_current_file_contract(runner, vault_env, monkeypatch):
    monkeypatch.setenv("TAPEBACK_LANGUAGE", "en")
    monkeypatch.setenv("TAPEBACK_HOTWORDS", "budget, handoff")
    with _openai_stt_endpoint(
        monkeypatch, [_reply("Welcome from the monitor."), _reply("Budget.")]
    ) as calls:
        result = _process(runner, SYNTHETIC_STEREO)

    assert result.exit_code == 0, result.output
    assert [(url, data["model"]) for url, data in calls] == [
        (ENDPOINT, [b"gpt-transcribe"]),
        (ENDPOINT, [b"gpt-transcribe"]),
    ]
    for _url, data in calls:
        assert data["languages[]"] == [b"en"]
        assert data["keywords[]"] == [b"budget", b"handoff"]
        assert data["file"][0]
        assert not ({"language", "response_format", "timestamp_granularities[]"} & data.keys())
    assert "Skipping local diarization" in result.output
    note = (vault_env / "meetings" / "stt-stand.md").read_text()
    assert "[00:00:00] **You:** Budget." in note
    assert "[00:00:00] **Other:** Welcome from the monitor." in note
    assert "**Speaker " not in note


@pytest.mark.parametrize(("detected", "hint"), [(None, None), ("ru", [b"ru"])])
def test_only_detected_languages_are_forwarded_to_microphone(
    runner, vault_env, monkeypatch, detected, hint
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gpt-transcribe")
    with _openai_stt_endpoint(
        monkeypatch, [_reply("Monitor text.", detected), _reply("Mic text.", "ru")]
    ) as calls:
        result = _process(runner, SYNTHETIC_STEREO)

    assert result.exit_code == 0, result.output
    assert [data.get("languages[]") for _url, data in calls] == [None, hint]
    assert "language: ru" in (vault_env / "meetings" / "stt-stand.md").read_text()


def test_unknown_first_chunk_does_not_supply_a_language_hint(vault_env, tmp_path, monkeypatch):
    audio = tmp_path / "two-chunks.wav"
    create_mono_wav(audio, duration=4.0, sample_rate=16000)
    monkeypatch.setattr(const, "OPENAI_GPT_TRANSCRIBE_TARGET_UPLOAD_SECONDS", 2.0)
    with _openai_stt_endpoint(
        monkeypatch, [_reply("First.", None), _reply("Second.", "ru")]
    ) as calls:
        settings = Settings(stt_model="gpt-transcribe")
        segments, info = OpenAITranscriber(settings).transcribe(audio)

    assert [data.get("languages[]") for _url, data in calls] == [None, None]
    assert [(s.start, s.end, s.text, s.words, s.speaker) for s in segments] == [
        (0.0, 2.0, "First.", None, None),
        (2.0, 4.0, "Second.", None, None),
    ]
    assert info["language"] == "ru"


def test_explicit_available_legacy_model_warns_once_across_two_channels(
    runner, vault_env, monkeypatch
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "whisper-1")
    replies = [
        (200, {"text": "Monitor text.", "language": "en", "duration": 7.13}),
        (200, {"text": "Mic text.", "language": "en", "duration": 7.13}),
    ]
    with _openai_stt_endpoint(monkeypatch, replies) as calls:
        result = _process(runner, SYNTHETIC_STEREO)

    assert result.exit_code == 0, result.output
    assert result.output.count("2027-02-26") == 1
    assert [data["model"] for _url, data in calls] == [[b"whisper-1"], [b"whisper-1"]]
    assert [data["timestamp_granularities[]"] for _url, data in calls] == [
        [b"word", b"segment"],
        [b"word", b"segment"],
    ]


@pytest.mark.usefixtures("cpu_only")
def test_vendor_key_without_opt_in_does_not_move_transcription(runner, vault_env, monkeypatch):
    model = mock_whisper_by_channel(
        mic_segments=[(0.5, 3.6, "Review the budget.")],
        monitor_segments=[(4.7, 6.3, "Good morning everyone.")],
    )
    with _openai_stt_endpoint(monkeypatch, []) as calls:
        monkeypatch.delenv("TAPEBACK_STT_BACKEND")
        with patch("tapeback.transcriber.WhisperModel", return_value=model):
            result = _process(runner, SYNTHETIC_STEREO)

    assert result.exit_code == 0, result.output
    assert calls == []
    assert "Whisper: large-v3-turbo" in result.output
    assert (
        " **Other:** Good morning everyone."
        in (vault_env / "meetings" / "stt-stand.md").read_text()
    )


@pytest.mark.parametrize("model", ["whisper-1", "gpt-4o-transcribe-diarize"])
def test_legacy_model_error_explains_migration_without_reupload(
    runner, vault_env, tmp_path, monkeypatch, model
):
    audio = tmp_path / "keep.wav"
    create_mono_wav(audio, duration=2.0, sample_rate=16000)
    monkeypatch.setenv("TAPEBACK_STT_MODEL", model)
    log_dir = tmp_path / "runs"
    monkeypatch.setenv("TAPEBACK_RUN_LOG_DIR", str(log_dir))
    with _openai_stt_endpoint(monkeypatch, [_error(404, "model_not_found")]) as calls:
        result = _process(runner, audio)

    assert result.exit_code == 1
    assert [(url, data["model"]) for url, data in calls] == [(ENDPOINT, [model.encode()])]
    assert result.output.count("2027-02-26") == 1
    assert f"OpenAI STT model '{model}' is unavailable" in result.output
    assert "TAPEBACK_STT_MODEL=gpt-transcribe" in result.output
    assert "TAPEBACK_STT_BACKEND=local" in result.output
    assert PRIVATE_DETAIL not in result.output
    assert list((vault_env / "meetings").glob("*.md")) == []
    assert (
        vault_env / "attachments" / "audio" / "stt-stand.wav"
    ).read_bytes() == audio.read_bytes()
    logs = list(log_dir.glob("*.json"))
    assert len(logs) == 1
    assert PRIVATE_DETAIL not in logs[0].read_text()


@pytest.mark.parametrize(
    ("status", "code", "error"),
    [(401, "invalid_api_key", AuthenticationError), (404, "not_found", NotFoundError)],
)
@pytest.mark.usefixtures("vault_env")
def test_other_permanent_error_is_not_a_model_migration(
    runner, tmp_path, monkeypatch, status, code, error
):
    audio = tmp_path / "unauthorized.wav"
    create_mono_wav(audio, duration=2.0, sample_rate=16000)
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "whisper-1")
    with _openai_stt_endpoint(monkeypatch, [_error(status, code)]) as calls:
        result = _process(runner, audio)

    assert isinstance(result.exception, error)
    assert len(calls) == 1
    assert "is unavailable" not in result.output


def test_model_selection_does_not_reuse_a_legacy_cache(vault_env, tmp_path, monkeypatch):
    audio = tmp_path / "cache.wav"
    create_mono_wav(audio, duration=2.0, sample_rate=16000)
    legacy = (200, {"text": "Legacy text.", "language": "en", "duration": 2.0})
    with _openai_stt_endpoint(monkeypatch, [legacy, _reply("Current text.")]) as calls:
        local_cache = Settings(resume_cache_dir=tmp_path / "resume", stt_model="whisper-1")
        reports: list[str] = []
        pinned = OpenAITranscriber(local_cache)
        old, _ = pinned.transcribe(audio, on_status=reports.append)
        assert pinned.transcribe(audio, on_status=reports.append)[0] == old
        current = Settings(resume_cache_dir=local_cache.resume_cache_dir)
        tx = OpenAITranscriber(current)
        new, _ = tx.transcribe(audio)
        repeat, _ = tx.transcribe(audio)

    assert [data["model"] for _url, data in calls] == [[b"whisper-1"], [b"gpt-transcribe"]]
    assert [s.text for s in old] == ["Legacy text."]
    assert [s.text for s in new] == ["Current text."]
    assert repeat == new
    assert sum("2027-02-26" in line for line in reports) == 1
    assert len(list((tmp_path / "resume").glob("*.json"))) == 2
