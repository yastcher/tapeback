"""OpenAI's transcription API on 127.0.0.1: the real SDK talks to it, and never to the vendor."""

import json
import threading
from collections import deque
from contextlib import contextmanager
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

ENDPOINT = "/v1/audio/transcriptions"
TEST_KEY = "sk-synthetic-stt"


@contextmanager
def stt_endpoint(monkeypatch, replies):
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
            encoded = json.dumps(payload if isinstance(payload, dict) else payload()).encode()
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


def reply(text: str, language: str | None = "en") -> tuple[int, dict]:
    return 200, {"text": text, "languages": [{"code": language}] if language else []}
