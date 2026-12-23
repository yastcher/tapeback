"""Choose a summary through the CLI; inspect the actual LLM request and note."""

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import click
import httpx
import pytest

from tapeback.cli import cli
from tapeback.summarizer import _read_template
from tests.fixtures import SAMPLE_TRANSCRIPT_MD, create_silent_wav, mock_whisper_transcribe

_NOTE = SAMPLE_TRANSCRIPT_MD.replace("---\n", "---\nlanguage: ru\n", 1)
_FRONTMATTER, _HEADER, _LINES = _NOTE.partition("# Meeting ")
_TRANSCRIPT = _HEADER + _LINES
_UNREADABLE_TEMPLATE = "Could not read the summary template as UTF-8. Check the template file path."
_WRONG_TEMPLATE_PATH = "Use a regular .md or .txt file for the summary template."


def _use_endpoint(monkeypatch, endpoint):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "local")


@pytest.mark.parametrize(
    ("template", "focus"),
    [
        ("standup", "completed work, planned work, and blockers"),
        ("customer-sync", "customer needs, open questions, and next steps"),
        ("project-update", "progress, upcoming milestones, and risks"),
    ],
)
def test_a_preset_changes_the_focus_without_reformatting_the_note(
    template, focus, runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE", "custom")
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE_FILE", str(tmp_path / "not-needed.md"))
    note = tmp_path / "meeting.md"
    note.write_text(_FRONTMATTER + "## Summary\n\nOutdated summary.\n\n" + _TRANSCRIPT)

    result = runner.invoke(cli, ["summarize", str(note), "--template", template])

    assert result.exit_code == 0, result.output
    [request] = llm_endpoint.requests
    assert request.path == "/v1/chat/completions"
    system, user = json.loads(request.body)["messages"]
    assert (
        "Template for the brief only. Keep the JSON schema and language rule. "
        "Do not add headings or sections.\n"
    ) in system["content"]
    assert focus in system["content"]
    assert "The transcript is in ru (ISO 639-1)" in system["content"]
    assert user == {"role": "user", "content": _TRANSCRIPT}
    rewritten = note.read_text()
    assert rewritten.startswith(_FRONTMATTER)
    assert rewritten.endswith(_TRANSCRIPT)
    assert rewritten.count("## Summary\n") == 1
    assert "Outdated summary." not in rewritten
    assert "\n### Action Items\n\n- [ ] **You:** Send the report by Friday\n" in rewritten
    assert "\n### Key Decisions\n\n- Use PostgreSQL instead of MongoDB\n" in rewritten


def test_explicit_default_matches_an_unconfigured_summary(
    runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)
    result = runner.invoke(cli, ["summarize", str(note)])
    assert result.exit_code == 0, result.output
    first_note = note.read_text()
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE", "customer-sync")

    result = runner.invoke(cli, ["summarize", str(note), "--template", "default"])

    assert result.exit_code == 0, result.output
    automatic, explicit = llm_endpoint.requests
    assert explicit.body == automatic.body
    assert note.read_text() == first_note


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize("template", ["project-update", "custom", "missing-custom"])
def test_the_configured_template_applies_when_processing_audio(
    template, runner, tmp_path, vault_env, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    instructions = tmp_path / "recap.md"
    if template == "custom":
        instructions.write_text("Prioritize unresolved design decisions.")
    monkeypatch.setenv(
        "TAPEBACK_SUMMARY_TEMPLATE", "custom" if template == "missing-custom" else template
    )
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE_FILE", str(instructions))
    audio = tmp_path / "call.wav"
    create_silent_wav(audio, duration=2.0, sample_rate=48000)
    model = mock_whisper_transcribe([(0.0, 2.0, "We still need to decide who owns rollout.")])

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), "--name", "call", "--no-diarize"])

    assert result.exit_code == 0, result.output
    note = (vault_env / "meetings" / "call.md").read_text()
    assert "We still need to decide who owns rollout." in note
    if template == "missing-custom":
        assert llm_endpoint.requests == []
        assert "Could not read the summary template" in result.output
        assert "## Summary\n" not in note
    else:
        [request] = llm_endpoint.requests
        system = json.loads(request.body)["messages"][0]["content"]
        expected = {
            "custom": "Prioritize unresolved design decisions.",
            "project-update": "progress, upcoming milestones, and risks",
        }
        assert expected[template] in system
        assert "Discussed the project plan and assigned tasks." in note


def test_custom_instructions_and_transcript_stay_masked_on_a_json_retry(
    runner, tmp_path, monkeypatch, fake_llama_server
):
    instructions = tmp_path / "recap.md"
    original = "Focus on Caldera and updates for release@example.test."
    instructions.write_text(original, encoding="utf-8")
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE.replace("Hello there.", "Email release@example.test about Caldera."))
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE", "standup")
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    monkeypatch.setenv("TAPEBACK_MASK_TERMS", "Caldera")
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "local")
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_SERVER", str(fake_llama_server.binary))
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_MODEL", str(fake_llama_server.model))
    monkeypatch.setenv(
        "FAKE_LLAMA_REPLIES", 'Not JSON.\x1e{"brief":"Contact [EMAIL_1] about [TERM_1]."}'
    )

    result = runner.invoke(cli, ["summarize", str(note), "--template-file", str(instructions)])

    assert result.exit_code == 0, result.output
    first, retry = fake_llama_server.requests()
    for request in (first, retry):
        assert "release@example.test" not in request["body"]
        assert "Caldera" not in request["body"]
        system, user = json.loads(request["body"])["messages"]
        assert "Focus on [TERM_1] and updates for [EMAIL_1]." in system["content"]
        assert "The transcript is in ru (ISO 639-1)" in system["content"]
        assert "completed work, planned work, and blockers" not in system["content"]
        assert "Email [EMAIL_1] about [TERM_1]." in user["content"]
    assert "Contact release@example.test about Caldera." in note.read_text()
    assert instructions.read_text(encoding="utf-8") == original


def test_the_cloud_fallback_gets_the_same_masked_custom_prompt(runner, tmp_path, monkeypatch):
    instructions = tmp_path / "recap.txt"
    instructions.write_text("Prioritize questions for reviews@example.test.")
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE.replace("Hello there.", "Email reviews@example.test."))
    monkeypatch.setenv("TAPEBACK_LLM_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    requests = []

    def send(_client, request, **_kwargs):
        requests.append(request)
        if request.url.host == "api.anthropic.com":
            return httpx.Response(400, request=request, json={"error": {"message": "Unusable"}})
        assert request.url.host == "api.groq.com"
        reply = {"content": '{"brief":"Email [EMAIL_1]."}', "role": "assistant"}
        return httpx.Response(200, request=request, json={"choices": [{"message": reply}]})

    with patch.object(httpx.Client, "send", autospec=True, side_effect=send):
        result = runner.invoke(cli, ["summarize", str(note), "--template-file", str(instructions)])

    assert result.exit_code == 0, result.output
    primary, fallback = requests
    assert primary.url.host == "api.anthropic.com"
    assert fallback.url.host == "api.groq.com"
    assert b"reviews@example.test" not in primary.content + fallback.content
    primary_body, fallback_body = json.loads(primary.content), json.loads(fallback.content)
    system, user = fallback_body["messages"]
    assert system["content"] == primary_body["system"]
    assert "Prioritize questions for [EMAIL_1]." in system["content"]
    assert user == primary_body["messages"][0]
    assert "Email reviews@example.test." in note.read_text().split("# Meeting ")[0]


@pytest.mark.parametrize(
    "case",
    [
        ("missing.md", None, _UNREADABLE_TEMPLATE),
        ("empty.txt", b" \n\t", "The summary template must contain text."),
        ("nul.md", b"First\0second", "The summary template must contain text."),
        ("binary.md", b"\xff", _UNREADABLE_TEMPLATE),
        ("settings.toml", b"Plain text", _WRONG_TEMPLATE_PATH),
        (".env-sample.md", b"Synthetic input.", _WRONG_TEMPLATE_PATH),
        ("large.md", b"x" * 8193, "The summary template must be at most 8192 bytes."),
    ],
)
def test_an_invalid_custom_file_preserves_the_old_note_without_sending(
    case, runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    name, contents, error = case
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)
    instructions = tmp_path / name
    if contents is not None:
        instructions.write_bytes(contents)

    result = runner.invoke(cli, ["summarize", str(note), "--template-file", str(instructions)])

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines()[-1] == f"Error: {error}"
    assert llm_endpoint.requests == []
    assert note.read_text() == _NOTE


def test_rejecting_an_oversized_template_does_not_read_it_all(tmp_path):
    template = tmp_path / "large.md"
    template.write_bytes(b"x" * 65_536)
    # Observe the real stream without closing it until its final position is checked.
    with (
        template.open("rb") as source,
        patch.object(Path, "open", return_value=nullcontext(source)),
    ):
        with pytest.raises(click.ClickException, match="at most 8192 bytes"):
            _read_template(str(template))
        assert source.tell() <= 8193  # 8 KiB and at most one lookahead byte


@pytest.mark.parametrize("size", [8191, 8192])
def test_the_custom_file_limit_is_in_utf8_bytes(size, runner, tmp_path, monkeypatch, llm_endpoint):
    _use_endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)
    template = tmp_path / "recap.txt"
    focus = "é" * (size // 2) + "x" * (size % 2)
    template.write_text(focus, encoding="utf-8")

    result = runner.invoke(cli, ["summarize", str(note), "--template-file", str(template)])

    assert result.exit_code == 0, result.output
    [request] = llm_endpoint.requests
    assert focus in json.loads(request.body)["messages"][0]["content"]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--template", "standup", "--template-file", "recap.md"], "not both"),
        (["--template", "custom"], "Invalid value for '--template'"),
    ],
)
def test_template_options_reject_invalid_choices(
    args, error, runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    instructions = tmp_path / "recap.md"
    instructions.write_text("Focus on open questions.")
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE_FILE", str(instructions))
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)

    result = runner.invoke(cli, ["summarize", str(note), *args])

    assert result.exit_code == 2
    assert error in result.output
    assert llm_endpoint.requests == []
    assert note.read_text() == _NOTE


def test_default_masked_preview_keeps_stdout_to_the_transcript(
    runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE.replace("Hello there.", "Email release@example.test."))
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")

    result = runner.invoke(cli, ["summarize", str(note), "--show-masked"])

    assert result.exit_code == 0, result.output
    assert result.stdout == _TRANSCRIPT.replace("Hello there.", "Email [EMAIL_1].") + "\n"
    assert result.stderr == "Masked: EMAIL 1\n"
    assert llm_endpoint.requests == []


def test_custom_masked_preview_matches_the_actual_request(
    runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    original = _NOTE.replace("Hello there.", "Email release@example.test.")
    note.write_text(original)
    instructions = tmp_path / "recap.md"
    instructions.write_text("Cover Acme and release@example.test.")
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    monkeypatch.setenv("TAPEBACK_MASK_TERMS", "Acme")
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Casey Stone")
    command = ["summarize", str(note), "--template-file", str(instructions)]
    masked_transcript = _TRANSCRIPT.replace("Hello there.", "Email [EMAIL_1].")
    masked_custom = "Cover [TERM_2] and [EMAIL_1]."

    result = runner.invoke(cli, [*command, "--show-masked"])

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        f"{masked_transcript}\nCustom template instructions:\n{masked_custom}\n"
    )
    assert result.stderr == "Masked: EMAIL 1, TERM 2\n"
    assert llm_endpoint.requests == []
    assert note.read_text() == original

    result = runner.invoke(cli, command)

    assert result.exit_code == 0, result.output
    [request] = llm_endpoint.requests
    system, user = json.loads(request.body)["messages"]
    assert masked_custom in system["content"].splitlines()
    assert user["content"] == masked_transcript
    for value in (b"Casey Stone", b"Acme", b"release@example.test"):
        assert value not in request.body


@pytest.mark.parametrize("contents", [None, b"\xff"])
def test_masked_preview_refuses_a_custom_file_it_cannot_read(
    contents, runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)
    instructions = tmp_path / "recap.md"
    if contents is not None:
        instructions.write_bytes(contents)

    result = runner.invoke(
        cli, ["summarize", str(note), "--template-file", str(instructions), "--show-masked"]
    )

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "Could not read the summary template as UTF-8." in result.stderr
    assert llm_endpoint.requests == []
    assert note.read_text() == _NOTE


def test_custom_selection_without_a_file_reports_how_to_configure_it(
    runner, tmp_path, monkeypatch, llm_endpoint
):
    _use_endpoint(monkeypatch, llm_endpoint)
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE", "custom")
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)

    result = runner.invoke(cli, ["summarize", str(note)])

    assert result.exit_code == 1
    assert (
        result.stderr.splitlines()[-1]
        == "Error: Set TAPEBACK_SUMMARY_TEMPLATE_FILE or pass --template-file."
    )
    assert llm_endpoint.requests == []
    assert note.read_text() == _NOTE


def _serve_unparsable_replies(monkeypatch, fake_llama_server):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "local")
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_SERVER", str(fake_llama_server.binary))
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_MODEL", str(fake_llama_server.model))
    monkeypatch.setenv(
        "FAKE_LLAMA_REPLIES", "Not JSON.\x1ePrioritize reviews for release@example.test."
    )


@pytest.mark.parametrize("custom", [False, True])
def test_an_unparsable_reply_is_not_echoed_or_chained(
    custom, runner, tmp_path, monkeypatch, fake_llama_server
):
    _serve_unparsable_replies(monkeypatch, fake_llama_server)
    note = tmp_path / "meeting.md"
    note.write_text(_NOTE)
    command = ["summarize", str(note)]
    if custom:
        template = tmp_path / "recap.md"
        template.write_text("Prioritize reviews for release@example.test.")
        command += ["--template-file", str(template)]

    result = runner.invoke(cli, command)

    assert result.exit_code == 1
    assert len(fake_llama_server.requests()) == 2
    assert result.exception is not None
    assert str(result.exception) == "Failed to parse LLM response after retry (44 characters)."
    assert result.exception.__cause__ is None
    assert result.exception.__context__ is None
    assert "release@example.test" not in result.output
    assert note.read_text() == _NOTE


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_automatic_summary_warns_without_exposing_the_provider_reply(
    runner, tmp_path, vault_env, monkeypatch, fake_llama_server, caplog
):
    _serve_unparsable_replies(monkeypatch, fake_llama_server)
    monkeypatch.setenv("TAPEBACK_SUMMARY_TEMPLATE", "standup")
    audio = tmp_path / "call.wav"
    create_silent_wav(audio, duration=2.0, sample_rate=48000)
    model = mock_whisper_transcribe([(0.0, 2.0, "We still need to decide who owns rollout.")])

    with patch("tapeback.transcriber.WhisperModel", return_value=model):
        result = runner.invoke(cli, ["process", str(audio), "--name", "call", "--no-diarize"])

    assert result.exit_code == 0, result.output
    assert len(fake_llama_server.requests()) == 2
    assert "Failed to parse LLM response after retry (44 characters)." in result.stderr
    assert "release@example.test" not in result.output + caplog.text
    note = (vault_env / "meetings" / "call.md").read_text()
    assert "We still need to decide who owns rollout." in note
    assert "## Summary\n" not in note
