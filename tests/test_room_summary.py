"""Room labels and user-supplied privacy terms at the actual summary request boundary."""

import json

import pytest

from tapeback.cli import cli
from tapeback.settings import Settings
from tapeback.summarizer import maybe_summarize

_HEADER = "---\nlanguage: en\n"
_ROOM_FIELD = "room_speakers: true\n"
_BODY = (
    "# Meeting 2026-12-21 10:30\n\n"
    "[00:00:00] **Room 1:** Let's book the room for Friday.\n\n"
    "[00:00:03] **Room:** I'll send the minutes.\n"
)
_ALIAS = "RecorderAlias"
_PRIVATE_TERM = "Project Cedar"


def _endpoint(monkeypatch, endpoint):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "test-model")
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")


def _messages(raw):
    system, text = json.loads(raw)["messages"]
    return system["content"], text["content"]


@pytest.mark.parametrize("route", ["cli", "automatic"])
def test_room_labels_are_not_automatically_masked(
    route, runner, tmp_path, monkeypatch, llm_endpoint
):
    _endpoint(monkeypatch, llm_endpoint)
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", _ALIAS)
    note = tmp_path / "meeting.md"
    note.write_text(_HEADER + _ROOM_FIELD + "---\n\n" + _BODY)
    if route == "cli":
        preview = runner.invoke(cli, ["summarize", str(note), "--show-masked"])
        assert preview.exit_code == 0, preview.output
        assert preview.stdout == _BODY + "\n"
        assert not llm_endpoint.requests
        sent = runner.invoke(cli, ["summarize", str(note)])
        assert sent.exit_code == 0, sent.output
    else:
        maybe_summarize(note, Settings())
    [request] = llm_endpoint.requests
    prompt, transcript = _messages(request.body)
    assert transcript == _BODY
    assert '"Room 1" and "Room 2"' in prompt
    assert "do not guess" in prompt
    assert (
        "speech with no matched speaker. Labels on the system-audio side still refer "
        "to remote speakers."
    ) in prompt
    assert '"assignee": "exact speaker label from transcript or \'Unknown\'"' in prompt
    assert 'assignee, use "Unknown".' in prompt
    assert "is the person who recorded the meeting" not in prompt
    assert _ALIAS.encode() not in request.body
    assert b"room_speakers" not in request.body
    assert "## Summary" in note.read_text()


def test_a_legacy_room_named_profile_is_still_masked(runner, tmp_path, monkeypatch, llm_endpoint):
    _endpoint(monkeypatch, llm_endpoint)
    note = tmp_path / "meeting.md"
    note.write_text(
        _HEADER + "---\n\n# Meeting 2026-12-21 10:30\n\n"
        "[00:00:00] **Room 1:** I will check it.\n"
        "[00:00:03] **Other:** Ask Room 1 next time. room_speakers: true\n"
    )
    sent = runner.invoke(cli, ["summarize", str(note)])
    assert sent.exit_code == 0, sent.output
    [request] = llm_endpoint.requests
    assert b"Room 1" not in request.body
    prompt, transcript = _messages(request.body)
    assert '"You" is the person who recorded the meeting' in prompt
    assert "**[TERM_1]:** I will check it." in transcript
    assert "Ask [TERM_1] next time." in transcript


@pytest.mark.parametrize("explicit", [False, True])
def test_configured_names_and_explicit_terms_survive_the_room_exemption(
    explicit, runner, tmp_path, monkeypatch, llm_endpoint
):
    _endpoint(monkeypatch, llm_endpoint)
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Room 2")
    monkeypatch.setenv(
        "TAPEBACK_MASK_TERMS", f"{_PRIVATE_TERM},Room 1" if explicit else _PRIVATE_TERM
    )
    note = tmp_path / "meeting.md"
    note.write_text(
        _HEADER
        + _ROOM_FIELD
        + "---\n\n"
        + _BODY.replace("for Friday.", f"for {_PRIVATE_TERM}. Ask Room 2.")
    )
    preview = runner.invoke(cli, ["summarize", str(note), "--show-masked"])
    assert preview.exit_code == 0, preview.output
    assert not llm_endpoint.requests
    sent = runner.invoke(cli, ["summarize", str(note)])
    assert sent.exit_code == 0, sent.output
    [request] = llm_endpoint.requests
    assert b"Room 2" not in request.body
    assert _PRIVATE_TERM.encode() not in request.body
    assert (b"Room 1" not in request.body) == explicit
    _, transcript = _messages(request.body)
    assert preview.stdout == transcript + "\n"
    assert "book the room" in transcript


def test_room_retry_keeps_anonymous_assignee_unknown(
    runner, tmp_path, monkeypatch, fake_llama_server
):
    note = tmp_path / "meeting.md"
    note.write_text(_HEADER + _ROOM_FIELD + "---\n\n" + _BODY)
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "local")
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_SERVER", str(fake_llama_server.binary))
    monkeypatch.setenv("TAPEBACK_LLM_LOCAL_MODEL", str(fake_llama_server.model))
    monkeypatch.setenv("TAPEBACK_MASK_PII", "true")
    monkeypatch.setenv("TAPEBACK_MASK_TERMS", "room")
    monkeypatch.setenv(
        "FAKE_LLAMA_REPLIES",
        'invalid\x1e{"brief":"Actions.","action_items":['
        '{"assignee":"[TERM_1]","action":"Send the minutes."},'
        '{"assignee":"[TERM_1] 1","action":"Book the room."}]}',
    )
    result = runner.invoke(cli, ["summarize", str(note)])
    assert result.exit_code == 0, result.output
    first, retry = fake_llama_server.requests()
    for request in (first, retry):
        system, user = _messages(request["body"])
        assert '"[TERM_1]" is speech with no matched speaker' in system
        assert '"Unknown"' in system
        assert "room" not in user.casefold()
        assert "room_speakers" not in request["body"]
    assert "**Unknown:** Send the minutes." in note.read_text()
    assert "**Room 1:** Book the room." in note.read_text()


def test_room_template_preview_matches_the_masked_instructions_sent(
    runner, tmp_path, monkeypatch, llm_endpoint
):
    _endpoint(monkeypatch, llm_endpoint)
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", _ALIAS)
    monkeypatch.setenv("TAPEBACK_MASK_TERMS", "Unknown")
    note = tmp_path / "meeting.md"
    note.write_text(_HEADER + _ROOM_FIELD + "---\n\n" + _BODY)
    instructions = tmp_path / "brief.txt"
    instructions.write_text("List actions assigned to Unknown.")
    command = ["summarize", str(note), "--template-file", str(instructions)]

    preview = runner.invoke(cli, [*command, "--show-masked"])

    assert preview.exit_code == 0, preview.output
    assert (
        preview.stdout
        == _BODY + "\nCustom template instructions:\nList actions assigned to [TERM_1].\n"
    )
    assert preview.stderr == "Masked: TERM 1\n"
    assert not llm_endpoint.requests

    result = runner.invoke(cli, command)
    assert result.exit_code == 0, result.output
    [request] = llm_endpoint.requests
    prompt, transcript = _messages(request.body)
    assert transcript == _BODY
    assert "List actions assigned to [TERM_1]." in prompt.splitlines()
    assert b"Unknown" not in request.body
