""".claude/hooks/context-alert.sh: when the model is told to save its state before compaction.

The script runs as Claude Code runs it: the event on stdin, the session's transcript on disk.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.fixtures import REPO_ROOT

pytestmark = pytest.mark.skipif(
    not (shutil.which("jq") and shutil.which("tac")), reason="the hook is silent without jq and tac"
)


def _hook(home: Path, tokens: int, *, compacted=False, **event) -> str:
    """What the model is told after a command, at this context size."""
    transcript = home / "session.jsonl"
    usage = {"input_tokens": 2, "cache_read_input_tokens": tokens - 2}
    reply = {"type": "assistant", "message": {"usage": usage}}
    boundary = {"type": "system", "subtype": "compact_boundary"}
    lines = [reply, boundary] if compacted else [reply]
    transcript.write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))
    given = {
        "session_id": "one",
        "transcript_path": str(transcript),
        "hook_event_name": "PostToolUse",
        **event,
    }
    ran = subprocess.run(
        [REPO_ROOT / ".claude/hooks/context-alert.sh"],
        input=json.dumps(given),
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert ran.stderr == ""
    if not ran.stdout:
        return ""
    said = json.loads(ran.stdout)["hookSpecificOutput"]
    assert said["hookEventName"] == given["hook_event_name"]
    return said["additionalContext"]


def test_before_compaction_the_state_is_saved(tmp_path):
    """Once, and again after the context was cleaned."""
    sizes = (949_999, 950_000, 960_000, 54_000, 950_000)

    told = [_hook(tmp_path, tokens) for tokens in sizes]

    assert [text.split(":")[0] for text in told] == [
        "",
        "Context is 95% full",
        "",
        "",
        "Context is 95% full",
    ]
    assert "rewrite the named note tapeback:state-of-work whole" in told[1]


def test_the_first_message_after_a_compaction_finds_the_context_clean(tmp_path):
    """The last answer in the transcript is still the one from before it, with its size."""
    assert _hook(tmp_path, 960_000, compacted=True, hook_event_name="UserPromptSubmit") == ""


def test_a_subagent_is_not_told(tmp_path):
    """It fires the hook with the main session's transcript."""
    assert _hook(tmp_path, 960_000, agent_id="a1") == ""
