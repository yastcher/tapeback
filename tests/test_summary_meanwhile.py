"""A summary takes a minute in a cloud and up to half an hour on this machine, and the note is open
in front of somebody: what they do to it meanwhile stays done."""

import resource
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from tapeback.cli import cli
from tests.calls import MINE, SESSION, said
from tests.fake_engine.tones import record
from tests.fixtures import SAMPLE_MD, mock_whisper_by_channel

BRIEF = "Discussed the project plan and assigned tasks."


@pytest.fixture(autouse=True)
def _summaries_from_the_endpoint(vault_env, llm_endpoint, monkeypatch):
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "qwen")


@pytest.fixture
def note(vault_env) -> Path:
    path = vault_env / "meetings" / "call.md"
    path.parent.mkdir()
    path.write_text(SAMPLE_MD)
    return path


def while_it_is_written(llm_endpoint, action: Callable[[], object]) -> None:
    class Requests(list):
        def append(self, request) -> None:
            super().append(request)
            action()

    llm_endpoint.requests = Requests()


def edit(note: Path, old: str, new: str) -> None:
    assert old in note.read_text()
    note.write_text(note.read_text().replace(old, new))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("# Meeting", "Ask Boris for the contract.\n\n# Meeting"),
        ("Hi, let's discuss the plan.", "Hi, let's discuss the budget."),
        ("the plan.\n", "the plan.\n\nAsk Boris for the contract.\n"),
    ],
    ids=["above the transcript", "in it", "below it"],
)
def test_what_is_written_into_the_note_stays(runner, note, llm_endpoint, old, new):
    while_it_is_written(llm_endpoint, lambda: edit(note, old, new))

    result = runner.invoke(cli, ["summarize", str(note)])

    assert result.exit_code == 0, result.output
    assert new in note.read_text()
    assert BRIEF in note.read_text()


def test_a_new_summary_takes_the_place_of_the_old_one_alone(runner, note):
    runner.invoke(cli, ["summarize", str(note)])
    edit(note, "## Summary", "With Ann and Boris.\n\n## Summary")
    edit(note, "# Meeting", "Ask Boris for the contract.\n\n# Meeting")
    edit(note, BRIEF, "An old brief.")
    once = note.read_text()

    result = runner.invoke(cli, ["summarize", str(note)])

    assert result.exit_code == 0, result.output
    assert note.read_text() == once.replace("An old brief.", BRIEF)


def test_a_note_moved_by_then_is_not_made_anew(runner, note, llm_endpoint):
    while_it_is_written(llm_endpoint, lambda: note.rename(note.with_name("Plans.md")))

    result = runner.invoke(cli, ["summarize", str(note)])

    assert result.exit_code == 1
    assert result.output.endswith(
        f"Error: Summarization failed: {note} is not there any more. To add a summary, run "
        "`tapeback summarize` on the note where it is now.\n"
    )
    assert [path.name for path in note.parent.iterdir()] == ["Plans.md"]


def test_a_full_disk_leaves_the_note_as_it_was(runner, note, llm_endpoint):
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    fills = lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (200, limits[1]))  # noqa: E731
    while_it_is_written(llm_endpoint, fills)
    try:
        result = runner.invoke(cli, ["summarize", str(note)])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)

    assert result.exit_code == 1
    assert "Summarization failed: [Errno 27] File too large" in result.output
    assert note.read_text() == SAMPLE_MD
    assert [path.name for path in note.parent.iterdir()] == ["call.md"]


@pytest.mark.usefixtures("cpu_only")
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_so_it_is_with_the_summary_a_recording_gets_by_itself(
    runner, vault_env, tmp_path, llm_endpoint, monkeypatch
):
    note = vault_env / "meetings" / f"{SESSION}.md"
    while_it_is_written(llm_endpoint, lambda: note.rename(note.with_name("Plans.md")))
    model = mock_whisper_by_channel([MINE], [said((2.0, 4.0, "On Friday."))])
    monkeypatch.setattr("tapeback._whisper.WhisperModel", lambda *_args, **_options: model)
    audio = record(tmp_path / "call.wav", 4.5, [(0.0, 2.0, "Me", 0.5)], [(2.0, 4.0, "Ann", 0.5)])

    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION, "--no-diarize"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert (
        f"Warning: Summarization failed: {note} is not there any more. To add a summary, run "
        "`tapeback summarize` on the note where it is now."
    ) in result.output
    assert [path.name for path in note.parent.iterdir()] == ["Plans.md"]
