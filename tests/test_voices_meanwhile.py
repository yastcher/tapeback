"""`tapeback voices learn` diarizes a recording for minutes, and the notes and the profiles are
worked on meanwhile. The calls go through the CLI as in tests/test_nemotron_voices.py."""

import shutil
from pathlib import Path
from threading import Thread

import pytest

from tapeback.cli import cli
from tapeback.models import VoiceProfile, VoiceSample
from tapeback.voice_profiles import load_profiles, profiles_to_change, save_profiles
from tests.calls import LONG_CALL, MINE, SESSION, know_ann, lines, process, two_long_speeches
from tests.fake_engine import FakeVoiceModel

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
NAMED = [
    "[00:00:00] **You:** Shall we start?",
    "[00:00:02] **Boris:** I will start with the numbers.",
    "[00:00:20] **Speaker 2:** And I with the plan.",
]


@pytest.fixture
def note(runner, vault_env, nemotron, tmp_path) -> Path:
    """Of a call with Boris, then Ann, whom nobody has named yet."""
    process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)
    return vault_env / "meetings" / f"{SESSION}.md"


def learn(runner, note: Path, *renames: str):
    result = runner.invoke(cli, ["voices", "learn", str(note), *renames])
    assert not isinstance(result.exception, AssertionError), result.exception
    return result


def meanwhile(monkeypatch, action) -> None:
    """Once, while the voices of the recording are made."""
    left = [action]

    class VoiceModel(FakeVoiceModel):
        def __init__(self, path: str, providers: list[str]) -> None:
            super().__init__(path, providers)
            if left:
                left.pop()()

    monkeypatch.setattr("tapeback._voice.onnxruntime.InferenceSession", VoiceModel)


def test_a_voice_forgotten_meanwhile_stays_forgotten(runner, note, tmp_path, monkeypatch):
    know_ann(tmp_path)
    meanwhile(monkeypatch, lambda: runner.invoke(cli, ["voices", "forget", "Ann"]))

    learned = learn(runner, note, "Speaker 1=Boris")

    assert learned.exit_code == 0, learned.output
    assert [profile.name for profile in load_profiles()] == ["Boris"]


def test_two_notes_learned_at_once_are_both_learned(runner, note, monkeypatch):
    other = note.with_name("2026-12-27_10-30-00.md")
    other.write_text(note.read_text())
    meanwhile(monkeypatch, lambda: learn(runner, other, "Speaker 2=Ann"))

    learned = learn(runner, note, "Speaker 1=Boris")

    assert learned.exit_code == 0, learned.output
    assert [profile.name for profile in load_profiles()] == ["Ann", "Boris"]


def test_two_commands_do_not_change_the_profiles_at_one_time(runner):
    """Boris is learned while Ann is being forgotten: neither command undoes the other."""
    ann, boris = (
        VoiceProfile(name, name, (VoiceSample((1.0, 0.0), SESSION, "SPEAKER_00"),))
        for name in ("Ann", "Boris")
    )
    save_profiles([ann])
    forgetting = Thread(target=runner.invoke, args=(cli, ["voices", "forget", "Ann"]))

    with profiles_to_change() as known:
        forgetting.start()
        forgetting.join(0.5)  # enough to be done, had it not to wait
        save_profiles([*known, boris])
    forgetting.join()

    assert load_profiles() == [boris]


def test_what_is_written_into_the_note_meanwhile_stays(runner, vault_env, note, monkeypatch):
    def write() -> None:
        note.write_text(note.read_text() + "\nCall Boris back.\n")

    meanwhile(monkeypatch, write)

    learned = learn(runner, note, "Speaker 1=Boris")

    assert learned.exit_code == 0, learned.output
    assert lines(vault_env) == NAMED
    assert note.read_text().endswith("\nCall Boris back.\n")


def test_a_note_moved_meanwhile_is_not_made_anew(runner, note, monkeypatch):
    moved = note.with_name("Plans.md")
    meanwhile(monkeypatch, lambda: note.rename(moved))

    learned = learn(runner, note, "Speaker 1=Boris")

    assert learned.exit_code == 1
    assert learned.output.endswith(
        f"Learned Boris's voice.\nError: {note} is not there any more: no name was put into it.\n"
    )
    assert [path.name for path in note.parent.iterdir()] == ["Plans.md"]
    assert [profile.name for profile in load_profiles()] == ["Boris"]


def test_a_note_outside_the_vault_gets_its_names_too(runner, note, tmp_path):
    """The person has named the file: nothing else says where it has to be."""
    outside = tmp_path / "desk" / "note.md"
    outside.parent.mkdir()
    note.rename(outside)

    learned = learn(runner, outside, "Speaker 1=Boris")

    assert learned.exit_code == 0, learned.output
    assert [line for line in outside.read_text().splitlines() if line.startswith("[00:")] == NAMED
