"""Regression: a run that failed between the two left one of them in the vault.

Without the note the sound was copied there anew with every try, and with it, when whoever read the
output had gone, the sound went and the note stayed.
"""

import errno
import os
from pathlib import Path

import pytest

from tapeback import vault
from tapeback._note import save_note
from tapeback.models import Segment
from tapeback.settings import Settings
from tests.fixtures import create_silent_wav

SAID = ([Segment(1.0, 2.0, "Hello.", speaker="You")], {"duration": 3.0, "language": "en"})


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(vault_path=tmp_path / "vault")


def _in_the_vault(settings: Settings) -> list[str]:
    return sorted(path.name for path in settings.vault_path.rglob("*") if path.is_file())


def _no_room(*_args) -> Path:
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), "call.md")


def test_whoever_reads_the_output_may_go_away(settings, tmp_path):
    """`tapeback process call.wav | grep -m1 saved`"""
    (tmp_path / "call.wav").write_bytes(b"sound")

    def gone(_line: str) -> None:
        raise BrokenPipeError

    with pytest.raises(BrokenPipeError):
        save_note("call", tmp_path / "call.wav", SAID, settings, gone)

    assert _in_the_vault(settings) == ["call.md", "call.wav"]


def test_a_recording_made_anew_is_not_lost_with_its_note(settings, monkeypatch):
    """It lies in the vault, and there is no other."""
    recording = settings.vault_path / settings.attachments_dir / "call.wav"
    recording.parent.mkdir(parents=True)
    recording.write_bytes(b"the only one")
    monkeypatch.setattr("tapeback._note.save_markdown_to_vault", _no_room)

    with pytest.raises(OSError, match="No space left"):
        save_note("call", recording, SAID, settings, print)

    assert recording.read_bytes() == b"the only one"


def test_a_full_vault_is_one_line(runner, vault_env, tmp_path, monkeypatch):
    """A page of traceback said that it was the disk, and not which."""
    create_silent_wav(tmp_path / "call.wav", duration=2.0)
    monkeypatch.setattr(
        "tapeback.pipeline._transcribe_file", lambda *_args, **_options: SAID, raising=False
    )
    written = Path.write_text

    def full(path: Path, *args, **options) -> int:
        if path.is_relative_to(vault_env):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return written(path, *args, **options)

    monkeypatch.setattr(Path, "write_text", full)
    with pytest.raises(OSError, match="No space left") as refused:
        vault.save_markdown_to_vault("# Meeting", Settings(vault_path=vault_env), "call")

    assert refused.value.filename == str(vault_env / "meetings" / "call.md")
    assert not any((vault_env / "meetings").iterdir())
