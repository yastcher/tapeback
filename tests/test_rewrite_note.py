"""A note changed where it lies, whole or not at all: whose it was and how private, it stays."""

import errno
import os
import resource
import stat
from pathlib import Path

import pytest

from tapeback.settings import Settings
from tapeback.vault import make_folders, rewrite_note


def test_a_note_keeps_its_place_and_its_mode(tmp_path):
    """One that is a link stays a link, and nobody else can read what they could not before. It is
    the same file: a program may sort notes by when each was made."""
    kept = tmp_path / "notes" / "call.md"
    kept.parent.mkdir()
    kept.write_text("Speaker 1")
    kept.chmod(0o600)
    link, twin = tmp_path / "call.md", tmp_path / "twin.md"
    link.symlink_to(kept)
    os.link(kept, twin)

    assert rewrite_note(link, lambda now: now.replace("Speaker 1", "Борис"))

    assert link.is_symlink()
    assert kept.samefile(twin)
    assert kept.read_text(encoding="utf-8") == "Борис"
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert [path.name for path in kept.parent.iterdir()] == ["call.md"]


def test_when_the_disk_takes_no_more_the_note_stays_as_it_was(tmp_path):
    note = tmp_path / "call.md"
    note.write_text("Before.")
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100, limits[1]))  # a longer file breaks off there
    try:
        with pytest.raises(OSError, match="File too large"):
            rewrite_note(note, lambda now: now * 100)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)

    assert note.read_text() == "Before."
    assert [path.name for path in tmp_path.iterdir()] == ["call.md"]


def test_a_note_that_cannot_take_more_where_it_lies_is_replaced_whole(tmp_path, monkeypatch):
    """The space it needs is there, in the copy made first."""
    note = tmp_path / "call.md"
    note.write_text("Before.")
    opened = Path.open

    def full(path: Path, mode: str = "r", *args, **options):
        if mode == "r+b":
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return opened(path, mode, *args, **options)

    monkeypatch.setattr(Path, "open", full)

    assert rewrite_note(note, lambda now: f"{now} And after.")

    assert note.read_text() == "Before. And after."
    assert [path.name for path in tmp_path.iterdir()] == ["call.md"]


def test_a_note_keeps_its_line_ends(tmp_path):
    note = tmp_path / "call.md"
    note.write_bytes("\ufeffone\r\ntwo\r\n".encode())

    assert rewrite_note(note, lambda now: now.replace("one\n", "one\nand a half\n"))

    assert note.read_bytes() == b"one\r\nand a half\r\ntwo\r\n"


def test_one_line_pasted_from_windows_changes_no_other(tmp_path):
    note = tmp_path / "call.md"
    note.write_bytes(b"one\ntwo\r\nthree\n")

    assert rewrite_note(note, lambda now: now.replace("one\n", "one\nand a half\n"))

    assert note.read_bytes() == b"one\nand a half\ntwo\nthree\n"


def test_the_name_of_a_note_may_be_as_long_as_a_name_can_be(tmp_path):
    note = tmp_path / f"{'n' * 252}.md"
    note.write_text("Before.")

    assert rewrite_note(note, str.upper)

    assert note.read_text() == "BEFORE."


@pytest.mark.parametrize(("mode", "made"), [(None, 0o700), (0o755, 0o755)], ids=["new", "there"])
def test_a_vault_made_here_is_for_the_user_alone(tmp_path, mode, made):
    vault = tmp_path / "home" / "tapeback"
    if mode:
        vault.mkdir(parents=True)
        vault.chmod(mode)

    make_folders(Settings(vault_path=vault))

    assert stat.S_IMODE(vault.stat().st_mode) == made
