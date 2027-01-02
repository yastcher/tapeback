"""A note changed where it lies, whole or not at all: whose it was and how private, it stays."""

import resource
import stat

import pytest

from tapeback.vault import rewrite_note


def test_a_note_keeps_its_place_and_its_mode(tmp_path):
    """One that is a link stays a link, and nobody else can read what they could not before."""
    kept = tmp_path / "notes" / "call.md"
    kept.parent.mkdir()
    kept.write_text("Speaker 1")
    kept.chmod(0o600)
    link = tmp_path / "call.md"
    link.symlink_to(kept)

    assert rewrite_note(link, lambda now: now.replace("Speaker 1", "Борис"))

    assert link.is_symlink()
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
