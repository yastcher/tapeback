"""Regression: two recordings of one name processed at the same time left one of them in the vault.

Both found the same name free, and copied their sound into one file. One note had the words of its
call and the sound of the other, and the directory with the last copy of its own was gone.
"""

import shutil
from pathlib import Path

import pytest

from tapeback import vault
from tapeback.settings import Settings
from tapeback.vault import save_audio_to_vault, save_markdown_to_vault


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(vault_path=tmp_path / "vault")


def test_each_keeps_its_sound(settings, tmp_path, monkeypatch):
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    first.write_bytes(b"first"), second.write_bytes(b"second")
    copy, saved = shutil.copy2, []

    def while_the_other_one_comes(source: Path, target: Path) -> None:
        copy(source, target)
        monkeypatch.setattr(shutil, "copy2", copy)
        saved.append(save_audio_to_vault(second, settings, "daily"))

    monkeypatch.setattr(shutil, "copy2", while_the_other_one_comes)
    saved.append(save_audio_to_vault(first, settings, "daily"))

    assert [path.name for path in saved] == ["daily.wav", "daily_1.wav"]
    assert [path.read_bytes() for path in saved] == [b"second", b"first"]
    assert len(list(saved[0].parent.iterdir())) == 2


def test_each_keeps_its_note(settings, monkeypatch):
    looked, saved = vault._unique_path, []

    def while_the_other_one_comes(wanted: Path) -> Path:
        found = looked(wanted)
        monkeypatch.setattr(vault, "_unique_path", looked)
        saved.append(save_markdown_to_vault("second", settings, "daily"))
        return found

    monkeypatch.setattr(vault, "_unique_path", while_the_other_one_comes)
    saved.append(save_markdown_to_vault("first", settings, "daily"))

    assert [path.name for path in saved] == ["daily.md", "daily_1.md"]
    assert [path.read_text() for path in saved] == ["second", "first"]


@pytest.mark.parametrize("deleted", ["vault/archive/daily.md", "another disk/daily.md"])
def test_a_name_taken_by_a_link_that_leads_nowhere_is_taken(settings, tmp_path, deleted):
    """It was looked for without end: nothing was there, and nothing could be put there."""
    folder = settings.vault_path / settings.meetings_dir
    folder.mkdir(parents=True)
    (folder / "daily.md").symlink_to(tmp_path / deleted)
    (folder / "daily_1.md").symlink_to(tmp_path / deleted)

    assert save_markdown_to_vault("first", settings, "daily").name == "daily_2.md"
