"""Obsidian vault I/O — save audio and markdown to vault directories."""

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from tapeback._errors import TapebackError
from tapeback.recorder import validate_session_name
from tapeback.settings import Settings


def _unique_path(path: Path) -> Path:
    """Return a unique path by adding _1, _2, etc. suffix if file exists."""
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    counter = 1
    while True:
        new_path = parent / f"{stem}_{counter}{suffix}"
        if not new_path.exists():
            return new_path
        counter += 1


def _ensure_within_vault(path: Path, vault_path: Path) -> None:
    """Defence-in-depth: reject paths that resolve outside the vault root."""
    if not path.resolve().is_relative_to(vault_path.resolve()):
        raise TapebackError(f"Refusing to write outside vault: {path}")


def _atomic_write(path: Path, content: str) -> None:
    """Write file atomically via temp + rename so readers never see a partial file. One that was
    there stays as private as it was."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:  # a full disk, Ctrl+C
        tmp_path.unlink(missing_ok=True)
        raise


def read_note(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise TapebackError(f"{path} is not a note: it is not UTF-8 text.") from None


def make_folders(settings: Settings) -> None:
    """Of a vault that cannot be written the person hears now, not after the transcription."""
    for folder in (settings.attachments_dir, settings.meetings_dir):
        path = settings.vault_path / folder
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))


def save_audio_to_vault(
    audio_path: Path,
    settings: Settings,
    session_name: str,
) -> Path:
    """Copy audio file to Obsidian vault attachments directory.

    Creates {vault}/{attachments_dir}/ if missing.
    Does not overwrite existing files — adds _1, _2, etc. suffix.
    Returns path to the saved audio file, which is there whole or not at all.

    A file that already lives in the attachments directory is returned as-is. Copying
    it would add a `_1.wav` beside itself on every re-run, because the vault never
    overwrites — which is how roughly 2.2 GB of a 5.5 GB audio directory turned out to
    be duplicates of recordings that were simply transcribed more than once.
    """
    validate_session_name(session_name)
    attachments_dir = settings.vault_path / settings.attachments_dir

    resolved = audio_path.resolve()
    if attachments_dir.exists() and resolved.parent == attachments_dir.resolve():
        return audio_path

    attachments_dir.mkdir(parents=True, exist_ok=True)

    audio_dest = _unique_path(attachments_dir / f"{session_name}.wav")
    _ensure_within_vault(audio_dest, settings.vault_path)
    partial = audio_dest.with_name(f".{audio_dest.name}.partial")
    try:
        shutil.copy2(audio_path, partial)
        os.replace(partial, audio_dest)
    except BaseException:  # a full disk, Ctrl+C, a closed terminal
        partial.unlink(missing_ok=True)
        raise

    return audio_dest


def save_markdown_to_vault(
    markdown: str,
    settings: Settings,
    session_name: str,
) -> Path:
    """Write markdown transcript to Obsidian vault meetings directory.

    Creates {vault}/{meetings_dir}/ if missing.
    Does not overwrite existing files — adds _1, _2, etc. suffix.
    Returns path to the markdown file.
    """
    validate_session_name(session_name)
    meetings_dir = settings.vault_path / settings.meetings_dir
    meetings_dir.mkdir(parents=True, exist_ok=True)

    md_dest = _unique_path(meetings_dir / f"{session_name}.md")
    _ensure_within_vault(md_dest, settings.vault_path)
    _atomic_write(md_dest, markdown)

    return md_dest


def rewrite_note(path: Path, change: Callable[[str], str]) -> bool:
    """Change a note as it is now, whole: in the minutes since it was read somebody may have worked
    on it, or moved it. False when it is not there: none is made anew. It may lie outside the
    vault, for the person names it, and a link stays a link."""
    path = path.resolve()
    if not path.is_file():
        return False
    _atomic_write(path, change(read_note(path)))
    return True


def save_live_markdown(markdown: str, settings: Settings, session_name: str) -> Path:
    """Write live transcript to vault, overwriting on each update."""
    validate_session_name(session_name)
    meetings_dir = settings.vault_path / settings.meetings_dir
    meetings_dir.mkdir(parents=True, exist_ok=True)

    md_path = meetings_dir / f"{session_name}_live.md"
    _ensure_within_vault(md_path, settings.vault_path)
    _atomic_write(md_path, markdown)
    return md_path


def remove_live_markdown(settings: Settings, session_name: str) -> None:
    """Remove the live transcript file (superseded by final version)."""
    md_path = settings.vault_path / settings.meetings_dir / f"{session_name}_live.md"
    md_path.unlink(missing_ok=True)


def save_to_vault(
    markdown: str,
    stereo_wav: Path,
    settings: Settings,
    session_name: str,
) -> Path:
    """Save markdown and audio to Obsidian vault (legacy convenience wrapper).

    Does not overwrite existing files — adds _1, _2, etc. suffix.
    """
    save_audio_to_vault(stereo_wav, settings, session_name)
    return save_markdown_to_vault(markdown, settings, session_name)
