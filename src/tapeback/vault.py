"""Obsidian vault I/O — save audio and markdown to vault directories."""

import contextlib
import errno
import os
import secrets
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

from tapeback._errors import TapebackError
from tapeback.formatter import LIVE_TITLE
from tapeback.recorder import validate_session_name
from tapeback.settings import Settings


def _unique_path(path: Path) -> Path:
    """Return a unique path by adding _1, _2, etc. suffix if file exists."""
    if not os.path.lexists(path):  # a link that leads nowhere takes the name too
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    counter = 1
    while True:
        new_path = parent / f"{stem}_{counter}{suffix}"
        if not os.path.lexists(new_path):
            return new_path
        counter += 1


def _free_name(wanted: Path) -> Path:
    """The first of these names nobody has, taken at once by an empty file: two runs may come to it
    together."""
    while True:
        path = _unique_path(wanted)
        with contextlib.suppress(FileExistsError):
            path.touch(exist_ok=False)
            return path


def _ensure_within_vault(path: Path, vault_path: Path) -> None:
    """Defence-in-depth: reject paths that resolve outside the vault root. What lies under the name
    itself is not written to: see `_free_name`."""
    place = Path(os.path.normpath(path.parent.resolve() / path.name))
    if not place.is_relative_to(vault_path.resolve()):
        raise TapebackError(f"Refusing to write outside vault: {path}")


@contextlib.contextmanager
def _full_disk_names(path: Path) -> Iterator[None]:
    """A write that fails for want of space does not say where, and the person has to hear it."""
    try:
        yield
    except OSError as error:
        raise OSError(error.errno, error.strerror, str(path)) from error


def _atomic_write(path: Path, content: str) -> None:
    """Write file atomically via temp + rename so readers never see a partial file. One that was
    there stays as private as it was."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with _full_disk_names(path):
            tmp_path.write_text(content, encoding="utf-8")
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:  # a full disk, Ctrl+C
        tmp_path.unlink(missing_ok=True)
        raise


def _write_in_place(path: Path, content: str) -> None:
    """The same file with other words: its date of creation stays, by which Obsidian can sort, and
    so do its links. On a full disk or at a Ctrl+C it is the old note or the new one, whole."""
    was = path.read_bytes()
    ends = "\r\n" if 2 * was.count(b"\r\n") > was.count(b"\n") else "\n"
    whole = path.with_name(f".{secrets.token_hex(4)}.tapeback.tmp")
    try:
        with _full_disk_names(path):
            whole.write_text(content, encoding="utf-8", newline=ends)
        with contextlib.suppress(OSError):  # a mounted share may have no such thing
            shutil.copymode(path, whole)
        try:
            with path.open("r+b") as note:
                note.write(whole.read_bytes())
                note.truncate()
        except OSError:  # no space for what the note has gained
            os.replace(whole, path)
        except BaseException:
            os.replace(whole, path)
            raise
    finally:
        whole.unlink(missing_ok=True)


def read_note(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise TapebackError(f"{path} is not a note: it is not UTF-8 text.") from None


def make_folders(settings: Settings) -> None:
    """Of a vault that cannot be written the person hears now, not after the transcription."""
    if not settings.vault_path.exists():  # made here, and the words of calls go into it
        settings.vault_path.mkdir(mode=0o700, parents=True)
    for folder in (settings.attachments_dir, settings.meetings_dir):
        path = settings.vault_path / folder
        path.mkdir(parents=True, exist_ok=True)
        _writable(path)


def _writable(path: Path) -> None:
    if not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))


def changeable(note: Path) -> None:
    """Asked before the minutes of work on it. And of its folder too: the new words are written
    beside the note first."""
    _writable(note)
    _writable(note.resolve().parent)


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

    wanted = attachments_dir / f"{session_name}.wav"
    _ensure_within_vault(wanted, settings.vault_path)
    partial = wanted.with_name(f".{wanted.name}.{secrets.token_hex(4)}.partial")
    try:
        shutil.copy2(audio_path, partial)
        audio_dest = _free_name(wanted)
        os.replace(partial, audio_dest)
    except BaseException:  # a full disk, Ctrl+C, a closed terminal
        partial.unlink(missing_ok=True)
        raise

    return audio_dest


@contextlib.contextmanager
def sound_of_a_note(audio: Path, settings: Settings, session_name: str) -> Iterator[Path]:
    """The recording in the vault, for the note made in the block. Without that the copy goes: each
    try would leave one."""
    saved = save_audio_to_vault(audio, settings, session_name)
    try:
        yield saved
    except BaseException:
        if not saved.samefile(audio):
            saved.unlink()
        raise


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

    wanted = meetings_dir / f"{session_name}.md"
    _ensure_within_vault(wanted, settings.vault_path)
    md_dest = _free_name(wanted)
    try:
        _atomic_write(md_dest, markdown)
    except BaseException:
        md_dest.unlink(missing_ok=True)
        raise

    return md_dest


def rewrite_note(path: Path, change: Callable[[str], str]) -> bool:
    """Change a note as it is now, whole: in the minutes since it was read somebody may have worked
    on it, or moved it. False when it is not there: none is made anew. It may lie outside the
    vault, for the person names it, and a link stays a link."""
    path = path.resolve()
    if not path.is_file():
        return False
    changeable(path)
    _write_in_place(path, change(read_note(path)))
    return True


def save_live_markdown(markdown: str, settings: Settings, session_name: str) -> Path:
    """Write live transcript to vault, overwriting on each update."""
    validate_session_name(session_name)
    meetings_dir = settings.vault_path / settings.meetings_dir
    meetings_dir.mkdir(parents=True, exist_ok=True)

    md_path = meetings_dir / f"{session_name}_live.md"
    _ensure_within_vault(md_path, settings.vault_path)
    if md_path.exists() and not _is_draft(md_path):
        raise TapebackError(f"{md_path} is the note of another recording")
    _atomic_write(md_path, markdown)
    return md_path


def _is_draft(path: Path) -> bool:
    """And not the note of a recording whose own name ends so."""
    title = LIVE_TITLE.encode()
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file.read(len(title)) == title


def remove_live_markdown(settings: Settings, session_name: str) -> None:
    """Remove the live transcript file (superseded by final version)."""
    md_path = settings.vault_path / settings.meetings_dir / f"{session_name}_live.md"
    if _is_draft(md_path):
        md_path.unlink()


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
