"""`tapeback voices`: the people tapeback names in notes by their voices (ADR-021).

The profile code imports numpy, so each command imports it when it runs: importing the
CLI stays light (`tests/test_architecture.py`).
"""

import math
from collections.abc import Iterable
from pathlib import Path

import click

from tapeback import const
from tapeback._lazy import engine_lacks
from tapeback._speaker_name import is_room_label, speaker_name_problem
from tapeback.settings import get_settings


def _status(msg: str) -> None:
    click.echo(msg, err=True)


@click.group()
def voices() -> None:
    """The people tapeback names in notes by their voices.

    \b
      tapeback voices learn NOTE 'Speaker 2=Anna'   # learn a voice, name it in the note
      tapeback voices learn NOTE                    # learn the names the note already has
      tapeback voices list
      tapeback voices forget Anna
    """


@voices.command("list")
def list_people() -> None:
    """Each person tapeback knows by voice, and the calls their voice was heard in."""
    from tapeback.voice_profiles import load_profiles

    profiles = load_profiles()
    if not profiles:
        click.echo("No voice profiles yet: see `tapeback voices learn --help`.")
    for profile in profiles:
        sessions = ", ".join(sorted({sample.session for sample in profile.samples}))
        click.echo(f"{profile.name}: heard in {sessions}")


@voices.command()
@click.argument("name")
def forget(name: str) -> None:
    """Forget a person's voice: their profile is deleted from this machine."""
    from tapeback.voice_profiles import forget as split_off
    from tapeback.voice_profiles import profiles_to_change, save_profiles

    with profiles_to_change() as known:
        kept, gone = split_off(known, name)
        if not gone:
            raise click.ClickException(f"No voice profile is named {name!r}.")
        save_profiles(kept)
    click.echo(f"Forgot {name}.")


@voices.command()
@click.argument("note", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("renames", nargs=-1, metavar="['LABEL=NAME' ...]")
def learn(note: Path, renames: tuple[str, ...]) -> None:
    """Learn the voices of the people a note names.

    Name a speaker here, as 'Speaker 2=Anna', and the note says Anna too; or rename the
    speakers in the note first and give the note alone. Several at once learn in one go.
    The note's recording is diarized again, about as long as its diarization took.
    """
    from tapeback._learning import (
        add_samples,
        note_recording,
        note_speakers,
        rename_speakers,
        voices_to_learn,
    )
    from tapeback.diarizer import SpeakersUnknown
    from tapeback.models import VoiceSample
    from tapeback.pipeline import voices_of_recording
    from tapeback.vault import read_note, rewrite_note
    from tapeback.voice_profiles import load_profiles, profiles_to_change, save_profiles

    settings = get_settings()
    own = [const.SPEAKER_YOU, settings.your_name]
    markdown = read_note(note)
    typed = _renames(renames, markdown, own)
    renamed = rename_speakers(markdown, typed)
    names = _names(note_speakers(renamed, math.inf), own)
    recording = note_recording(markdown)
    if recording is None or not (settings.vault_path / recording).is_file():
        raise click.ClickException(f"{note} names no recording in {settings.vault_path}.")
    if lack := engine_lacks(settings):
        raise click.ClickException(f"Learning a voice diarizes the recording: {lack}.")
    load_profiles()  # a file that cannot be used is refused now, and not after the minutes of work

    try:
        there, echoes = voices_of_recording(settings.vault_path / recording, settings, _status)
    except SpeakersUnknown as exc:
        raise click.ClickException(f"The speakers are not told apart: {exc}.") from exc
    found, missed = voices_to_learn(renamed, there, echoes, own, names)
    samples = {
        name: VoiceSample(vector=there.voices[label], session=note.stem, speaker=label)
        for name, label in found.items()
    }
    if samples:
        with profiles_to_change() as known:
            save_profiles(add_samples(known, samples))
    there_still = not typed or rewrite_note(note, lambda now: rename_speakers(now, typed))
    for name in sorted(found):
        click.echo(f"Learned {name}'s voice.")
    for name, why in sorted(missed.items()):
        click.echo(f"Not learned, {name}: {why}.", err=True)
    if not there_still:
        raise click.ClickException(f"{note} is not there any more: no name was put into it.")
    if not found:
        raise click.ClickException("No voice learned.")


def _names(labels: Iterable[str], own: list[str]) -> set[str]:
    """The people among a note's speakers, each written one way: the profiles take a name in
    other letters for the same person."""
    met: dict[str, str] = {}
    for label in labels:
        if is_room_label(label) or speaker_name_problem(label, reserved=own):
            continue
        first = met.setdefault(label.casefold(), label)
        if first != label:
            raise click.ClickException(
                f"{first} and {label} are one name to tapeback. If they are one person, write it "
                "one way; if two, give one of them another name."
            )
    return set(met.values())


def _renames(pairs: tuple[str, ...], markdown: str, own: list[str]) -> dict[str, str]:
    """'LABEL=NAME' pairs, checked: the label speaks in the note, the name can stand as a
    speaker, and neither is the user's own side, which is not diarized."""
    renames: dict[str, str] = {}
    for pair in pairs:
        label, sep, name = (part.strip() for part in pair.partition("="))
        if not sep or not label or not name:
            raise click.ClickException(f"{pair!r} is not LABEL=NAME, as 'Speaker 2=Anna'.")
        if is_room_label(label):
            raise click.ClickException("Room labels cannot be learned: only remote voices can.")
        if label in own:
            raise click.ClickException(
                f"{label!r} is your side of the call, which is not learned: set "
                "TAPEBACK_YOUR_NAME instead."
            )
        if f"**{label}:**" not in markdown:
            raise click.ClickException(f"{label!r} speaks nowhere in the note.")
        problem = speaker_name_problem(name, reserved=own)
        if is_room_label(name):
            problem = "it is a room label"
        if problem:
            raise click.ClickException(f"{name!r} cannot name a speaker: {problem}.")
        renames[label] = name
    return renames
