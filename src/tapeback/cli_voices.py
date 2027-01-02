"""`tapeback voices`: the people tapeback names in notes by their voices (ADR-021).

The profile code imports numpy, so each command imports it when it runs: importing the
CLI stays light (`tests/test_architecture.py`).
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import click

from tapeback import const
from tapeback._lazy import engine_lacks
from tapeback._speaker_name import (
    is_numbered_label,
    is_room_label,
    one_way,
    speaker_name_problem,
)
from tapeback.formatter import SPEAKER_LINE, summary_of, transcript_of
from tapeback.settings import get_settings

if TYPE_CHECKING:
    from tapeback._learning import Heard, Lesson, Refusal
    from tapeback.settings import Settings

# A note says the length of its recording in whole seconds.
SAME_LENGTH_SECONDS = 2.0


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

    name = one_way(name)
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
    from tapeback._learning import hear, note_recording, rename_speakers, teach
    from tapeback.diarizer import SpeakersUnknown
    from tapeback.models import VoiceSample
    from tapeback.pipeline import voices_of_recording
    from tapeback.vault import changeable, read_note, rewrite_note
    from tapeback.voice_profiles import load_profiles, profiles_to_change, save_profiles

    settings = get_settings()
    reserved = [const.SPEAKER_YOU, settings.your_name]
    markdown = read_note(note)
    labels = dict.fromkeys(line[3] for line in SPEAKER_LINE.findall(transcript_of(markdown)))
    # A note made before the user took a name of their own may have another person of it.
    mine = [const.SPEAKER_YOU] if const.SPEAKER_YOU in labels else reserved
    typed = _renames(renames, labels, mine, reserved)
    names = _names(labels, typed, reserved)
    recording = settings.vault_path / (note_recording(markdown) or "")
    if not recording.is_file():
        raise click.ClickException(f"{note} names no recording in {settings.vault_path}.")
    _refuse_another_recording(recording, markdown)
    if lack := engine_lacks(settings):
        raise click.ClickException(f"Learning a voice diarizes the recording: {lack}.")
    # What would be refused after the minutes of work is refused before them.
    load_profiles()
    if typed:
        changeable(note)

    try:
        there, echoes = voices_of_recording(recording, settings, _status)
    except SpeakersUnknown as exc:
        raise click.ClickException(f"The speakers are not told apart: {exc}.") from exc
    heard = hear(markdown, names, typed, there, echoes, mine)
    samples = {
        label: VoiceSample(there.voices[speaker], recording.stem, speaker)
        for label, speaker in heard.speakers.items()
    }
    with profiles_to_change() as known:
        lesson = teach(known, samples, names, typed or names, reserved)
        if samples.keys() > lesson.missed.keys():
            save_profiles(lesson.profiles)
    learned = _tell(note, _told_apart(recording, settings), names, typed, heard, lesson)
    if heard.held:
        if not rewrite_note(note, lambda now: rename_speakers(now, heard.held)):
            raise click.ClickException(f"{note} is not there any more: no name was put into it.")
        _tell_of_the_summary(note, markdown, heard.held)
    if not learned:
        raise click.ClickException("No voice learned.")


def _refuse_another_recording(recording: Path, markdown: str) -> None:
    """The recording of a note may be deleted, and the next one of its name lies in its place."""
    from tapeback._learning import note_duration
    from tapeback.audio import seconds_of

    lasts, lasted = seconds_of(recording), note_duration(markdown)
    if lasts is None or lasted is None or abs(lasts - lasted) <= SAME_LENGTH_SECONDS:
        return
    raise click.ClickException(
        f"{recording} is another recording: it lasts {timedelta(seconds=int(lasts))}, and the one "
        f"this note was made of {timedelta(seconds=lasted)}."
    )


def _told_apart(recording: Path, settings: Settings) -> str:
    """The command for a note whose speakers are told apart. What the last one was told of an LLM is
    not known here, and the voices need no summary."""
    command = shlex.join(["tapeback", "process", str(recording), "--no-summarize"])
    return command if settings.diarize else f"TAPEBACK_DIARIZE=true {command}"


def _tell_of_the_summary(note: Path, markdown: str, held: dict[str, str]) -> None:
    if all(map(is_numbered_label, held)) or summary_of(markdown) is None:
        return
    anew = shlex.join(["tapeback", "summarize", str(note)])
    click.echo(
        f"The summary was written with the old names: `{anew}` writes it anew, with the LLM that "
        "is set now."
    )


def _tell(
    note: Path,
    another_note: str,
    names: dict[str, str],
    typed: dict[str, str],
    heard: Heard,
    lesson: Lesson,
) -> set[str]:
    """What became of each name. Returns those learned."""
    learned = {names[label] for label in heard.speakers.keys() - lesson.missed.keys()}
    for name in sorted(learned):
        click.echo(f"Learned {name}'s voice.")
    still_known = {profile.name for profile in lesson.profiles}
    for (whose, who), many in sorted(lesson.taken.items()):
        gone = "" if whose in still_known else f" Nobody is known as {whose} now."
        click.echo(f"{many} of the samples kept of {whose}'s voice are {who}'s now.{gone}")
    for label, refusal in sorted((heard.missed | lesson.missed).items()):
        name = names[label]
        if name not in learned:
            advice = _how_to_go_on(refusal, note, another_note, name)
            click.echo(f"Not learned, {name}: {refusal.why}.{advice}", err=True)
    for label in sorted(typed.keys() - heard.held.keys()):
        name = typed[label]
        click.echo(
            f"Not named, {label}: {name} would be two people in the note. Give one of them another "
            "name.",
            err=True,
        )
    return learned


def _how_to_go_on(refusal: Refusal, note: Path, another_note: str, name: str) -> str:
    known_as = refusal.known_as
    if refusal.two_there:
        return (
            " If the speakers were not told apart in this note, name them in a new one: "
            f"`{another_note}`. If they were, learn this voice from another call."
        )
    if known_as is None:
        return ""
    learn_note = ["tapeback", "voices", "learn", str(note)]
    forget_it = ["tapeback", "voices", "forget", known_as]
    return (
        f" If it is {known_as}, run `{shlex.join([*learn_note, f'{name}={known_as}'])}`. "
        f"If {known_as} goes by {name} now, or that voice is not {known_as}'s, "
        f"run `{shlex.join(forget_it)}` and then `{shlex.join(learn_note)}`."
    )


def _names(labels: Iterable[str], typed: dict[str, str], reserved: list[str]) -> dict[str, str]:
    """The people among a note's speakers, by label, each with the name typed or the one there,
    written one way: the profiles take a name in other letters for the same person."""
    met: dict[str, str] = {}  # the first label of each
    names: dict[str, str] = {}
    for label in labels:
        name = typed.get(label) or one_way(label)
        if is_room_label(name) or speaker_name_problem(name, reserved=reserved):
            continue
        first = met.setdefault(name.casefold(), label)
        in_the_note = not typed.keys() & {first, label}
        if first != label and (in_the_note or names[first] != name):
            raise click.ClickException(
                f"{names[first]} and {name} are one name to tapeback. If they are one person, "
                "write it one way; if two, give one of them another name."
            )
        names[label] = name
    return names


def _renames(
    pairs: tuple[str, ...], labels: Iterable[str], mine: list[str], reserved: list[str]
) -> dict[str, str]:
    """'LABEL=NAME' pairs, checked: the label speaks in the note and is not the user's own side,
    which is not diarized, and the name can stand as a speaker."""
    there = {one_way(label): label for label in labels}
    renames: dict[str, str] = {}
    for pair in pairs:
        typed, sep, name = (one_way(part.strip()) for part in pair.partition("="))
        label = there.get(typed, typed)
        if not sep or not label or not name:
            raise click.ClickException(f"{pair!r} is not LABEL=NAME, as 'Speaker 2=Anna'.")
        if is_room_label(label):
            raise click.ClickException("Room labels cannot be learned: only remote voices can.")
        if label in mine:
            raise click.ClickException(
                f"{label!r} is your side of the call, which is not learned: set "
                "TAPEBACK_YOUR_NAME instead."
            )
        if typed not in there:
            raise click.ClickException(f"{label!r} speaks nowhere in the note.")
        if label in renames:
            raise click.ClickException(f"{label!r} is given two names.")
        problem = speaker_name_problem(name, reserved=reserved)
        if is_room_label(name):
            problem = "it is a room label"
        if problem:
            raise click.ClickException(f"{name!r} cannot name a speaker: {problem}.")
        renames[label] = name
    return renames
