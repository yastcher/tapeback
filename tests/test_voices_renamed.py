"""`tapeback voices learn` with names for people the note or the profiles know by other ones.

Acceptance: docs/spec/2027-01-02-whose-voice-a-name-is.md. The calls go through the CLI as in
tests/test_nemotron_voices.py: Boris speaks, then Ann.
"""

import re
import shlex
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tapeback import _nemotron
from tapeback.cli import cli
from tapeback.formatter import remember_summary
from tapeback.models import VoiceProfile, VoiceSample
from tapeback.voice_profiles import load_profiles, save_profiles
from tests.calls import (
    LONG_CALL,
    LOUD,
    MINE,
    SESSION,
    lines,
    process,
    said,
    two_long_speeches,
    voice,
)
from tests.fake_engine.tones import record

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


@pytest.fixture
def note(vault_env) -> Path:
    return vault_env / "meetings" / f"{SESSION}.md"


@pytest.fixture
def know(tmp_path):
    def know(**people: list[str]) -> None:
        """People by name, each with these voices from other calls."""
        profiles = []
        for name, whose in people.items():
            voices = [tuple(voice(who, tmp_path)) for who in whose]
            samples = (
                VoiceSample(v, f"2026-10-0{n}_10-00-00", "SPEAKER_00") for n, v in enumerate(voices)
            )
            profiles.append(VoiceProfile(id=name, name=name, samples=tuple(samples)))
        save_profiles(profiles)

    return know


@pytest.fixture
def known(tmp_path):
    def known() -> dict[str, list[str]]:
        """Everyone in the profiles, and whose voices are kept as theirs."""
        voices = {who: voice(who, tmp_path) for who in ("Ann", "Boris")}
        return {
            profile.name: [
                max(voices, key=lambda who: float(np.dot(voices[who], sample.vector)))
                for sample in profile.samples
            ]
            for profile in load_profiles()
        }

    return known


@pytest.fixture
def call(runner, tmp_path):
    """Process the call again, or for the first time."""
    audio = two_long_speeches(tmp_path)
    return lambda: process(runner, audio, [MINE], LONG_CALL)


def learn(runner, note: Path, *renames: str, learns: bool = True) -> str:
    result = runner.invoke(cli, ["voices", "learn", str(note), *renames])
    assert result.exit_code == (0 if learns else 1), result.output + repr(result.exception)
    return result.output


def who_speaks(vault_env) -> list[str]:
    return [line.split("**")[1].rstrip(":") for line in lines(vault_env)]


def test_a_known_person_goes_by_another_name(runner, vault_env, note, know, known, call):
    """Scenario: a known person goes by another name."""
    know(Ann=["Ann", "Ann"])
    call()

    output = learn(runner, note, "Ann=Ann Smith")

    assert known() == {"Ann Smith": ["Ann", "Ann", "Ann"]}
    assert output.endswith(
        "Learned Ann Smith's voice.\n"
        "2 of the samples kept of Ann's voice are Ann Smith's now. Nobody is known as Ann now.\n"
    )
    assert who_speaks(vault_env) == ["You", "Speaker 1", "Ann Smith"]
    note.unlink()
    call()
    assert who_speaks(vault_env) == ["You", "Speaker 1", "Ann Smith"]


def test_a_sample_that_is_not_hers_goes_and_hers_stay(
    runner, vault_env, note, know, known, tmp_path
):
    """Scenario: a stranger is called Ann."""
    know(Ann=["Ann", "Boris"])
    audio = record(
        tmp_path / "call.wav", 20.5, [(0.0, 2.0, "Me", LOUD)], [(2.0, 20.0, "Boris", LOUD)]
    )
    process(runner, audio, [MINE], [said((2.0, 20.0, "I will start with the numbers."))])
    assert who_speaks(vault_env) == ["You", "Ann"]

    output = learn(runner, note, "Ann=Boris")

    assert known() == {"Ann": ["Ann"], "Boris": ["Boris", "Boris"]}
    assert "1 of the samples kept of Ann's voice are Boris's now.\n" in output


def test_two_names_mixed_up_are_put_right_at_once(runner, vault_env, note, known, call):
    """Scenario: two names are mixed up."""
    call()
    learn(runner, note, "Speaker 1=Ann", "Speaker 2=Boris")
    assert known() == {"Ann": ["Boris"], "Boris": ["Ann"]}

    learn(runner, note, "Ann=Boris", "Boris=Ann")

    assert known() == {"Ann": ["Ann"], "Boris": ["Boris"]}
    assert lines(vault_env)[1:] == [
        "[00:00:02] **Boris:** I will start with the numbers.",
        "[00:00:20] **Ann:** And I with the plan.",
    ]


@pytest.mark.parametrize("by_hand", [False, True], ids=["by the command", "in the note"])
def test_a_mistyped_name_is_put_right(runner, note, known, call, by_hand):
    """Scenario: a name is mistyped."""
    call()
    learn(runner, note, "Speaker 1=Bori")
    if by_hand:
        note.write_text(note.read_text().replace("**Bori:**", "**Boris:**"))

    output = learn(runner, note, *([] if by_hand else ["Bori=Boris"]))

    assert known() == {"Boris": ["Boris"]}
    assert "Nobody is known as Bori now." in output


def test_a_mixed_up_number_does_not_hand_over_a_voice(runner, vault_env, note, know, known, call):
    """Scenario: a number is mixed up."""
    call()
    know(Ann=["Ann"])

    output = learn(runner, note, "Speaker 2=Boris", learns=False)

    assert known() == {"Ann": ["Ann"]}
    assert who_speaks(vault_env) == ["You", "Speaker 1", "Boris"]
    assert (
        "Not learned, Boris: their voice is the one known as Ann. If it is Ann, run `tapeback "
        f"voices learn {note} Boris=Ann`. If Ann goes by Boris now, or that voice is not Ann's, "
        f"run `tapeback voices forget Ann` and then `tapeback voices learn {note}`.\n"
    ) in output


@pytest.mark.parametrize(
    ("way", "then", "in_the_note"),
    [(1, {"Ann": ["Ann", "Ann"]}, "Ann"), (2, {"Boris": ["Ann"]}, "Boris")],
    ids=["it was Ann", "Ann goes by Boris"],
)
def test_the_commands_it_gives_go_on_from_there(  # noqa: PLR0913 -- the fixtures
    runner, vault_env, note, know, known, call, way, then, in_the_note
):
    call()
    know(Ann=["Ann"])
    output = learn(runner, note, "Speaker 2=Boris", learns=False)
    given = [shlex.split(command) for command in re.findall(r"`tapeback (.+?)`", output)]

    for command in given[:1] if way == 1 else given[1:]:
        result = runner.invoke(cli, command)
        assert result.exit_code == 0, result.output

    assert known() == then
    assert who_speaks(vault_env) == ["You", "Speaker 1", in_the_note]


def test_another_ann_does_not_become_the_one_in_the_note(
    runner, vault_env, note, know, known, call
):
    """Scenario: another Ann is in the call."""
    know(Ann=["Ann"])
    call()

    output = learn(runner, note, "Speaker 1=Ann")

    assert who_speaks(vault_env) == ["You", "Speaker 1", "Ann"]
    assert known() == {"Ann": ["Ann", "Ann"]}
    assert (
        "Not named, Speaker 1: Ann would be two people in the note. Give one of them another "
        "name.\n"
    ) in output


def test_the_one_known_can_make_room_for_another_ann(runner, vault_env, note, know, known, call):
    know(Ann=["Ann"])
    call()

    learn(runner, note, "Speaker 1=Ann", "Ann=Ann Smith")

    assert who_speaks(vault_env) == ["You", "Ann", "Ann Smith"]
    assert known() == {"Ann Smith": ["Ann", "Ann"], "Ann": ["Boris"]}


@pytest.mark.parametrize("mine", ["Ann", "ann"])
def test_somebody_of_my_own_name_is_not_me(  # noqa: PLR0913 -- the fixtures
    runner, vault_env, note, know, known, call, monkeypatch, mine
):
    """Scenario: a person is known by my own name."""
    know(Ann=["Ann"])
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", mine)

    output = call().output

    assert who_speaks(vault_env) == [mine, "Speaker 1", "Speaker 2"]
    assert (
        "Somebody there is known by your own name, and is a Speaker N in the note. To give them "
        'another: tapeback voices learn NOTE "Speaker N=NAME", with the N of their lines\n'
    ) in output

    learn(runner, note, "Speaker 2=Ann Smith")

    assert known() == {"Ann Smith": ["Ann", "Ann"]}
    note.unlink()
    call()
    assert who_speaks(vault_env) == [mine, "Speaker 1", "Ann Smith"]


@pytest.mark.parametrize("why", ["--no-diarize", "no speaker model"])
def test_a_side_written_down_as_one_person_teaches_no_voice(  # noqa: PLR0913 -- the fixtures
    runner, note, vault_env, known, tmp_path, monkeypatch, why
):
    """Scenario: two people under one name. Boris says more than Ann does."""
    theirs = [(2.0, 20.0, "Ann", LOUD), (20.0, 44.0, "Boris", LOUD)]
    audio = record(tmp_path / "call.wav", 44.5, [(0.0, 2.0, "Me", LOUD)], theirs)
    speech = [said((2.0, 20.0, "I will start.")), said((20.0, 44.0, "And I go on."))]
    with monkeypatch.context() as then:
        if why == "no speaker model":
            then.setattr(_nemotron, "MODEL", replace(_nemotron.MODEL, size=8))
        options = ["--no-diarize"] if why == "--no-diarize" else []
        process(runner, audio, [MINE], speech, "--with", "Ann", *options)
    assert who_speaks(vault_env) == ["You", "Ann"]

    output = learn(runner, note, learns=False)

    assert known() == {}
    recording = vault_env / "attachments" / "audio" / f"{SESSION}.wav"
    assert (
        "Not learned, Ann: somebody else speaks in their lines too, and has none of their own. If "
        "the speakers were not told apart in this note, name them in a new one: "
        f"`tapeback process {recording} --no-summarize`. If they were, learn this voice from "
        "another call.\n"
    ) in output


def test_a_note_says_how_to_write_its_summary_anew(runner, note, call):
    """Scenario: there is a summary."""
    call()
    title = "# Meeting 2026-12-26 10:30"
    summary = "\n## Summary\n\nSpeaker 1 has the numbers, and Speaker 2 the plan.\n\n---\n"
    before, _title, after = note.read_text().partition(title)
    note.write_text(remember_summary(f"{before}{summary}\n{title}{after}", len(before)))

    first = learn(runner, note, "Speaker 1=Boris", "Speaker 2=Ann")

    assert "\nBoris has the numbers, and Ann the plan.\n" in note.read_text()
    assert "summary" not in first

    second = learn(runner, note, "Boris=Boris Brown")

    assert "\nBoris Brown has the numbers, and Ann the plan.\n" in note.read_text()
    assert second.endswith(
        f"The summary was written with the old names: `tapeback summarize {note}` writes it anew, "
        "with the LLM that is set now.\n"
    )
