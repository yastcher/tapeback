"""`tapeback voices learn` where a name or a voice may be somebody else's, and what it advises.

Rules: docs/spec/2027-01-02-whose-voice-a-name-is.md. People are tones, as in tests/calls.py.
"""

import re
import shlex
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tapeback.cli import cli
from tapeback.voice_profiles import load_profiles, profiles_path
from tests.calls import AGAIN, LOUD, MINE, SESSION, lines, process, said, voice
from tests.fake_engine.tones import record
from tests.fixtures import mock_whisper_by_channel

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]
ME = [(0.0, 2.0, "Me", LOUD)]


@pytest.fixture
def notes(vault_env) -> Path:
    return vault_env / "meetings"


@pytest.fixture
def learn(runner, notes):
    def learn(name: str, *renames: str, learns: bool = True) -> str:
        result = runner.invoke(cli, ["voices", "learn", str(notes / f"{name}.md"), *renames])
        assert result.exit_code == (0 if learns else 1), result.output + repr(result.exception)
        return result.output

    return learn


def known(tmp_path) -> dict[str, list[str]]:
    """Everyone in the profiles, and whose voices are kept as theirs."""
    voices = {who: voice(who, tmp_path) for who in ("Ann", "Boris")}
    return {
        profile.name: [
            max(voices, key=lambda who: float(np.dot(voices[who], sample.vector)))
            for sample in profile.samples
        ]
        for profile in load_profiles()
    }


@pytest.fixture
def two_notes(runner, vault_env, nemotron, tmp_path):
    """Ann, Boris and Ann again; and another model that has missed what Ann said first, so that she
    is Speaker 1 in one note and Speaker 2 in the other."""
    theirs = [(2.0, 20.0, "Ann", LOUD), (20.0, 38.0, "Boris", LOUD), (38.0, 56.0, "Ann", LOUD)]
    first = said((2.0, 20.0, "I am Ann."))
    rest = [said((20.0, 38.0, "I am Boris.")), said((38.0, 56.0, "Ann again."))]
    process(runner, record(tmp_path / "call.wav", 56.5, ME, theirs), [MINE], [first, *rest])
    kept = vault_env / "attachments" / "audio" / f"{SESSION}.wav"
    process(runner, kept, [MINE], rest, "--model", "small")


@pytest.mark.usefixtures("two_notes")
@pytest.mark.parametrize("typed", ["Speaker 1=Ann", "Speaker 2=Boris"])
def test_a_number_of_another_note_changes_nobodys_voice(learn, tmp_path, typed):
    learn(SESSION, "Speaker 1=Ann")

    learn(AGAIN, typed, learns=False)

    assert known(tmp_path) == {"Ann": ["Ann"]}


def _standup(runner, tmp_path, first: str, second: str, seconds: float) -> None:
    half = (seconds - 2) / 2
    theirs = [(2.0, 2 + half, first, LOUD), (2 + half, seconds, second, LOUD)]
    audio = record(tmp_path / f"{first}.wav", seconds + 0.5, ME, theirs)
    words = [said((2.0, 2 + half, "Here.")), said((2 + half, seconds, "And here."))]
    with patch(
        "tapeback._whisper.WhisperModel", return_value=mock_whisper_by_channel([MINE], words)
    ):
        result = runner.invoke(cli, ["process", str(audio), "--name", "standup"])
    assert result.exit_code == 0, result.output


def test_a_note_does_not_learn_from_the_recording_that_has_taken_its_name(
    runner, vault_env, tmp_path, learn
):
    recording = vault_env / "attachments" / "audio" / "standup.wav"
    _standup(runner, tmp_path, "Ann", "Boris", seconds=38.0)
    recording.unlink()
    _standup(runner, tmp_path, "Boris", "Ann", seconds=41.0)

    output = learn("standup", "Speaker 1=Ann", learns=False)

    assert output == (
        f"Error: {recording} is another recording: it lasts 0:00:41, and the one this note was "
        "made of 0:00:38.\n"
    )
    learn("standup_1", "Speaker 1=Boris")
    assert known(tmp_path) == {"Boris": ["Boris"]}


def test_beside_a_voice_without_words_hers_is_learned_from_another_call(
    runner, tmp_path, learn, vault_env
):
    """A radio, or somebody who speaks under her number. The name is put in all the same."""
    theirs = [(2.0, 22.0, "Ann", LOUD), (22.0, 26.0, "Boris", LOUD), (26.0, 44.0, "Ann", LOUD)]
    speech = [said((2.0, 22.0, "The numbers.")), said((26.0, 44.0, "And the plan."))]
    audio = record(tmp_path / "call.wav", 44.5, ME, theirs)
    advice = process(runner, audio, [MINE], speech, "--with", "Ann").output

    output = learn(SESSION, "Speaker 1=Ann", learns=False)

    assert 'To name Speaker 1: tapeback voices learn NOTE "Speaker 1=NAME"\n' in advice
    recording = vault_env / "attachments" / "audio" / f"{SESSION}.wav"
    assert (
        "Not learned, Ann: somebody else speaks in their lines too, and has none of their own. If "
        "the speakers were not told apart in this note, name them in a new one: "
        f"`tapeback process {recording} --no-summarize`. If they were, learn this voice from "
        "another call.\n"
    ) in output
    assert {line.split("**")[1] for line in lines(vault_env)} == {"You:", "Ann:"}
    assert known(tmp_path) == {}


def test_the_command_for_two_under_one_name_tells_them_apart_and_sends_nothing(
    runner, vault_env, tmp_path, learn, llm_endpoint, monkeypatch
):
    """Diarization is off in the settings, and the summary was refused on the command line."""
    for name, value in {
        "DIARIZE": "false",
        "LLM_PROVIDER": "openai_compatible",
        "LLM_BASE_URL": llm_endpoint.url,
        "LLM_MODEL": "qwen",
    }.items():
        monkeypatch.setenv(f"TAPEBACK_{name}", value)
    theirs = [(2.0, 20.0, "Ann", LOUD), (20.0, 44.0, "Boris", LOUD)]
    speech = [said((2.0, 20.0, "I will start.")), said((20.0, 44.0, "And I go on."))]
    audio = record(tmp_path / "call.wav", 44.5, ME, theirs)
    process(runner, audio, [MINE], speech, "--with", "Ann")

    (command,) = re.findall(r"`(TAPEBACK_DIARIZE=true tapeback .+)`", learn(SESSION, learns=False))

    setting, _, *arguments = shlex.split(command)
    with patch(
        "tapeback._whisper.WhisperModel", return_value=mock_whisper_by_channel([MINE], speech)
    ):
        result = runner.invoke(cli, arguments, env=dict([setting.split("=")]))
    assert result.exit_code == 0, result.output
    assert [line.split("**")[1] for line in lines(vault_env, AGAIN)] == [
        "You:",
        "Speaker 1:",
        "Speaker 2:",
    ]
    assert llm_endpoint.requests == []


@pytest.mark.usefixtures("two_notes")
def test_an_older_note_takes_nothing_back_when_somebody_else_is_named_in_it(learn, notes, tmp_path):
    """Ana was put right in the other one."""
    learn(SESSION, "Speaker 1=Ana")
    older = notes / f"{AGAIN}.md"
    older.write_text(older.read_text().replace("**Speaker 2:**", "**Ana:**"))
    learn(SESSION, "Ana=Anna")

    learn(AGAIN, "Speaker 1=Boris")

    assert known(tmp_path) == {"Anna": ["Ann"], "Boris": ["Boris"]}


@pytest.mark.usefixtures("two_notes")
def test_another_person_of_my_name_gets_theirs_in_a_note_made_before_i_took_it(
    learn, notes, tmp_path, monkeypatch
):
    learn(SESSION, "Speaker 1=Ann")
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Ann")

    learn(SESSION, "Ann=Ann Smith")

    assert "**Ann Smith:** I am Ann." in (notes / f"{SESSION}.md").read_text()
    assert known(tmp_path) == {"Ann Smith": ["Ann"]}


@pytest.mark.usefixtures("two_notes")
def test_two_unlike_voices_typed_one_name_are_learned_as_nobody(learn, tmp_path):
    output = learn(SESSION, "Speaker 1=Ann", "Speaker 2=Ann", learns=False)

    assert output.count("Ann would be two people in the note.") == 2
    assert known(tmp_path) == {}


@pytest.mark.usefixtures("two_notes")
def test_one_label_is_not_given_two_names(learn, tmp_path):
    output = learn(SESSION, "Speaker 1=Ann", "Speaker 1=Boris", learns=False)

    assert output == "Error: 'Speaker 1' is given two names.\n"


@pytest.mark.usefixtures("two_notes")
def test_profiles_that_cannot_be_read_are_refused_before_the_work(learn):
    profiles_path().parent.mkdir(parents=True)
    profiles_path().write_text("{")

    with patch("tapeback.pipeline.voices_of_recording") as diarized:
        learn(SESSION, "Speaker 1=Ann", learns=False)

    diarized.assert_not_called()


@pytest.mark.usefixtures("two_notes")
def test_two_notes_of_a_recording_teach_a_voice_once(learn, tmp_path):
    learn(SESSION, "Speaker 1=Ann")

    learn(AGAIN, "Speaker 2=Ann")

    assert known(tmp_path) == {"Ann": ["Ann"]}


def test_my_word_in_the_middle_of_a_long_speech_is_not_somebody_elses(runner, tmp_path, learn):
    """Nothing of what she says after it was understood, and the line that hears it is mine."""
    mine = [*ME, (20.0, 20.5, "Me", LOUD)]
    audio = record(tmp_path / "call.wav", 48.5, mine, [(2.0, 48.0, "Ann", LOUD)])
    speech = [said((2.0, 19.0, "The numbers."))]
    process(runner, audio, [MINE, said((20.0, 20.5, "Yes."))], speech)

    learn(SESSION, "Speaker 1=Ann")

    assert known(tmp_path) == {"Ann": ["Ann"]}


@pytest.mark.usefixtures("two_notes")
def test_lines_of_another_call_quoted_above_are_nobody_here(learn, notes, tmp_path):
    note = notes / f"{SESSION}.md"
    zoe = "[00:00:00] **Zoe:** The budget is mine.\n\n[01:00:00] **Zoe:** And that is all.\n\n"
    note.write_text(note.read_text().replace("# Meeting ", f"{zoe}# Meeting ", 1))

    learn(SESSION, "Speaker 1=Ann")

    assert known(tmp_path) == {"Ann": ["Ann"]}
    assert zoe in note.read_text()


@pytest.mark.usefixtures("two_notes")
def test_a_note_of_0_9_is_read_by_its_half_with_the_speakers(notes, learn, tmp_path):
    """It had the transcript twice, the other side as Other first."""
    note = notes / f"{SESSION}.md"
    head, rule, spoken = note.read_text().rpartition("\n---\n\n")
    raw = re.sub(r"\*\*Speaker \d:\*\*", "**Other:**", spoken)
    note.write_text(
        f"{head}{rule}## Transcript\n\n{raw}\n---\n\n## Diarized Transcript\n\n{spoken}"
    )

    learn(SESSION, "Speaker 1=Ann", "Speaker 2=Boris")

    assert known(tmp_path) == {"Ann": ["Ann"], "Boris": ["Boris"]}


COMPOSED, IN_PARTS = "Jos\u00e9 P\u00e9rez", "Jose\u0301\u00a0Pe\u0301rez"  # one name to the eye


@pytest.mark.usefixtures("two_notes")
def test_a_name_is_one_however_its_letters_came(runner, learn, notes, tmp_path):
    learn(SESSION, f"Speaker 1={IN_PARTS}", "Speaker 2=Boris")
    assert known(tmp_path) == {COMPOSED: ["Ann"], "Boris": ["Boris"]}
    first = notes / f"{SESSION}.md"
    assert f"**{COMPOSED}:** I am Ann." in first.read_text()

    first.write_text(first.read_text().replace(COMPOSED, IN_PARTS))
    learn(SESSION, f"{COMPOSED}=Ann")
    assert known(tmp_path) == {"Ann": ["Ann"], "Boris": ["Boris"]}

    learn(SESSION, f"Ann={COMPOSED}")
    forgotten = runner.invoke(cli, ["voices", "forget", IN_PARTS])
    assert (forgotten.exit_code, forgotten.output) == (0, f"Forgot {COMPOSED}.\n")
