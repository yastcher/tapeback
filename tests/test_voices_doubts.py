"""`tapeback voices learn` where a name or a voice may be somebody else's, and what it advises.

Rules: docs/spec/2027-01-02-whose-voice-a-name-is.md. People are tones, as in tests/calls.py.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from tapeback.cli import cli
from tapeback.voice_profiles import load_profiles
from tests.calls import LOUD, MINE, SESSION, process, said, voice
from tests.fake_engine.tones import record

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
