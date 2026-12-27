"""The voices of the speakers Nemotron finds: known, learned, or not to be had (ADR-021, ADR-023).

Recordings go through the CLI as in tests/test_nemotron.py.
"""

import json
import shutil
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest

from tapeback._models import ModelUnavailable
from tapeback.cli import cli
from tapeback.voice_profiles import load_profiles, profiles_path
from tests.calls import (
    LONG_CALL,
    LOUD,
    MINE,
    SESSION,
    know_ann,
    lines,
    process,
    said,
    two_long_speeches,
    voice,
)
from tests.fake_engine.tones import record
from tests.fake_hub import hub

pytestmark = [
    pytest.mark.usefixtures("cpu_only"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


def test_a_voice_learned_before_the_change_is_still_known(runner, vault_env, nemotron, tmp_path):
    """Scenario: a profile file the previous version wrote names the person, and stays as it is."""
    path = know_ann(tmp_path)
    before = path.read_bytes()

    result = process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)

    assert lines(vault_env) == [
        "[00:00:00] **You:** Shall we start?",
        "[00:00:02] **Speaker 1:** I will start with the numbers.",
        "[00:00:20] **Ann:** And I with the plan.",
    ]
    assert "Voice profiles: SPEAKER_00 0.00, SPEAKER_01 1.00 known" in result.output
    assert path.read_bytes() == before


def test_a_known_voice_that_says_little_leaves_its_name_to_nobody(
    runner, vault_env, nemotron, tmp_path
):
    """Ann passes the phone on. Under a twentieth of the speech is hers, so Boris is the only
    speaker there, and tapeback knows that he is not Ann."""
    know_ann(tmp_path)
    theirs = [(2.0, 8.5, "Ann", LOUD), (8.5, 135.0, "Boris", LOUD)]
    audio = record(tmp_path / "call.wav", 135.5, [(0.0, 2.0, "Me", LOUD)], theirs, rate=16000)
    speech = said((2.0, 8.5, "Here he is."), (8.5, 135.0, "Good morning."))

    process(runner, audio, [MINE], [speech], "--with", "Ann")

    assert lines(vault_env)[1:] == [
        "[00:00:02] **Ann:** Here he is.",
        "[00:00:08] **Speaker 1:** Good morning.",
    ]


def test_both_models_come_from_the_cache_at_their_revisions(runner, vault_env, nemotron, tmp_path):
    process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)

    assert nemotron[1:] == [
        (
            "Wespeaker/wespeaker-voxceleb-resnet34-LM",
            "voxceleb_resnet34_LM.onnx",
            "f0c48c298fd835726c27956a5d617bad7115627e",
            True,
        )
    ]


def test_the_first_run_downloads_both_models_and_says_so(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    hub(monkeypatch, tmp_path / "hub" / "model.gguf", cached=False)

    result = process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)

    assert [line for line in result.output.splitlines() if line.startswith("Downloading")] == [
        "Downloading the speaker model Nemotron-3-Diarization-Q8_0.gguf (0 MiB), once...",
        "Downloading the voice model voxceleb_resnet34_LM.onnx (0 MiB), once...",
    ]
    assert [line.split("**")[1] for line in lines(vault_env)] == [
        *("You:", "Speaker 1:", "Speaker 2:")
    ]


def test_a_voice_learned_from_a_note_is_named_in_the_next(runner, vault_env, nemotron, tmp_path):
    path = know_ann(tmp_path)
    process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)
    note = vault_env / "meetings" / f"{SESSION}.md"

    learned = runner.invoke(cli, ["voices", "learn", str(note), "Speaker 1=Boris"])

    assert learned.exit_code == 0, learned.output + repr(learned.exception)
    assert "Learned Boris's voice." in learned.output
    assert [p.name for p in load_profiles()] == ["Ann", "Boris"]
    # Written again, the file names the model that made the voices, old ones included.
    assert json.loads(path.read_text())["model"] == "Wespeaker/wespeaker-voxceleb-resnet34-LM"
    note.unlink()
    process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)
    assert lines(vault_env)[1:] == [
        "[00:00:02] **Boris:** I will start with the numbers.",
        "[00:00:20] **Ann:** And I with the plan.",
    ]


@pytest.mark.parametrize("kind", ["wav", "flac"])
def test_a_voice_is_learned_from_a_file_of_one_channel(runner, vault_env, nemotron, tmp_path, kind):
    """There is no other channel to tell the user's echo by, and a FLAC is no WAV at all."""
    speech = [(0.0, 18.0, "Ann", LOUD), (18.0, 36.0, "Boris", LOUD)]
    memo = record(tmp_path / "memo.wav", 36.5, speech)
    if kind == "flac":
        memo = memo.with_suffix(".flac")
        subprocess.run(["ffmpeg", "-v", "error", "-i", tmp_path / "memo.wav", memo], check=True)
    process(runner, memo, [], [said((0.0, 18.0, "Numbers.")), said((18.0, 36.0, "Plans."))])
    note = vault_env / "meetings" / f"{SESSION}.md"

    learned = runner.invoke(cli, ["voices", "learn", str(note), "Speaker 1=Ann"])

    assert learned.exit_code == 0, learned.output + repr(learned.exception)
    (ann,) = load_profiles()
    assert float(np.dot(ann.samples[0].vector, voice("Ann", tmp_path))) > 0.99


def test_one_person_under_two_labels_is_one_speaker(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    """The engine gave Ann a second label halfway through; it is one voice all the same."""
    monkeypatch.setenv("FAKE_ENGINE", "two labels")
    audio = record(
        tmp_path / "memo.wav", 38.5, [(0.0, 18.0, "Ann", LOUD), (20.0, 38.0, "Ann", LOUD)]
    )

    process(runner, audio, [], [said((0.0, 18.0, "Numbers.")), said((20.0, 38.0, "Plans."))])

    assert lines(vault_env) == [
        "[00:00:00] **Speaker 1:** Numbers.",
        "[00:00:20] **Speaker 1:** Plans.",
    ]


@pytest.mark.parametrize(
    ("seconds", "why"),
    [
        (3, "they spoke too little by themselves for a voice"),
        (
            10,
            "their voice is made of 10 s of speech with nobody else talking, and a voice to "
            "remember takes 15",
        ),
    ],
)
def test_scraps_of_speech_teach_no_voice(runner, vault_env, nemotron, tmp_path, seconds, why):
    """Enough to tell a speaker, not enough to remember a person by."""
    end = 2.0 + seconds
    audio = record(
        tmp_path / "call.wav", end + 0.5, [(0.0, 2.0, "Me", LOUD)], [(2.0, end, "Ann", LOUD)]
    )
    process(runner, audio, [MINE], [said((2.0, end, "The report is ready."))])
    note = vault_env / "meetings" / f"{SESSION}.md"

    learned = runner.invoke(cli, ["voices", "learn", str(note), "Speaker 1=Ann"])

    assert learned.exit_code == 1
    assert f"Not learned, Ann: {why}." in learned.output
    assert not profiles_path().exists()


def test_without_the_voice_model_speakers_are_told_apart_but_not_named(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    know_ann(tmp_path)
    missing = Mock(side_effect=ModelUnavailable("no voice model"))
    monkeypatch.setattr("tapeback._voice.pinned_file", missing)

    result = process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)

    assert lines(vault_env)[1:] == [
        "[00:00:02] **Speaker 1:** I will start with the numbers.",
        "[00:00:20] **Speaker 2:** And I with the plan.",
    ]
    assert "Warning: speakers are not compared by voice: no voice model." in result.output


def test_whatever_breaks_the_voice_model_the_speakers_are_told_apart(
    runner, vault_env, nemotron, tmp_path, monkeypatch
):
    refused = Mock(side_effect=NotImplementedError())  # an error without a message
    monkeypatch.setattr("tapeback._voice.onnxruntime.InferenceSession", refused)

    result = process(runner, two_long_speeches(tmp_path), [MINE], LONG_CALL)

    assert [line.split("**")[1] for line in lines(vault_env)] == [
        *("You:", "Speaker 1:", "Speaker 2:")
    ]
    assert "speakers are not compared by voice: NotImplementedError." in result.output
