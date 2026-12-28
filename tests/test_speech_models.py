"""A call transcribed by GigaAM or Parakeet (ADR-024).

Acceptance: docs/spec/2026-12-27-speech-models.md. Recordings go through the CLI, ffmpeg, the
engine's own processes and the vault for real; faked are the engine and the voice detector,
where tapeback ends (tests/fake_engine: people are tones, and each says the lines a test gives).
"""

import shutil

import pytest

from tapeback.cli import cli
from tapeback.settings import get_settings
from tests import calls
from tests.calls import AGAIN, CALL, LOUD, MINE, SESSION, TWO_PEOPLE, lines, note, two_people
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_openai import reply, stt_endpoint

pytestmark = [
    pytest.mark.usefixtures("cpu_only", "nemotron"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required"),
]


@pytest.fixture(params=["gigaam-v4", "parakeet-ultra"])
def speech_model(request, monkeypatch) -> str:
    monkeypatch.setenv("TAPEBACK_STT_MODEL", request.param)
    return request.param


def process(runner, audio, *args: str):
    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION, "--no-summarize", *args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result


def test_the_note_has_the_words_and_who_said_them(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    """Scenario: the rest of the note does not notice which model it was."""
    they_say(
        monkeypatch,
        Me=["Shall we start?"],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )

    result = process(runner, two_people(tmp_path))

    assert lines(vault_env) == TWO_PEOPLE
    assert "*" not in note(vault_env).split("---")[-1].replace("**", "")
    assert "Warning" not in result.output


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("line", "language"),
    [("The report is ready.", "en"), ("Отчёт готов, deploy в пятницу.", "ru")],
)
def test_a_fresh_install_transcribes_a_call_in_russian_or_english(
    runner, vault_env, tmp_path, monkeypatch, line, language
):
    """Scenario: a fresh install transcribes a call."""
    they_say(monkeypatch, Me=[line], Ann=[line], Boris=[line])

    result = process(runner, two_people(tmp_path))

    assert "Speech model: GigaAM v4, for Russian and English" in result.output.splitlines()
    assert lines(vault_env) == [
        f"[00:00:00] **You:** {line}",
        f"[00:00:02] **Speaker 1:** {line}",
        f"[00:00:05] **Speaker 2:** {line}",
    ]
    assert f"\nlanguage: {language}\nstt_model: gigaam-v4\n" in note(vault_env)


def test_a_setting_made_for_whisper_is_named_where_it_does_nothing(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    """Somebody who moved from Whisper with a glossary has to hear that it is not used."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["Yes."], Boris=["No."])
    monkeypatch.setenv("TAPEBACK_HOTWORDS", "Kafka, Kubernetes")
    monkeypatch.setenv("TAPEBACK_BEAM_SIZE", "8")
    monkeypatch.setenv("TAPEBACK_PAUSE_THRESHOLD", "0.7")

    result = process(runner, two_people(tmp_path))

    title = {"gigaam-v4": "GigaAM v4", "parakeet-ultra": "Parakeet Ultra"}[speech_model]
    assert [line for line in result.output.splitlines() if "TAPEBACK_" in line] == [
        f"{title} does not take Whisper's settings: TAPEBACK_BEAM_SIZE, TAPEBACK_HOTWORDS"
    ]


def test_nothing_is_said_of_whispers_settings_nobody_set(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["Yes."], Boris=["No."])

    assert "TAPEBACK_" not in process(runner, two_people(tmp_path)).output


def test_quiet_words_stay_in_the_note(runner, vault_env, tmp_path, monkeypatch, speech_model):
    """The other side recorded under the level of silence, and a word of yours said under it. The
    filter is for what Whisper makes up over silence, and these models are given speech alone."""
    monkeypatch.setenv("TAPEBACK_GATE_MIC_SILENCE", "false")
    they_say(
        monkeypatch,
        Me=["One two three four five six seven eight nine ten."],
        Ann=["The report is ready."],
        Boris=["Then we ship on Friday."],
    )
    audio = record(
        tmp_path / "call.wav",
        8.5,
        [(0.0, 0.7, "Me", 0.05), (0.7, 1.0, "Me", 0.008), (1.0, 2.0, "Me", 0.05)],
        [(2.0, 5.0, "Ann", 0.002), (5.0, 8.0, "Boris", 0.002)],
    )

    result = process(runner, audio)

    assert lines(vault_env) == [
        "[00:00:00] **You:** One two three four five six seven eight nine ten.",
        "[00:00:02] **Speaker 1:** The report is ready.",
        "[00:00:05] **Speaker 2:** Then we ship on Friday.",
    ]
    assert "Warning" not in result.output


def test_a_speech_with_pauses_is_one_line(runner, vault_env, tmp_path, monkeypatch, speech_model):
    """Scenario: the rest of the note does not notice which model it was. Whisper hides the pauses
    inside its segments, and these end one at every pause: a line for each cut a speech to bits."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["First of all.", "Then this.", "The last."])
    hers = [(2.0, 4.0, "Ann", LOUD), (5.0, 7.0, "Ann", LOUD), (9.0, 11.0, "Ann", LOUD)]
    audio = record(tmp_path / "call.wav", 11.5, [(0.0, 2.0, "Me", LOUD)], hers)

    process(runner, audio)

    assert lines(vault_env)[1:] == [
        "[00:00:02] **Speaker 1:** First of all. Then this.",
        "[00:00:09] **Speaker 1:** The last.",
    ]


def test_a_reply_worded_as_a_subtitle_stays_in_the_note(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    """It is cut out of Whisper's text, which has such lines over silence; these make none up."""
    they_say(
        monkeypatch,
        Me=["Это всё?"],
        Ann=["Продолжение следует."],
        Boris=["Thanks for watching."],
    )

    process(runner, two_people(tmp_path))

    assert lines(vault_env) == [
        "[00:00:00] **You:** Это всё?",
        "[00:00:02] **Speaker 1:** Продолжение следует.",
        "[00:00:05] **Speaker 2:** Thanks for watching.",
    ]


@pytest.mark.default_model
def test_an_option_makes_the_note_again_with_another_model(
    runner, vault_env, tmp_path, monkeypatch
):
    """Scenario: the note came out badly."""
    they_say(monkeypatch, Me=["Shall we start?"], Ann=["The report is red."], Boris=["Then."])
    process(runner, two_people(tmp_path))
    badly = note(vault_env)
    recording = vault_env / "attachments" / "audio" / f"{SESSION}.wav"

    calls.process(runner, recording, [MINE], CALL, "--model", "large-v3-turbo")

    assert lines(vault_env, AGAIN) == TWO_PEOPLE
    assert "\nstt_model: large-v3-turbo\n" in note(vault_env, AGAIN)
    assert note(vault_env) == badly
    assert get_settings().stt_model == "gigaam-v4"


def test_the_option_comes_before_the_setting(runner, vault_env, tmp_path, monkeypatch):
    """Even one that is refused by itself: GigaAM knows no German."""
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("TAPEBACK_LANGUAGE", "de")
    they_say(monkeypatch, Me=["Ja."], Ann=["Gut."], Boris=["Genau."])

    process(runner, two_people(tmp_path), "--model", "parakeet-ultra")

    assert "\nlanguage: de\nstt_model: parakeet-ultra\n" in note(vault_env)


def test_with_the_cloud_the_option_names_its_model(runner, vault_env, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "whisper-1")

    with stt_endpoint(monkeypatch, [reply("The report is ready."), reply("Good.")]) as uploads:
        process(runner, two_people(tmp_path), "--model", "gpt-transcribe")

    assert [fields["model"] for _, fields in uploads] == [[b"gpt-transcribe"]] * 2
    assert "\nstt_model: gpt-transcribe\n" in note(vault_env)


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        (
            "LANGUAGE=auto gigaam",
            "gigaam is no speech model tapeback knows; TAPEBACK_STT_MODEL takes gigaam-v4 (Russian "
            "and English), parakeet-ultra (25 European languages) or one of Whisper's (100 "
            "languages): large-v3-turbo, turbo, large, large-v3, large-v2, large-v1, "
            "distil-large-v3.5, distil-large-v3, distil-large-v2, medium, medium.en, "
            "distil-medium.en, small, small.en, distil-small.en, base, base.en, tiny, tiny.en",
        ),
        (
            "LANGUAGE=de gigaam-v4",
            "GigaAM v4 knows Russian and English, not TAPEBACK_LANGUAGE=de; take parakeet-ultra "
            "or large-v3-turbo",
        ),
        (
            "STT_BACKEND=openai gigaam-v4",
            "Unsupported OpenAI STT model 'gigaam-v4'. Supported: whisper-1, gpt-transcribe, "
            "gpt-4o-transcribe-diarize",
        ),
    ],
    ids=["no such name", "GigaAM, German", "a local one for the cloud"],
)
def test_a_model_the_option_cannot_name_is_refused_before_any_work(
    runner, vault_env, tmp_path, monkeypatch, asked, why
):
    setting, model = asked.split()
    monkeypatch.setenv(*f"TAPEBACK_{setting}".split("="))

    result = runner.invoke(cli, ["process", str(two_people(tmp_path)), "--model", model])

    assert (result.exit_code, result.output) == (1, f"Error: {why}\n")
    assert list(vault_env.iterdir()) == []
