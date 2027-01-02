"""A call transcribed by GigaAM or Parakeet (ADR-024).

Acceptance: docs/spec/2026-12-27-speech-models.md. Recordings go through the CLI, ffmpeg, the
engine's own processes and the vault for real; faked are the engine and the voice detector,
where tapeback ends (tests/fake_engine: people are tones, and each says the lines a test gives).
"""

import shlex
import shutil

import pytest
from httpx import ReadTimeout

from tapeback import cli_setup
from tapeback.cli import cli
from tapeback.settings import get_settings
from tapeback.summarizer import extract_transcript_from_markdown
from tests import calls
from tests.calls import AGAIN, CALL, LOUD, MINE, SESSION, TWO_PEOPLE, lines, note, two_people
from tests.fake_engine import they_say
from tests.fake_engine.tones import record
from tests.fake_hub import hub
from tests.fake_openai import reply, stt_endpoint
from tests.fixtures import REPO_ROOT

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
    """Both sides are recorded under the level of silence, all of them or a word. That level is for
    what Whisper makes up over silence, and these models are given speech alone."""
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


# What GigaAM made of a German sentence, each word more or less as it sounds.
NONSENSE = "Wir haben gestern lange geredet und dann doch keine richtige Lösung gefunden " * 5


@pytest.mark.default_model
def test_a_call_in_a_language_nobody_named_says_so(runner, vault_env, tmp_path, monkeypatch):
    """Scenario: a call in a language nobody named. The notice stays out of the summary."""
    they_say(monkeypatch, Me=["Ja."], Ann=[NONSENSE], Boris=["Genau."])
    audio = two_people(tmp_path)

    result = process(runner, audio, "--with", "Anna Schmidt", "--diarize-mic")

    neither = "This reads like neither Russian nor English, the languages GigaAM v4 knows"
    assert f"Warning: {neither}: the note says how to make it again." in result.output
    text = note(vault_env)
    assert "\nlanguage: unknown\n" in text
    assert (
        f"\n> [!warning] {neither}. Parakeet Ultra knows 25 European languages; Whisper knows 100: "
        "for it take --model large-v3-turbo. To try again, run `tapeback process "
        f"attachments/audio/{SESSION}.wav --model parakeet-ultra --with 'Anna Schmidt' "
        "--diarize-mic --no-summarize` in the vault.\n"
    ) in text
    assert "warning" not in extract_transcript_from_markdown(text)


@pytest.mark.parametrize(
    ("channels", "says"),
    [
        ([[(0.0, 3.0, "Ann", LOUD)]], NONSENSE),
        ([[(0.0, 24.0, "Ann", LOUD), (30.0, 36.0, "Ann", LOUD)]], "Ja."),
        ([[(0.0, 15.0, "Me", LOUD)], [(16.0, 31.0, "Ann", LOUD)]], "Ja."),
    ],
    ids=["a memo", "a memo of next to no words", "a call of next to no words on both sides"],
)
@pytest.mark.default_model
def test_other_recordings_in_such_a_language_say_so_too(
    runner, vault_env, tmp_path, monkeypatch, channels, says
):
    they_say(monkeypatch, Me=[says], Ann=[says, says])

    result = process(runner, record(tmp_path / "talk.wav", 37.0, *channels))

    assert "Warning: This reads like neither Russian nor English" in result.output
    assert "\nlanguage: unknown\n" in note(vault_env)


@pytest.mark.parametrize(
    ("refused", "kept"),
    [([], ""), (["--no-summarize", "--no-diarize"], " --no-diarize --no-summarize")],
)
@pytest.mark.default_model
def test_the_command_in_the_note_refuses_what_the_run_did(
    runner, vault_env, tmp_path, monkeypatch, refused, kept
):
    """Without the second a transcript kept from the LLM would reach it at the next run."""
    they_say(monkeypatch, Me=["Ja."], Ann=[NONSENSE], Boris=["Genau."])
    audio = two_people(tmp_path)

    result = runner.invoke(cli, ["process", str(audio), "--name", SESSION, *refused])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert f"{SESSION}.wav --model parakeet-ultra{kept}` in the vault." in note(vault_env)


@pytest.mark.parametrize(
    "chosen", ["STT_MODEL=parakeet-ultra", "STT_MODEL=gigaam-v4 LANGUAGE=en", "LANGUAGE=de"]
)
@pytest.mark.default_model
def test_a_language_somebody_named_is_not_doubted(runner, vault_env, tmp_path, monkeypatch, chosen):
    """Nor can the words tell Parakeet's languages apart."""
    for setting in chosen.split():
        monkeypatch.setenv(*f"TAPEBACK_{setting}".split("="))
    they_say(monkeypatch, Me=["Ja."], Ann=[NONSENSE], Boris=["Genau."])

    result = process(runner, two_people(tmp_path))

    assert "Warning" not in result.output
    assert "[!warning]" not in note(vault_env)


@pytest.mark.default_model
def test_the_command_in_such_a_note_makes_it_again(runner, vault_env, tmp_path, monkeypatch):
    they_say(monkeypatch, Me=["Ja."], Ann=[NONSENSE])
    mine, hers = [(0.0, 2.0, "Me", LOUD)], [(2.0, 5.0, "Ann", LOUD)]
    process(runner, record(tmp_path / "call.wav", 5.5, mine, hers), "--with", "Anna Schmidt")
    command = note(vault_env).split("run `tapeback ")[1].split("`")[0]
    they_say(monkeypatch, Me=["Fangen wir an?"], Ann=["Der Bericht ist fertig."])
    monkeypatch.chdir(vault_env)

    result = runner.invoke(cli, shlex.split(command))

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Speech model: Parakeet Ultra, for 25 European languages" in result.output.splitlines()
    assert lines(vault_env, AGAIN) == [
        "[00:00:00] **You:** Fangen wir an?",
        "[00:00:02] **Anna Schmidt:** Der Bericht ist fertig.",
    ]
    assert "[!warning]" not in note(vault_env, AGAIN)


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


@pytest.mark.default_model
def test_the_model_picked_in_setup_transcribes_the_next_call(
    runner, vault_env, real_env_files, tmp_path, monkeypatch
):
    """Scenario: the model is picked in setup."""
    monkeypatch.setattr(cli_setup, "_stdin_is_terminal", lambda: True)
    setup = runner.invoke(cli, ["setup"], input="2\n\n\n")
    assert setup.exit_code == 0, setup.output
    they_say(monkeypatch, Me=["Ja."], Ann=["Gut."], Boris=["Genau."])

    process(runner, two_people(tmp_path))

    assert "\nstt_model: parakeet-ultra\n" in note(vault_env)


def test_a_run_that_broke_off_is_picked_up_where_it_did(
    runner, vault_env, tmp_path, monkeypatch, speech_model
):
    """Scenario: an interrupted run is picked up. The engine fails on whoever it is given no words
    for, so a side that should come from the cache cannot be heard again unnoticed."""
    audio = two_people(tmp_path)
    mine = {"Me": ["Shall we start?"]}
    theirs = {"Ann": ["The report is ready."], "Boris": ["Then we ship on Friday."]}
    other_model = {"gigaam-v4": "parakeet-ultra", "parakeet-ultra": "gigaam-v4"}[speech_model]
    command = ["process", str(audio), "--name", SESSION, "--no-summarize"]
    they_say(monkeypatch, **theirs)
    assert runner.invoke(cli, command).exit_code == 1
    they_say(monkeypatch, **mine)

    result = process(runner, audio)

    assert "Reusing the 'transcribe monitor' result from an earlier run." in result.output
    assert lines(vault_env) == TWO_PEOPLE
    assert runner.invoke(cli, [*command, "--model", other_model]).exit_code == 1

    they_say(monkeypatch, **mine, **theirs)
    result = process(runner, audio, "--model", other_model)

    assert "Reusing" not in result.output
    assert f"\nstt_model: {other_model}\n" in note(vault_env, AGAIN)
    assert lines(vault_env, AGAIN) == TWO_PEOPLE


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
    ("failure", "why"),
    [
        ("offline", "the speech model could not be downloaded from huggingface.co (ReadTimeout)"),
        ("fails", "the engine ended with code 1: "),
        ("whisper offline", "the speech model tiny could not be downloaded from huggingface.co ("),
    ],
)
def test_a_model_that_cannot_run_is_told_in_a_line_and_not_in_a_traceback(
    runner, vault_env, tmp_path, monkeypatch, failure, why
):
    monkeypatch.setenv("TAPEBACK_STT_MODEL", "gigaam-v4")
    if failure == "offline":
        hub(monkeypatch, tmp_path, cached=False, down=ReadTimeout("no answer"))
    elif failure == "fails":
        monkeypatch.setenv("FAKE_ENGINE", failure)
    else:  # in a process of its own, which reads the environment
        monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT / "src"))  # without the fakes
        monkeypatch.setenv("TAPEBACK_STT_MODEL", "tiny")
        monkeypatch.setenv("TAPEBACK_ISOLATE_TRANSCRIPTION", "true")
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-models"))

    result = runner.invoke(cli, ["process", str(two_people(tmp_path))])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.output.splitlines()[-1].startswith(f"Error: {why}")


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
            "or large-v3-turbo in `tapeback setup`",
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
