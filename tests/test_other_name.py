"""`--with NAME`: the other side of a one-on-one call, named in advance (ADR-021).

Recorded and processed the way a user does it; faked is only what sits outside tapeback:
`parecord`, the Whisper model, pyannote's output and the user's Ctrl+C. The names are
made up. Acceptance: docs/spec/2026-12-26-name-the-other-side.md.
"""

import os
import shutil
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from tapeback.cli import cli
from tapeback.models import VoiceProfile, VoiceSample
from tapeback.settings import Settings
from tapeback.voice_profiles import save_profiles
from tests.fake_pyannote import pyannote_output
from tests.fixtures import (
    create_mono_wav,
    create_stereo_wav_segments,
    mock_whisper_by_channel,
    requires_pyannote,
)

pytestmark = pytest.mark.usefixtures("cpu_only")

SESSION = "2026-10-06_10-30-00"
QUIET_RUN = ["--no-diarize", "--no-summarize", "--no-live"]
A, B, C, LIKE_A = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_03"
NO_VOICE = "SPEAKER_04"  # pyannote gave it no embedding
A_AFAR = "SPEAKER_05"  # A over another service: 0.7 to A
VOICES = {
    A: [1.0, 0.0, 0.0],
    B: [0.0, 1.0, 0.0],
    C: [0.0, 0.0, 1.0],
    LIKE_A: [0.56, 0.586, 0.586],
    A_AFAR: [0.7, 0.714, 0.0],
}
ALONE = [(1.0, 6.0, A)]
A_GUEST = [(1.0, 3.0, A), (3.0, 4.0, B), (4.0, 6.0, A)]
LIKE_HIM = [(1.0, 3.0, A), (3.0, 4.0, LIKE_A), (4.0, 6.0, A)]
HER_BYE = [(1.0, 5.8, NO_VOICE), (5.8, 6.0, B)]
ASKS = (1.0, 3.0, "Shall we ship on Friday?")
YES = (3.0, 4.0, "Yes, we do.")
AGREED = (4.0, 6.0, "Then it is agreed.")
WORDS = [
    *[(1.0, 1.5, "Shall"), (1.5, 2.0, "we"), (2.0, 3.0, "ship?"), (3.1, 3.7, "Yes.")],
    *[(3.9, 4.6, "Then"), (4.6, 5.2, "it"), (5.2, 6.0, "is.")],
]
NOT_USED = "\nThe name given for the other side is not used: "
TO_NAME = ' To name Speaker 1 and save their voice: tapeback voices learn NOTE "Speaker 1=NAME"\n'
TWO_VOICES = f"{NOT_USED}more than one voice there.{TO_NAME}"
NOT_TO_SAVE = ' To name Speaker 1: tapeback voices learn NOTE "Speaker 1=NAME"\n'
UNSURE = f"{NOT_USED}some of the speech there may be somebody else's.{NOT_TO_SAVE}"
NOT_HERS = f"{NOT_USED}the voice there is nothing like the one you know by that name.{TO_NAME}"
ANOTHERS = f"{NOT_USED}the voice there is more like one you know by another name.{TO_NAME}"
SILENT = f"{NOT_USED}no line of the note is theirs.\n"
ANOTHER_NAME = f"{NOT_USED}your voice profiles name that side already.\n"
NOBODY = f"{NOT_USED}nobody there says a word in the note.\n"
REASONS = (TWO_VOICES, UNSURE, NOT_HERS, ANOTHERS, SILENT, ANOTHER_NAME, NOBODY)


def _meeting():
    return mock_whisper_by_channel(
        mic_segments=[(0.0, 2.0, "I will send the report.")],
        monitor_segments=[(2.0, 4.0, "Thanks, see you Friday.")],
    )


def _note(vault: Path) -> str:
    return (vault / "meetings" / f"{SESSION}.md").read_text()


def _run_records() -> str:
    runs = Path(os.environ["XDG_DATA_HOME"]) / "tapeback" / "runs"
    records = [path.read_text() for path in runs.glob("*.json")]
    assert len(records) == 1
    return records[0]


def test_a_call_recorded_with_a_name_gives_it_to_the_other_side(
    runner, vault_env, fake_parecord, ctrl_c_while_recording
):
    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(cli, ["start", SESSION, "--with", "Ann", *QUIET_RUN])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert _note(vault_env).endswith(
        "[00:00:00] **You:** I will send the report.\n\n"
        "[00:00:02] **Ann:** Thanks, see you Friday.\n"
    )
    assert "Ann" not in result.output
    assert "Ann" not in _run_records()


def test_a_stop_from_another_terminal_keeps_the_name(
    runner, vault_env, fake_parecord, recording_started, monkeypatch
):
    """The stop reads its own settings, which know nothing of the start's --with."""
    monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")
    recording_started(SESSION, other_name="Ann")

    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "[00:00:02] **Ann:** Thanks, see you Friday." in _note(vault_env)


@pytest.mark.parametrize(
    "names", [{}, {"your_name": "Mira", "other_name": "Boris"}], ids=["none", "both"]
)
def test_a_stop_in_a_terminal_with_names_of_its_own_leaves_the_recordings(
    runner, vault_env, recording_started, monkeypatch, names
):
    """Its own would name a stranger, or put one name on both sides."""
    recording_started(SESSION, **names)
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Boris")
    monkeypatch.setenv("TAPEBACK_OTHER_NAME", "Ann")
    monkeypatch.setenv("TAPEBACK_DIARIZE", "false")
    monkeypatch.setenv("TAPEBACK_SUMMARIZE", "false")

    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(cli, ["stop"])

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert _note(vault_env).endswith(
        f"[00:00:00] **{names.get('your_name', 'You')}:** I will send the report.\n\n"
        f"[00:00:02] **{names.get('other_name', 'Other')}:** Thanks, see you Friday.\n"
    )


@pytest.fixture
def process_call(runner, vault_env, monkeypatch):
    """`tapeback process` of a call, given what Whisper writes of the other side, the turns the
    diarizer hears there and the voices the profiles know: that side of the note, and what the
    command said. The name given is in the note, or the command says why it is not."""

    def run(said, turns, *options, known=()):
        monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
        samples = defaultdict(list)
        for who, person in known:
            samples[person].append(VoiceSample(tuple(VOICES[who]), "past", who))
        save_profiles([VoiceProfile(name, name, tuple(them)) for name, them in samples.items()])
        name = "named" if options else "unnamed"
        audio = vault_env / "call.wav"
        create_stereo_wav_segments(audio, 16000, [(1, 0.8, 0.0), (5, 0.0, 0.8)])
        model = mock_whisper_by_channel([(0.0, 1.0, "I will send the report.")], said)
        heard = pyannote_output(turns, VOICES)

        with (
            patch("tapeback._whisper.WhisperModel", return_value=model),
            patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: heard),
        ):
            result = runner.invoke(
                cli, ["process", *options, str(audio), "--name", name, "--no-summarize"]
            )

        assert result.exit_code == 0, result.output + repr(result.exception)
        note = (vault_env / "meetings" / f"{name}.md").read_text()
        mine, *theirs = [line for line in note.splitlines() if line.startswith("[")]
        me = "Room" if "--diarize-mic" in options else "You"
        assert mine == f"[00:00:00] **{me}:** I will send the report."
        labels = {line.split("**")[1].casefold() for line in theirs}
        assert (NOT_USED in result.output) == (options != () and "ann:" not in labels)
        return theirs, result.output

    return run


@requires_pyannote
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize(
    ("turns", "known", "given", "labels", "why"),
    [
        (ALONE, [], "Ann", ["Ann"], []),
        (ALONE, [(A, "Boris")], "Ann", ["Boris"], [ANOTHER_NAME]),
        (ALONE, [(A, "Ann")], "Ann", ["Ann"], []),
        (ALONE, [(A, "Ann")], "ann", ["Ann"], []),
        (ALONE, [(B, "Ann")], "Ann", ["Speaker 1"], [NOT_HERS]),
        (ALONE, [(B, "Ann")], "ann", ["Speaker 1"], [NOT_HERS]),
        (ALONE, [(LIKE_A, "Ann")], "Ann", ["Ann"], []),
        (ALONE, [(B, "Boris")], "Ann", ["Ann"], []),
        (ALONE, [(A_AFAR, "Boris")], "Ann", ["Speaker 1"], [ANOTHERS]),
        (A_GUEST, [], "Ann", ["Speaker 1", "Speaker 2", "Speaker 1"], [TWO_VOICES]),
        (A_GUEST, [(B, "Boris")], "Ann", ["Speaker 1", "Boris", "Speaker 1"], [TWO_VOICES]),
        (A_GUEST, [(A, "Boris")], "Ann", ["Boris", "Speaker 1", "Boris"], [TWO_VOICES]),
        (A_GUEST, [(A, "Boris"), (B, "Clara")], "Ann", ["Boris", "Clara", "Boris"], [ANOTHER_NAME]),
        (A_GUEST, [(A, "Boris"), (B, "Boris")], "Ann", ["Boris"], [ANOTHER_NAME]),
        (A_GUEST, [(B, "Ann")], "Ann", ["Speaker 1", "Ann", "Speaker 1"], []),
        (A_GUEST, [(B, "Ann")], "ann", ["Speaker 1", "Ann", "Speaker 1"], []),
        (LIKE_HIM, [(A, "Boris")], "Ann", ["Boris"], [ANOTHER_NAME]),
        (HER_BYE, [(B, "Ann")], "Ann", ["Speaker 1"], [SILENT]),
        (HER_BYE, [(B, "Ann")], "ann", ["Speaker 1"], [SILENT]),
        (HER_BYE, [(C, "Ann")], "Ann", ["Ann"], []),
    ],
    ids=[
        "one voice",
        "one voice, known as someone else",
        "one voice, known as hers",
        "one voice, known as hers, in lower case",
        "one voice, and hers is known to be another",
        "one voice, and hers is known to be another, in lower case",
        "one voice, a little like the one known as hers",
        "one voice, and somebody else's is known",
        "one voice, somebody else's over another service",
        "a guest",
        "a guest whose voice is known",
        "a guest, and the other voice is known",
        "a guest, and both voices are known",
        "a known voice split in two",
        "her voice is known, a guest speaks more",
        "her voice is known, in lower case",
        "a known voice, and a phrase in one a little like it",
        "her known voice says a word, the other has no embedding",
        "the same, in lower case",
        "hers is known, and nobody can compare a voice without an embedding",
    ],
)
def test_the_name_goes_to_the_only_voice_there(process_call, turns, known, given, labels, why):
    """Of two voices nobody can tell whose the name is, and a wrong one would pass for right."""
    lines, output = process_call([ASKS, YES, AGREED], turns, "--with", given, known=known)

    assert [line.split("**")[1] for line in lines] == [f"{label}:" for label in labels]
    assert [reason for reason in REASONS if reason in output] == why
    assert [name for name in ("Ann", "Boris", "Clara") if name in output] == []


@requires_pyannote
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize(
    ("between", "label"),
    [
        ([(3.0, 3.2, B)], "Ann"),
        ([(3.0, 3.2, B), (3.2, 3.4, C)], "Speaker 1"),
        ([(3.0, 3.2, LIKE_A)], "Ann"),
        ([(3.0, 4.0, LIKE_A)], "Speaker 1"),
    ],
    ids=[
        "a word of a stranger",
        "a word of each of two strangers",
        "a word in a voice a little like hers",
        "a phrase in a voice a little like hers",
    ],
)
def test_whoever_may_be_a_stranger_counts(process_call, between, label):
    """What the diarizer is not sure of stands under the voice left in the note, and would stand
    under her name."""
    turns = [(1.0, 3.0, A), *between, (between[-1][1], 6.0, A)]

    lines, output = process_call([ASKS, YES, AGREED], turns, "--with", "Ann")

    said = "Shall we ship on Friday? Yes, we do. Then it is agreed."
    assert lines == [f"[00:00:01] **{label}:** {said}"]
    assert (UNSURE in output) == (label != "Ann")


@requires_pyannote
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize(
    ("said", "turns", "options", "lines", "why"),
    [
        (
            [ASKS, (3.0, 3.8, "Mm-hmm."), AGREED],
            [(1.0, 3.0, A), (3.0, 3.8, B), (3.9, 6.0, A)],
            [],
            [
                "[00:00:01] **Speaker 1:** Shall we ship on Friday?",
                "[00:00:04] **Speaker 1:** Then it is agreed.",
            ],
            SILENT,
        ),
        (
            [(1.0, 6.0, "Shall we ship? Yes. Then it is.", WORDS)],
            [(1.0, 3.0, A), (3.0, 3.8, B), (3.9, 6.0, A)],
            [],
            ["[00:00:01] **Speaker 1:** Shall we ship? Yes. Then it is."],
            SILENT,
        ),
        ([], [], [], [], NOBODY),
        ([], [], ["--diarize-mic"], [], NOBODY),
    ],
    ids=[
        "her known voice only hums",
        "her known voice says a word inside another's phrase",
        "nobody speaks",
        "nobody speaks, and I am not alone",
    ],
)
def test_a_name_that_reaches_no_line_is_said_to_be_unused(
    process_call, said, turns, options, lines, why
):
    theirs, output = process_call(said, turns, "--with", "Ann", *options, known=[(B, "Ann")])

    assert theirs == lines
    assert why in output


@requires_pyannote
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize(("turns", "label"), [(ALONE, "Ann"), (A_GUEST, "Speaker 1")])
@pytest.mark.parametrize(
    ("said", "left_out"),
    [
        ([ASKS, YES, AGREED], []),
        ([(*ASKS, [(1.0, 1.2, "Shall"), (1.2, 2.8, "we"), (2.8, 3.0, "ship?")]), YES, AGREED], []),
        ([(1.0, 1.65, "Mm-hmm."), YES, AGREED], ["hmm"]),
        ([ASKS, YES, (4.0, 5.0, "Thank you for watching!"), (5.0, 6.0, "Agreed.")], ["watching"]),
        ([(1.0, 4.0, "Yes."), (4.0, 6.0, "It is a long way to go before we agree on that.")], []),
    ],
    ids=[
        "as it was said",
        "a pause inside a word",
        "a reply the note leaves out",
        "made-up subtitles",
        "a phrase of both",
    ],
)
def test_what_is_written_has_no_say_in_who_is_named(process_call, said, left_out, turns, label):
    """The note with the name is the note without it, under another label: whatever a model hears
    in the words, how long they take, and whatever the note leaves out."""
    unnamed, _ = process_call(said, turns)
    named, _ = process_call(said, turns, "--with", "Ann")

    assert "**Speaker 1:**" in unnamed[-1]
    assert [text for text in left_out if text in " ".join(unnamed)] == []
    assert named == [line.replace("**Speaker 1:**", f"**{label}:**") for line in unnamed]


@requires_pyannote
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize("options", [[], ["--with", "Ann"]], ids=["unnamed", "named"])
def test_the_other_side_has_a_label_when_the_diarizer_heard_nobody(
    runner, vault_env, tmp_path, monkeypatch, options
):
    monkeypatch.setenv("TAPEBACK_HF_TOKEN", "hf_fake")
    audio = tmp_path / f"{SESSION}.wav"
    create_stereo_wav_segments(audio, 48000, [(2, 0.8, 0.0), (2, 0.0, 0.8)])
    nobody = pyannote_output([], {"SPEAKER_00": [1.0, 0.0]})

    with (
        patch("tapeback._whisper.WhisperModel", return_value=_meeting()),
        patch("pyannote.audio.Pipeline.from_pretrained", return_value=lambda *_a, **_k: nobody),
    ):
        result = runner.invoke(cli, ["process", str(audio), "--no-summarize", *options])

    assert result.exit_code == 0, result.output + repr(result.exception)
    label = "Ann" if options else "Other"
    assert f"[00:00:02] **{label}:** Thanks, see you Friday." in _note(vault_env)
    assert NOT_USED not in result.output


@pytest.mark.parametrize(
    ("names", "why"),
    [
        (["Speaker 2"], "it is one of tapeback's own labels"),
        (["You"], "it is one of tapeback's own labels"),
        (["Mira"], "it is one of tapeback's own labels"),
        (["Room 1"], "it is a room label"),
        (["Ann: lead"], "it holds one of * : [ ] , or a line break"),
        ([""], "it is empty, or starts or ends with a space"),
        (["Andr\udce9"], "it is not valid UTF-8"),
        (["Ann", "Boris"], "give one name: it is for a one-on-one call"),
        (["--no-summarize"], "it needs a name"),
    ],
)
def test_a_name_the_note_cannot_hold_is_refused_before_recording(
    runner, vault_env, fake_parecord, monkeypatch, names, why
):
    monkeypatch.setenv("TAPEBACK_YOUR_NAME", "Mira")
    options = [arg for name in names for arg in ("--with", name)]

    result = runner.invoke(cli, ["start", SESSION, *options, *QUIET_RUN])

    assert result.exit_code == 2, result.output
    assert f": {why}.\n" in result.output
    assert [name for name in names if name and name in result.output] == []
    assert fake_parecord() == []


@pytest.mark.parametrize("given", [["--with", "Ann"], ["--with=Ann"]])
def test_a_full_name_without_quotes_is_refused_before_recording(
    runner, vault_env, fake_parecord, given
):
    """The surname would name the recording: its file, the title of the note, the run record."""
    result = runner.invoke(cli, ["start", *given, "Petrova", *QUIET_RUN])

    assert result.exit_code == 2, result.output
    assert 'Invalid value for --with: quote a name of two words: --with "Anna' in result.output
    assert "The name of the recording goes before --with." in result.output
    assert "Petrova" not in result.output
    assert fake_parecord() == []


@pytest.mark.parametrize(
    "args",
    [["FILE", "--with", "Ann", "Petrova"], ["--with", "Ann", "Petrova", "FILE"]],
    ids=["after the file", "before it"],
)
def test_a_full_name_without_quotes_is_refused_for_a_file(runner, vault_env, args):
    audio = vault_env / "call.wav"
    create_mono_wav(audio, duration=1)

    result = runner.invoke(cli, ["process", *(str(audio) if a == "FILE" else a for a in args)])

    assert result.exit_code == 2, result.output
    said = " ".join(result.output.split())
    assert said.endswith('quote a name of two words: --with "Anna Smith". One recording at a time.')
    assert "Petrova" not in said


def test_an_empty_name_is_not_taken_for_two_words(runner, vault_env, fake_parecord):
    """A script gave a variable with nothing in it: quotes would not help."""
    result = runner.invoke(cli, ["start", "--with", "", SESSION, *QUIET_RUN])

    assert result.exit_code == 2, result.output
    assert ": it is empty, or starts or ends with a space.\n" in result.output
    assert fake_parecord() == []


@pytest.mark.parametrize(
    "args",
    [["process", "FILE", "--with", "--name", "weekly"], ["start", "--with", "--no-live", "weekly"]],
    ids=["for a file", "for a recording"],
)
def test_a_forgotten_name_is_said_to_be_forgotten(runner, vault_env, fake_parecord, args):
    """The next option stands in its place, so the word after that one is no surname."""
    audio = vault_env / "call.wav"
    create_mono_wav(audio, duration=1)

    result = runner.invoke(cli, [str(audio) if arg == "FILE" else arg for arg in args])

    assert result.exit_code == 2, result.output
    assert "Invalid value for '--with': it needs a name." in result.output
    assert fake_parecord() == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_a_forgotten_name_does_not_take_the_next_option(
    runner, vault_env, llm_endpoint, monkeypatch
):
    """The option became the name, and the call went to the LLM."""
    monkeypatch.setenv("TAPEBACK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TAPEBACK_LLM_BASE_URL", llm_endpoint.url)
    monkeypatch.setenv("TAPEBACK_LLM_MODEL", "local-model")
    audio = vault_env / "call.wav"
    create_stereo_wav_segments(audio, 16000, [(2, 0.8, 0.0), (2, 0.0, 0.8)])

    with patch("tapeback._whisper.WhisperModel", return_value=_meeting()):
        result = runner.invoke(
            cli, ["process", str(audio), "--no-diarize", "--with", "--no-summarize"]
        )

    assert result.exit_code == 2, result.output
    assert "Invalid value for '--with': it needs a name." in result.output
    assert llm_endpoint.requests == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
@pytest.mark.parametrize("given", ["--with", "TAPEBACK_OTHER_NAME"])
def test_a_mono_file_is_refused_before_transcribing(
    runner, vault_env, tmp_path, monkeypatch, given
):
    audio = tmp_path / f"{SESSION}.wav"
    create_mono_wav(audio, duration=4)
    if given != "--with":
        monkeypatch.setenv(given, "Ann")
    options = ["--with", "Ann"] if given == "--with" else []

    with patch("tapeback._whisper.WhisperModel") as model:
        result = runner.invoke(cli, ["process", str(audio), "--no-summarize", *options])

    assert result.exit_code == 2, result.output
    assert f"Error: {given} needs a stereo WAV: your microphone in the left" in result.output
    assert model.call_count == 0
    assert not (vault_env / "meetings").exists()


@pytest.mark.parametrize("name", ["Speaker 2", "You", "Other", "Ann ", "a, b"])
def test_the_setting_refuses_what_the_option_refuses(tmp_vault, name):
    with pytest.raises(ValidationError, match="cannot name the other side") as refused:
        Settings(vault_path=tmp_vault, other_name=name)

    assert repr(name) not in str(refused.value)


def test_the_setting_is_empty_unless_given(tmp_vault, monkeypatch):
    assert Settings(vault_path=tmp_vault).other_name == ""
    monkeypatch.setenv("TAPEBACK_OTHER_NAME", "Ann")
    assert Settings(vault_path=tmp_vault).other_name == "Ann"
