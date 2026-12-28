"""`tapeback status` names what transcribes, and what tells the speakers apart, or why nothing does
(ADR-023, ADR-024)."""

import pytest

from tapeback.cli import cli
from tests import fake_pyannote


@pytest.mark.parametrize("package", [True, False], ids=["installed", "missing"])
@pytest.mark.parametrize(
    ("config", "told_apart"),
    [
        ("", "nemotron"),
        ("DIARIZE=false", "off"),
        ("DIARIZE_ENGINE=pyannote", "pyannote needs a Hugging Face token in TAPEBACK_HF_TOKEN"),
        (
            "STT_BACKEND=openai STT_MODEL=gpt-4o-transcribe-diarize",
            "speakers come from the STT model gpt-4o-transcribe-diarize",
        ),
        (
            "STT_BACKEND=openai STT_MODEL=gpt-transcribe",
            "the STT model gpt-transcribe gives no timings to tell speakers apart",
        ),
        ("DIARIZE_ENGINE=pyannote HF_TOKEN=hf_fake", None),
    ],
)
def test_status_says_what_tells_the_speakers_apart(
    runner, real_env_files, monkeypatch, config, told_apart, package
):
    """Or why nothing does. Only pyannote's package, the last line, may be missing."""
    user_config, _ = real_env_files
    user_config.write_text("".join(f"TAPEBACK_{line}\n" for line in config.split()))
    fake_pyannote.package(user_config.parent, monkeypatch, installed=package)

    result = runner.invoke(cli, ["status"])

    assert result.exit_code == 0, result.exception
    told_apart = told_apart or (
        "pyannote"
        if package
        else "pyannote needs its package: tapeback-diarize, or tapeback[diarize] with pip or uv"
    )
    assert f"Diarization: {told_apart}\n" in result.output


OTHERS = "; `tapeback setup` has models for others"


@pytest.mark.default_model
@pytest.mark.parametrize(
    ("config", "model"),
    [
        ("", f"GigaAM v4, for Russian and English{OTHERS}"),
        ("LANGUAGE=de", f"Parakeet Ultra, for 25 European languages{OTHERS}"),
        ("STT_MODEL=medium", "Whisper medium"),
        ("STT_BACKEND=openai", "gpt-transcribe"),
    ],
)
def test_status_names_the_speech_model_and_the_languages_it_knows(
    runner, real_env_files, config, model
):
    user_config, _ = real_env_files
    user_config.write_text("".join(f"TAPEBACK_{line}\n" for line in config.split()))

    result = runner.invoke(cli, ["status"])

    assert result.exit_code == 0, result.exception
    assert f"\nSTT model: {model}\n" in result.output
