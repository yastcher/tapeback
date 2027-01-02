"""`tapeback status`: what is being recorded, and what the settings come to."""

import shutil
import subprocess

import click

from tapeback import _session, _stt_caps
from tapeback._lazy import engine_lacks, speech_model_lacks
from tapeback._llama_server import find_binary, model_name
from tapeback._llm import ENDPOINT, LOCAL, endpoint_address, has_api_key, lacks_package
from tapeback._stt_models import ENGINE_MODELS, in_words
from tapeback._told import at_the_stop, what_was_held
from tapeback.recorder import Recorder, without_a_note
from tapeback.settings import Settings, get_settings


def _speech_model(settings: Settings) -> str:
    """What transcribes, or why nothing does."""
    if problem := speech_model_lacks(settings, ask_the_hub=False):
        return problem
    others = "; `tapeback setup` has models for others"
    known = settings.stt_model in ENGINE_MODELS
    return f"{in_words(settings.stt_model)}{others if known else ''}"


def _llm(settings: Settings) -> str:
    if settings.llm_provider == ENDPOINT:
        # Host and port only: a path or query can carry a token too.
        model = settings.llm_model or "not set"
        return f"{ENDPOINT} at {endpoint_address(settings)}, model {model}"
    if settings.llm_provider == LOCAL:
        server = find_binary(settings.llm_local_server) or f"{settings.llm_local_server} not found"
        return f"{LOCAL}, model {model_name(settings)}, server {server}"
    # Whether a key is configured, never the key: the question people open .env for.
    return f"{settings.llm_provider}, key {'set' if has_api_key(settings) else 'not set'}"


def _speakers(settings: Settings) -> str:
    """What tells the speakers apart, or why nothing does."""
    if elsewhere := _stt_caps.speakers_elsewhere(settings.stt_backend, settings.stt_model):
        return elsewhere
    if not settings.diarize:
        return "off"
    return engine_lacks(settings) or settings.diarize_engine


@click.command()
def status() -> None:
    """Show current recording status and settings.

    Displays whether a recording is in progress, the recordings that got no note
    and the command that makes one, the vault, the STT backend and model, the LLM
    (whether its key is set, never the key; an endpoint's host and port; the local
    server and model), what tells the speakers apart, and the audio sources.
    """
    session = Recorder().get_session_info()
    if session:
        click.echo(f"Recording in progress: {session['session_name']}")
        click.echo(f"Started at: {session['started_at']}")
    else:
        click.echo("Not recording.")

    settings = get_settings()
    if session:
        own, settings = settings, at_the_stop(settings, session)  # what a stop here goes by
        if said := what_was_held(own, settings):
            click.echo(said)
    if waiting := without_a_note(settings):
        click.echo("\nRecordings without a note:")
        for directory in waiting:
            size = sum(file.stat().st_size for file in directory.iterdir()) / 2**20
            click.echo(f"  {size:.0f} MiB: {_session.command_for_its_note(directory)}")

    click.echo(f"\nVault: {settings.vault_path}")
    click.echo(f"STT backend: {settings.stt_backend}")
    click.echo(f"STT model: {_speech_model(settings)}")
    if settings.stt_backend == "local":
        click.echo(f"Device: {settings.device}")
    click.echo(f"Language: {settings.language}")
    lack = settings.summarize and lacks_package(settings)
    click.echo(f"LLM: {_llm(settings)}{f'; {lack}' if lack else ''}")
    click.echo(f"Diarization: {_speakers(settings)}")

    if shutil.which("pactl"):
        click.echo("\nAudio sources:")
        command = ["pactl", "list", "sources", "short"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            click.echo(result.stdout)
