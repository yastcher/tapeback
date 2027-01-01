"""`tapeback setup`: diarization and the summary turned on or off in the user's .env."""

import sys

import click

from tapeback import _stt_caps, _user_env
from tapeback._llama_server import find_binary
from tapeback._llm import ENDPOINT, LOCAL, has_api_key
from tapeback.settings import Settings, get_settings


def _stdin_is_terminal() -> bool:
    """Whether a person is there to answer, not a script or a pipe."""
    return sys.stdin.isatty()


def _env_name(field: str) -> str:
    return f"{Settings.model_config['env_prefix']}{field.upper()}"


def _speakers_elsewhere(settings: Settings) -> str | None:
    """Why local diarization does not run with the STT model in use; None if it does."""
    if _stt_caps.allows_local_diarize(settings.stt_backend, settings.stt_model):
        return None
    model = settings.stt_model
    if settings.stt_backend == "openai" and _stt_caps.openai_capabilities_for(model).remote_diarize:
        return f"speakers come from the STT model {model}"
    return f"the STT model {model} gives no timings to tell speakers apart"


def _switch(settings: Settings, field: str) -> str:
    """ "on (source)" for a switch, naming whatever its source overrides."""
    origin = _user_env.origin(_env_name(field))
    where = ", ".join([origin.source, *(f"overriding {other}" for other in origin.overrides)])
    return f"{'on' if getattr(settings, field) else 'off'} ({where})"


@click.command()
@click.option("--diarize/--no-diarize", default=None, help="Turn speaker diarization on or off.")
@click.option("--summarize/--no-summarize", default=None, help="Turn the LLM summary on or off.")
def setup(diarize: bool | None, summarize: bool | None) -> None:
    """Configure diarization and summaries; prompt in a terminal if no options given.

    Report each source: environment, ./.env, ~/.config/tapeback/.env or the default.
    """
    try:
        _user_env.require_regular_files()
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    settings = get_settings()
    speakers_elsewhere = _speakers_elsewhere(settings)
    flags = {"diarize": diarize, "summarize": summarize}
    wanted = {field: value for field, value in flags.items() if value is not None}
    if not wanted and _stdin_is_terminal():
        if speakers_elsewhere is None:
            wanted["diarize"] = click.confirm("Diarize speakers?", default=settings.diarize)
        wanted["summarize"] = click.confirm(
            "Summarize meetings with an LLM?", default=settings.summarize
        )
        # Enter keeps the value in effect: only a changed answer is written.
        wanted = {
            field: value for field, value in wanted.items() if value != getattr(settings, field)
        }

    lines = {_env_name(field): str(value).lower() for field, value in wanted.items()}
    target = _user_env.display(_user_env.user_file())
    try:
        written = _user_env.write(lines)
    except OSError as exc:
        click.echo(f"Cannot write {target}: {exc.strerror or exc}. Add by hand:", err=True)
        for key, value in lines.items():
            click.echo(f"{key}={value}")
        raise SystemExit(1) from exc
    for key in written:
        click.echo(f"Wrote {key}={lines[key]} to {target}")

    settings = get_settings()
    click.echo(f"Diarization: {speakers_elsewhere or _switch(settings, 'diarize')}")
    click.echo(f"Summary: {_switch(settings, 'summarize')}")
    if settings.diarize and speakers_elsewhere is None and not settings.hf_token.get_secret_value():
        click.echo(
            "Hint: diarization needs TAPEBACK_HF_TOKEN; see Speaker diarization in the README."
        )
    if (
        settings.summarize
        and settings.llm_provider == LOCAL
        and find_binary(settings.llm_local_server) is None
    ):
        click.echo(
            f"Hint: local summaries need {settings.llm_local_server}; "
            "see Local summaries in the README."
        )
    if (
        settings.summarize
        and settings.llm_provider not in (ENDPOINT, LOCAL)
        and not has_api_key(settings)
    ):
        click.echo(
            "Hint: summaries need an LLM key in TAPEBACK_LLM_API_KEY; "
            "see LLM summarization in the README."
        )
    if written:
        click.echo("Hint: a running tray keeps its old settings until it is restarted.")
