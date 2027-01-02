"""`tapeback setup`: the speech model, diarization and the summary, chosen in the user's .env."""

import contextlib
import sys
from collections.abc import Iterator
from pathlib import Path

import click

from tapeback import _stt_caps, _user_env
from tapeback._lazy import engine_lacks, speech_model_lacks
from tapeback._llama_server import find_binary
from tapeback._llm import ENDPOINT, LOCAL, has_api_key, lacks_package
from tapeback._models import ModelUnavailable, WrongFile, pinned_file
from tapeback._stt_models import (
    ENGINE_MODELS,
    GIGAAM,
    PARAKEET,
    WHISPER_LANGUAGES,
    WHISPER_SIZES,
    in_words,
    no_whisper_in,
    why_not,
)
from tapeback.settings import Settings, SettingsRefused, env_name, get_settings

_MORE = len(PARAKEET.languages - GIGAAM.languages)
# The minutes are the test laptop's: docs/spec/2026-12-27-speech-models.md.
_SPEECH_MODELS = f"""\
Speech model. Minutes to transcribe an hour of a call on a laptop,
with a graphics card / on the processor alone:
  1  GigaAM v4       {GIGAAM.knows}                2 /  5
  2  Parakeet Ultra  {_MORE} more European languages         2 /  7
  3  Whisper turbo   {len(WHISPER_LANGUAGES)} languages, takes a glossary    5 / 40"""
_BY_NUMBER = {"1": GIGAAM.name, "2": PARAKEET.name, "3": WHISPER_SIZES[0]}


def _stdin_is_terminal() -> bool:
    """Whether a person is there to answer, not a script or a pipe."""
    return sys.stdin.isatty()


def _settings_and_what_is_wrong(
    model: str | None, *, asking: bool
) -> tuple[Settings, SettingsRefused | None]:
    """The settings to change. When it is their model they are refused for, the question about it
    can mend them: they come with the first one that knows their language, and with the refusal."""
    try:
        settings = get_settings(stt_model=model)
        local = settings.stt_backend == "local"  # no answer brings the package of a cloud
        if asking and local and (problem := speech_model_lacks(settings, ask_the_hub=False)):
            raise SettingsRefused(problem)
        return settings, None
    except SettingsRefused as refusal:
        for fitting in _BY_NUMBER.values() if asking else ():
            with contextlib.suppress(SettingsRefused):
                return _mended(fitting, refusal), refusal
        raise


def _mended(model: str, refusal: SettingsRefused) -> Settings:
    """The settings with another model, when an answer about it would be read at all."""
    settings = get_settings(stt_model=model)
    if source := _user_env.set_elsewhere(env_name("stt_model")):
        where = "the environment" if source == _user_env.ENVIRONMENT else source
        raise click.ClickException(
            f"{refusal}\n{env_name('stt_model')} is set in {where}, which counts for more than the "
            "file `tapeback setup` writes: change it there."
        )
    return settings


def _from_anywhere(model: str) -> str:
    """A folder with a Whisper by its full path: a tray started at login looks from another one."""
    a_name = model in ENGINE_MODELS or model in WHISPER_SIZES
    return model if a_name or not Path(model).is_dir() else str(Path(model).resolve())


def _ask_speech_model(settings: Settings) -> str:
    """The model picked by its number or its name; Enter keeps the one in effect."""

    def named(answer: str) -> str:
        model = _from_anywhere(_BY_NUMBER.get(answer, answer))
        if problem := why_not(model, settings.language) or no_whisper_in(model):
            raise click.UsageError(problem)  # click says it and asks again
        return model

    click.echo(_SPEECH_MODELS)
    in_effect = settings.stt_model
    kept = next((number for number, name in _BY_NUMBER.items() if name == in_effect), in_effect)
    return click.prompt("Which one?", default=kept, value_proc=named)


def _changed_answers(settings: Settings, refusal: SettingsRefused | None) -> dict[str, str | bool]:
    """What a person in a terminal says to each question, where it differs from what is in effect.
    Enter keeps that, but for a refused model: there it is the answer that mends it."""
    if refusal:
        click.echo(refusal)
    answers: dict[str, str | bool] = {}
    if settings.stt_backend == "local":
        answers["stt_model"] = _ask_speech_model(settings)
    if _speakers_elsewhere(settings) is None:
        answers["diarize"] = click.confirm("Diarize speakers?", default=settings.diarize)
    answers["summarize"] = click.confirm(
        "Summarize meetings with an LLM?", default=settings.summarize
    )
    return {
        field: value
        for field, value in answers.items()
        if value != getattr(settings, field) or (refusal and field == "stt_model")
    }


def _write(wanted: dict[str, str | bool]) -> list[str]:
    """The settings into the user's file: the lines that changed there."""
    lines = {
        env_name(field): value if isinstance(value, str) else str(value).lower()
        for field, value in wanted.items()
    }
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
    return written


def _fetch(model: str) -> None:
    """Have the model here before the next call, while somebody is there to wait for it."""
    try:
        if known := ENGINE_MODELS.get(model):
            pinned_file(known.file, click.echo)
        else:
            from tapeback._whisper import fetch  # noqa: PLC0415 -- seconds to import

            fetch(model, click.echo)
    except WrongFile:
        raise
    except ModelUnavailable as exc:
        raise click.ClickException(f"{exc}; the next recording will try again") from exc


def _where(field: str, old_name: str | None = None) -> str:
    """The source of a setting, naming whatever it overrides."""
    origin = _user_env.origin(env_name(field))
    if origin.source == _user_env.DEFAULT and old_name:
        origin = _user_env.origin(env_name(old_name))
    return ", ".join([origin.source, *(f"overriding {other}" for other in origin.overrides)])


def _switch(settings: Settings, field: str) -> str:
    return f"{'on' if getattr(settings, field) else 'off'} ({_where(field)})"


def _speakers_elsewhere(settings: Settings) -> str | None:
    return _stt_caps.speakers_elsewhere(settings.stt_backend, settings.stt_model)


def _report(settings: Settings) -> None:
    """What is in effect, and what gave it its value."""
    model = in_words(settings.stt_model)
    click.echo(f"Speech model: {model} ({_where('stt_model', old_name='whisper_model')})")
    click.echo(f"Diarization: {_speakers_elsewhere(settings) or _switch(settings, 'diarize')}")
    click.echo(f"Summary: {_switch(settings, 'summarize')}")


def _missing(settings: Settings) -> Iterator[str]:
    """What the things switched on still need."""
    if problem := speech_model_lacks(settings, ask_the_hub=False):
        yield f"{problem}."
    here = settings.diarize and _speakers_elsewhere(settings) is None
    if here and (lack := engine_lacks(settings)):
        yield f"{lack}; see Speaker diarization in the README."
    if not settings.summarize:
        return
    if lack := lacks_package(settings):
        yield f"{lack}."
    if settings.llm_provider == LOCAL:
        if find_binary(settings.llm_local_server) is None:
            yield (
                f"local summaries need {settings.llm_local_server}; "
                "see Local summaries in the README."
            )
    elif settings.llm_provider != ENDPOINT and not has_api_key(settings):
        yield (
            "summaries need an LLM key in TAPEBACK_LLM_API_KEY; "
            "see LLM summarization in the README."
        )
    if settings.stt_model == PARAKEET.name and settings.language == "auto":
        yield (
            f"{PARAKEET.title} does not say which language a call was in; name it in "
            "TAPEBACK_LANGUAGE, and the summary will be in it."
        )


@click.command()
@click.option("--model", metavar="NAME", help="Pick the speech model, and download it.")
@click.option("--diarize/--no-diarize", default=None, help="Turn speaker diarization on or off.")
@click.option("--summarize/--no-summarize", default=None, help="Turn the LLM summary on or off.")
def setup(model: str | None, diarize: bool | None, summarize: bool | None) -> None:
    """Pick the speech model, turn diarization and summaries on or off.

    Prompt in a terminal if no options given. Report each source: environment,
    ./.env, ~/.config/tapeback/.env or the default.
    """
    try:
        _user_env.require_regular_files()
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    model = model and _from_anywhere(model)
    flags = {"stt_model": model, "diarize": diarize, "summarize": summarize}
    wanted = {field: value for field, value in flags.items() if value is not None}
    asking = not wanted and _stdin_is_terminal()
    settings, refusal = _settings_and_what_is_wrong(model, asking=asking)
    if model and settings.stt_backend == "local" and (problem := no_whisper_in(model)):
        raise click.ClickException(problem)
    if asking:
        wanted = _changed_answers(settings, refusal)
    written = _write(wanted)

    settings = get_settings()
    _report(settings)
    for need in _missing(settings):
        click.echo(f"Hint: {need}")
    if written:
        click.echo("Hint: a running tray keeps its old settings until it is restarted.")
    if (model or asking) and settings.stt_backend == "local":
        asked = wanted.get("stt_model")  # the environment may have another one in effect
        _fetch(get_settings(stt_model=str(asked)).stt_model if asked else settings.stt_model)
