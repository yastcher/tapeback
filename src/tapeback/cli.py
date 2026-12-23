import shutil
import subprocess
import sys
import time
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import get_args

import click

from tapeback import _stt_caps, _user_env, const
from tapeback._llama_server import find_binary, model_name
from tapeback._llm import ENDPOINT, LOCAL, endpoint_address, has_api_key
from tapeback._monitor_watch import MonitorWatch
from tapeback._recorder_watch import RecorderWatch
from tapeback.cli_voices import voices
from tapeback.recorder import (
    NoActiveRecording,
    ProcessingFailed,
    Recorder,
    RecordingTooShort,
    detect_devices,
    session_dir,
)
from tapeback.settings import LLMProvider, Settings, SummaryTemplate, get_settings


def _echo_status(msg: str) -> None:
    """Status callback that prints to stderr via click."""
    click.echo(msg, err=True)


def _echo_remote_stt_notice(settings: Settings, *, live: bool = False) -> None:
    """Warn once when meeting audio will leave the machine via remote STT."""
    if settings.stt_backend == "local":
        return
    if live:
        msg = (
            f"Remote STT enabled: meeting audio will be uploaded to {settings.stt_backend} "
            "during the meeting and again after stop."
        )
    else:
        msg = f"Remote STT enabled: meeting audio will be uploaded to {settings.stt_backend}."
    click.echo(msg, err=True)


@click.group()
@click.version_option(_pkg_version("tapeback"), prog_name="tapeback")
def cli() -> None:
    """tapeback — local meeting recorder for Obsidian.

    Records system audio + microphone via PipeWire/PulseAudio,
    transcribes locally with Whisper, identifies speakers with pyannote,
    saves Markdown notes to your Obsidian vault.

    Works with any video call platform (Meet, Zoom, Teams, Telegram, Discord).

    \b
    Quick start:
      tapeback start          # record (Ctrl+C to stop)
      tapeback process a.mp3  # transcribe existing file

    \b
    Configuration:
      All settings via TAPEBACK_* env vars or ~/.config/tapeback/.env or .env file.
      tapeback setup turns diarization and the summary on or off.
      See: https://github.com/yastcher/tapeback#configuration
    """


@cli.command()
@click.argument("name", required=False)
@click.option("--diarize-mic", is_flag=True, help="Tell microphone speakers apart")
@click.option("--no-diarize", is_flag=True, help="Skip speaker diarization")
@click.option("--no-summarize", is_flag=True, help="Skip LLM summarization")
@click.option(
    "--no-live", is_flag=True, help="Disable live transcription (overrides TAPEBACK_LIVE)"
)
def start(
    name: str | None, no_diarize: bool, no_summarize: bool, no_live: bool, diarize_mic: bool
) -> None:
    """Record the microphone and system audio into a stereo WAV.

    Press Ctrl+C to stop, transcribe, and save the note.
    TAPEBACK_LIVE=true also writes a draft during recording.
    It is off by default to leave GPU memory free for processing.

    \b
    Name a recording: tapeback start "weekly-standup"
    """
    settings = get_settings()
    settings.diarize = settings.diarize and not no_diarize
    settings.diarize_mic = settings.diarize_mic or diarize_mic

    recorder = Recorder()

    monitor, mic = detect_devices(settings)
    session_name = recorder.start(settings, session_name=name)
    session_path = session_dir(settings, session_name)

    click.echo(f"Recording started: {session_name}", err=True)
    click.echo(f"Monitor: {monitor}", err=True)
    click.echo(f"Mic: {mic}", err=True)

    live_transcriber = None
    live_active = settings.live and not no_live
    if live_active:
        from tapeback.live import LiveTranscriber

        mic_path = session_path / const.FILE_MIC
        monitor_path = session_path / const.FILE_MONITOR
        live_transcriber = LiveTranscriber(settings, session_name, mic_path, monitor_path)
        live_transcriber.start()
        click.echo(f"Live transcript: {live_transcriber.live_md_path}", err=True)

    _echo_remote_stt_notice(settings, live=live_active)

    click.echo("Run 'tapeback stop' to finish and transcribe.", err=True)
    click.echo("Or press Ctrl+C to stop and transcribe now.", err=True)

    recorders = RecorderWatch(recorder, settings)
    watch = MonitorWatch(session_path / const.FILE_MONITOR, settings)
    try:
        while recorder.is_recording():
            for line in recorders.poll():
                click.echo(line, err=True)
            if takes := recorders.takes:
                if live_transcriber is not None:
                    live_transcriber.follow(takes)
                watch.follow(Path(takes["monitor"][-1]["path"]))
            warning = watch.poll()
            if warning:
                click.echo(warning, err=True)
            time.sleep(const.RECORDER_POLL_SECONDS)
    except KeyboardInterrupt:
        pass

    # `tapeback stop` from another terminal claimed the session and owns the pipeline;
    # dead recorders alone never end it (ADR-022).
    if not recorder.is_recording():
        return

    click.echo("\nStopping...", err=True)
    try:
        from tapeback.pipeline import stop_and_process

        stop_and_process(
            recorder,
            settings,
            live_transcriber=live_transcriber,
            diarize=not no_diarize,
            do_summarize=not no_summarize,
            on_status=_echo_status,
        )
    except NoActiveRecording:
        # Peer `tapeback stop` won the race between is_recording() and stop().
        return
    except (RecordingTooShort, ProcessingFailed) as failed:
        click.echo(str(failed), err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo(
            f"\nAborted during processing. Audio files kept in {session_path}/",
            err=True,
        )


@cli.command()
def stop() -> None:
    """Stop recording from another terminal.

    Sends stop signal to a running 'tapeback start' process,
    then transcribes and saves the recording to vault.
    """
    settings = get_settings()
    recorder = Recorder()

    _echo_remote_stt_notice(settings)

    from tapeback.pipeline import stop_and_process

    try:
        stop_and_process(recorder, settings, on_status=_echo_status)
    except (RecordingTooShort, ProcessingFailed) as failed:
        click.echo(str(failed), err=True)
        sys.exit(1)


@cli.command()
@click.argument("audio_file", type=click.Path(exists=True))
@click.option("--name", default=None, help="Session name for output file")
@click.option("--diarize-mic", is_flag=True, help="Tell microphone speakers apart in stereo WAVs")
@click.option("--no-diarize", is_flag=True, help="Skip speaker diarization")
@click.option("--no-summarize", is_flag=True, help="Skip LLM summarization")
def process(
    audio_file: str, name: str | None, no_diarize: bool, no_summarize: bool, diarize_mic: bool
) -> None:
    """Transcribe an audio file (mp3, m4a, ogg, wav) to a Markdown note.

    Stereo WAVs use both channels; other files use mono. Speaker labels depend
    on the transcription model and diarization settings.

    \b
    Examples:
      tapeback process meeting.mp3
      tapeback process call.wav --name "client-call" --no-diarize
    """
    settings = get_settings()
    settings.diarize_mic = settings.diarize_mic or diarize_mic
    _echo_remote_stt_notice(settings)

    from tapeback.pipeline import process_file

    try:
        process_file(
            Path(audio_file),
            settings,
            name=name,
            diarize=not no_diarize,
            do_summarize=not no_summarize,
            on_status=_echo_status,
        )
    except _stt_caps.OpenAITranscriptionError as exc:
        raise click.ClickException(str(exc)) from None


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--provider",
    type=click.Choice(get_args(LLMProvider.__value__)),
    default=None,
    help="Override LLM provider",
)
@click.option(
    "--model",
    default=None,
    help="Override LLM model; with --provider local, TAPEBACK_LLM_LOCAL_MODEL names it",
)
@click.option(
    "--template",
    type=click.Choice([name for name in get_args(SummaryTemplate.__value__) if name != "custom"]),
    help="Set summary focus",
)
@click.option("--template-file", help="Use a UTF-8 .md or .txt file as summary instructions")
@click.option(
    "--show-masked",
    is_flag=True,
    help="Print what would be sent to the provider and exit, without sending it",
)
def summarize(
    file: str,
    provider: str | None,
    model: str | None,
    template: SummaryTemplate | None,
    template_file: str | None,
    show_masked: bool,
) -> None:
    """Summarize an existing transcript markdown file.

    Sends the transcript to an LLM and adds a summary section with
    brief overview, action items, and key decisions.

    \b
    Requires the llm extra: uv pip install tapeback[llm]. A cloud
    provider needs its key: TAPEBACK_LLM_API_KEY or its own variable
    (ANTHROPIC_API_KEY, GEMINI_API_KEY, etc.). openai_compatible needs
    TAPEBACK_LLM_BASE_URL and TAPEBACK_LLM_MODEL; local needs llama.cpp's
    llama-server and no key.

    \b
    Examples:
      tapeback summarize vault/meetings/2026-03-26.md
      tapeback summarize transcript.md --provider gemini
      tapeback summarize transcript.md --show-masked   # check TAPEBACK_MASK_PII
    """
    if template is not None and template_file is not None:
        raise click.UsageError("Use --template or --template-file, not both.")
    settings = get_settings()

    overrides: dict[str, str] = {}
    if provider:
        overrides["llm_provider"] = provider
    if model:
        overrides["llm_model"] = model
    if template_file is not None:
        overrides.update(summary_template="custom", summary_template_file=template_file)
    elif template is not None:
        overrides["summary_template"] = template
    if overrides:
        settings = settings.model_copy(update=overrides)

    from tapeback.summarizer import (
        extract_transcript_from_markdown,
        format_summary_markdown,
        inject_summary_into_markdown,
        masked_preview,
        note_has_room_speakers,
        summarize_note,
    )

    path = Path(file)
    md_content = path.read_text()

    transcript = extract_transcript_from_markdown(md_content)
    if not transcript.strip():
        click.echo("Error: No transcript content found in file.", err=True)
        raise SystemExit(1)

    if show_masked:
        # Report to stderr and the payload to stdout, so it can be piped or diffed.
        masked, counts = masked_preview(
            transcript, settings, room_speakers=note_has_room_speakers(md_content)
        )
        if not settings.mask_pii:
            click.echo("Masking is off (TAPEBACK_MASK_PII) — sent verbatim:", err=True)
        else:
            tally = ", ".join(f"{label} {n}" for label, n in sorted(counts.items()))
            click.echo(f"Masked: {tally or 'nothing matched'}", err=True)
        click.echo(masked)
        return

    click.echo("Summarizing...", err=True)
    summary = summarize_note(md_content, transcript, settings)
    summary_md = format_summary_markdown(summary)
    new_content = inject_summary_into_markdown(md_content, summary_md)
    path.write_text(new_content)
    click.echo(f"Summary added to {path}", err=True)


@cli.command()
def status() -> None:
    """Show current recording status and settings.

    Displays whether a recording is in progress, the vault, the STT backend and
    model, the LLM (whether its key is set, never the key; an endpoint's host and
    port; the local server and model), the HF token, and the audio sources.
    """
    settings = get_settings()

    recorder = Recorder()
    session = recorder.get_session_info()

    if session:
        click.echo(f"Recording in progress: {session['session_name']}")
        click.echo(f"Started at: {session['started_at']}")
    else:
        click.echo("Not recording.")

    click.echo(f"\nVault: {settings.vault_path}")
    click.echo(f"STT backend: {settings.stt_backend}")
    click.echo(f"STT model: {settings.stt_model}")
    if settings.stt_backend == "local":
        click.echo(f"Device: {settings.device}")
    click.echo(f"Language: {settings.language}")
    # Whether a key is configured, never the key: the question people open .env for.
    hf_token = "set" if settings.hf_token.get_secret_value() else "not set"
    if settings.llm_provider == ENDPOINT:
        # Host and port only: a path or query can carry a token too.
        model = settings.llm_model or "not set"
        click.echo(f"LLM: {ENDPOINT} at {endpoint_address(settings)}, model {model}")
    elif settings.llm_provider == LOCAL:
        server = find_binary(settings.llm_local_server) or (
            f"{settings.llm_local_server} not found"
        )
        click.echo(f"LLM: {LOCAL}, model {model_name(settings)}, server {server}")
    else:
        llm_key = "set" if has_api_key(settings) else "not set"
        click.echo(f"LLM: {settings.llm_provider}, key {llm_key}")
    click.echo(f"HF token: {hf_token}")

    if shutil.which("pactl"):
        click.echo("\nAudio sources:")
        result = subprocess.run(
            ["pactl", "list", "sources", "short"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            click.echo(result.stdout)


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


@cli.command()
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


@cli.command()
def tray() -> None:
    """Run tapeback as a system tray icon.

    Provides a graphical interface for start/stop recording
    without needing a terminal. Right-click the icon for the menu.

    \b
    Requires the tray extra, dbus-next: the tapeback-tray package,
    or tapeback[tray] with pip or uv.
    """
    try:
        from tapeback.tray import run_tray
    except ImportError:
        raise click.ClickException(
            "The system tray needs its extra, dbus-next: install the tapeback-tray "
            "package, or tapeback[tray] with pip or uv."
        ) from None

    run_tray()


cli.add_command(voices)
