"""`tapeback summarize`: a summary for a note that is already there."""

from pathlib import Path
from typing import get_args

import click

from tapeback._interrupts import ends_as_asked
from tapeback.settings import LLMProvider, SummaryTemplate, get_settings
from tapeback.summarizer import (
    extract_transcript_from_markdown,
    format_summary_markdown,
    inject_summary_into_markdown,
    masked_preview,
    note_has_room_speakers,
    summarize_note,
)
from tapeback.vault import read_note


@click.command()
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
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
@ends_as_asked()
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

    path = Path(file)
    md_content = read_note(path)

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
    try:
        summary = summarize_note(md_content, transcript, settings)
    except click.ClickException:
        raise
    except Exception as exc:  # each provider's SDK has errors of its own
        raise click.ClickException(f"Summarization failed: {exc}") from exc
    summary_md = format_summary_markdown(summary)
    new_content = inject_summary_into_markdown(md_content, summary_md)
    path.write_text(new_content)
    click.echo(f"Summary added to {path}", err=True)
