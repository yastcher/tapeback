"""Meeting summarization via LLM — extract summary, action items, key decisions."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from string import Template

import click

from tapeback import _llm, const
from tapeback._errors import TapebackError
from tapeback._mask import Masker
from tapeback._speaker_name import is_room_label, speaker_name_problem
from tapeback.formatter import (
    FRONT_MATTER,
    ROOM_SPEAKERS_FIELD,
    RUN_AGAIN,
    SPEAKER_LINE,
    TRANSCRIPT_TITLE,
)
from tapeback.models import ActionItem, Summary
from tapeback.settings import Settings, SummaryTemplate
from tapeback.vault import read_note, rewrite_note

_SYSTEM_PROMPT = Template("""\
You analyze meeting transcripts and extract structured information.

You MUST respond with valid JSON only. No markdown, no explanation, no preamble.

Each transcript line is a timecode, a speaker label and what was said. $speaker_context \
These labels come from audio analysis and may be wrong where voices overlap.

JSON schema:
{
  "brief": "2-3 sentence summary of the meeting",
  "action_items": [
    {
      "assignee": "$assignee_format",
      "action": "what was promised or assigned",
      "deadline": "deadline if mentioned, null otherwise"
    }
  ],
  "key_decisions": ["decision 1", "decision 2"],
  "is_trivial": false
}

Rules:
- $assignee_rule
- action_items: only explicit commitments. "I'll send the report by Friday" = action item. \
"We should think about it" = NOT an action item.
- key_decisions: only decisions that were agreed upon, not suggestions or open questions
- is_trivial: true ONLY if the meeting had no substantive content \
(small talk, tech issues, scheduling only)
- If is_trivial is true, brief should say so. action_items and key_decisions should be empty.
- Write in the same language as the transcript
- Keep brief concise — 2-3 sentences max, no filler""")

_RETRY_PROMPT = "Respond with valid JSON only. No other text."
_UNKNOWN_ASSIGNEE = "Unknown"
_TEMPLATE_FOCUS: dict[SummaryTemplate, str] = {
    "standup": "Focus on completed work, planned work, and blockers.",
    "customer-sync": "Focus on customer needs, open questions, and next steps.",
    "project-update": "Focus on progress, upcoming milestones, and risks.",
}
_MAX_TEMPLATE_BYTES = 8 * 1024

# "The same language as the transcript" was not enough: a 4B local model followed the
# language of these English instructions and summarised a Russian meeting in English.
# The note knows its language (Whisper's code), so the prompt names it.
_LANGUAGE_RULE = (
    "- The transcript is in {language} (ISO 639-1): write the brief, the actions and the "
    "decisions in that language, whatever the language of these instructions"
)
# A language code as Whisper writes it; anything else in the field is not passed on.
_LANGUAGE_CODE = re.compile(r"^language: ([a-z]{2,3})$", re.MULTILINE)

# The summary as format_summary_markdown writes it, to the rule it ends with.
_SUMMARY = re.compile(r"\n?^## Summary\n.*?(?:^---\n|\Z)", re.MULTILINE | re.DOTALL)
# A title that is more than the date and time tapeback names a recording by.
_NAMED_TITLE = re.compile(r"\A# Meeting (?!\d{4}-\d\d-\d\d \d\d:\d\d$).*", re.MULTILINE)

# A diarized note used to print the raw You/Other transcript and then the diarized
# copy of the same text. Only the copy is sent: the raw half doubled the input.
_RAW_TRANSCRIPT = re.compile(
    r"^## Transcript\n.*?^## Diarized Transcript\n+", re.MULTILINE | re.DOTALL
)


def _strip_markdown_fences(raw: str) -> str:
    """Strip markdown code fences (```json ... ```) from LLM response."""
    stripped = raw.strip()
    if stripped.startswith("```"):
        # Remove opening fence (```json or ```)
        first_newline = stripped.index("\n")
        stripped = stripped[first_newline + 1 :]
    if stripped.endswith("```"):
        stripped = stripped[:-3]
    return stripped.strip()


def _parse_response(raw: str) -> Summary:
    """Parse JSON response into Summary dataclass."""
    data = json.loads(_strip_markdown_fences(raw))
    action_items = [
        ActionItem(
            assignee=item["assignee"],
            action=item["action"],
            deadline=item.get("deadline"),
        )
        for item in data.get("action_items", [])
    ]
    return Summary(
        brief=data["brief"],
        action_items=action_items,
        key_decisions=data.get("key_decisions", []),
        is_trivial=data.get("is_trivial", False),
    )


def _ask_summary(
    ask: Callable[[str, str], str], prompt: str, transcript: str
) -> tuple[Summary | None, int]:
    """Leave an invalid reply and its parsing exception out of the reported failure."""
    raw = ask(prompt, transcript)
    try:
        summary = _parse_response(raw)
    except (AttributeError, KeyError, TypeError, ValueError):
        summary = None
    return summary, len(raw)


def _summary_texts(summary: Summary) -> list[str]:
    """Every free-text field of a Summary, for scanning."""
    texts = [summary.brief, *summary.key_decisions]
    for item in summary.action_items:
        texts += [item.assignee, item.action]
        if item.deadline is not None:
            texts.append(item.deadline)
    return texts


def _unmask_summary(summary: Summary, masker: Masker) -> Summary:
    """Put the real PII back into the parsed summary — the vault is local.

    Restoring after JSON parsing rather than on the raw response is deliberate: an
    original value may contain a quote or a backslash, which would corrupt the document
    if substituted back before `json.loads`.
    """
    summary.brief = masker.unmask(summary.brief)
    summary.key_decisions = [masker.unmask(decision) for decision in summary.key_decisions]
    for item in summary.action_items:
        item.assignee = masker.unmask(item.assignee)
        item.action = masker.unmask(item.action)
        if item.deadline is not None:
            item.deadline = masker.unmask(item.deadline)

    residue = sorted(
        {p for text in _summary_texts(summary) for p in masker.residual_placeholders(text)}
    )
    if residue:
        click.echo(
            f"Warning: summary keeps unresolved placeholders ({', '.join(residue)}) — "
            "the model altered them, so those values could not be restored.",
            err=True,
        )
    return summary


def masked_preview(
    transcript: str, settings: Settings, *, room_speakers: bool = False
) -> tuple[str, dict[str, int]]:
    """The transcript and custom instructions `summarize` would send, with mask counts.

    Nothing is sent and no API key is needed. Exists because the built-in rules match
    nothing on a typical spoken transcript, so "masking is on" is otherwise unfalsifiable
    from the outside.
    """
    masker = _masker(transcript, settings, room_speakers=room_speakers)
    masked = _masked_transcript(transcript, settings, masker)
    if settings.summary_template == "custom":
        _, custom = _masked_prompt_and_custom_template(
            settings, masker, room_speakers=room_speakers
        )
        masked += f"\nCustom template instructions:\n{custom}"
    return masked, masker.counts


def _masker(transcript: str, settings: Settings, *, room_speakers: bool) -> Masker:
    """Mask actual speaker names, including configured names and user-supplied terms."""
    labels = (line[3] for line in SPEAKER_LINE.findall(transcript))
    names = {n for n in labels if not (room_speakers and is_room_label(n))}
    names |= {settings.your_name, settings.other_name}
    names = {n for n in names if speaker_name_problem(n, reserved=[const.SPEAKER_YOU]) is None}
    terms = ",".join([settings.mask_terms, *sorted(names)])
    return Masker(enabled=settings.mask_pii, terms=terms)


def _masked_transcript(transcript: str, settings: Settings, masker: Masker) -> str:
    """A name given to the recording goes whole: made into a file's name, it has dashes where the
    terms have spaces, and the mask would not know it."""
    if settings.mask_pii:
        transcript = _NAMED_TITLE.sub("# Meeting", transcript)
    return masker.mask(transcript)


def _read_template(filename: str) -> str:
    if not filename:
        raise click.ClickException("Set TAPEBACK_SUMMARY_TEMPLATE_FILE or pass --template-file.")
    try:
        path = Path(filename).expanduser().resolve(strict=True)
        if (
            path.suffix.lower() not in {".md", ".txt"}
            or path.name.startswith(".env")
            or not path.is_file()
        ):
            raise click.ClickException("Use a regular .md or .txt file for the summary template.")
        with path.open("rb") as source:
            content = source.read(_MAX_TEMPLATE_BYTES + 1)
        if len(content) > _MAX_TEMPLATE_BYTES:
            raise click.ClickException(
                f"The summary template must be at most {_MAX_TEMPLATE_BYTES} bytes."
            )
        text = content.decode("utf-8").strip()
    except (OSError, RuntimeError, ValueError):
        raise click.ClickException(
            "Could not read the summary template as UTF-8. Check the template file path."
        ) from None
    if not text or "\0" in text:
        raise click.ClickException("The summary template must contain text.")
    return text


def _masked_prompt_and_custom_template(
    settings: Settings, masker: Masker, *, room_speakers: bool
) -> tuple[str, str]:
    if room_speakers:
        first, second = (masker.mask(const.SPEAKER_ROOM_LABEL_FMT.format(n)) for n in (1, 2))
        anonymous = masker.mask(const.SPEAKER_ROOM)
        unknown = masker.mask(_UNKNOWN_ASSIGNEE)
        context = (
            f'"{first}" and "{second}" label speakers on the microphone. The recorder may be '
            f'one of them; do not guess which. "{anonymous}" is speech with no matched speaker. '
            "Labels on the system-audio side still refer to remote speakers."
        )
        assignee_format = f"exact speaker label from transcript or '{unknown}'"
        assignee_rule = (
            f'Use exact speaker labels. If "{anonymous}" makes a commitment with no named '
            f'assignee, use "{unknown}". Do not guess who made it.'
        )
    else:
        recorder = masker.mask(settings.your_name)
        context = (
            f'"{recorder}" is the person who recorded the meeting. The others go by name where '
            'their voices are known, otherwise "Speaker 1", "Speaker 2" and so on, '
            'or "Other" when their voices were not told apart.'
        )
        assignee_format = f"exact speaker label from transcript (e.g. '{recorder}', 'Speaker 1')"
        assignee_rule = (
            f'Use EXACT speaker labels from the transcript (e.g. "{recorder}", "Speaker 1")'
        )
    prompt = _SYSTEM_PROMPT.substitute(
        speaker_context=context, assignee_format=assignee_format, assignee_rule=assignee_rule
    )
    custom = ""
    if settings.summary_template == "custom":
        custom = masker.mask(_read_template(settings.summary_template_file))
    return prompt, custom


def _template_instructions(focus: str) -> str:
    if not focus:
        return ""
    return (
        "\n\nTemplate for the brief only. Keep the JSON schema and language rule. "
        f"Do not add headings or sections.\n{focus}"
    )


def summarize(
    transcript: str, settings: Settings, *, language: str | None = None, room_speakers: bool = False
) -> Summary:
    """Send transcript to LLM, parse structured response, return Summary.

    With `mask_pii` on, the transcript and custom instructions use the same masking
    map. Every provider in the fallback chain and the JSON retry receive the masked
    text. The real values are restored only in the parsed summary.
    """
    masker = _masker(transcript, settings, room_speakers=room_speakers)
    masked = _masked_transcript(transcript, settings, masker)
    prompt, custom = _masked_prompt_and_custom_template(
        settings, masker, room_speakers=room_speakers
    )
    focus = custom or _TEMPLATE_FOCUS.get(settings.summary_template, "")
    instructions = _template_instructions(focus)
    rule = "\n" + _LANGUAGE_RULE.format(language=language) if language else ""
    with _llm.connected(settings) as ask:
        summary, reply_length = _ask_summary(ask, prompt + instructions + rule, masked)
        if summary is None:
            retry_prompt = (
                f"{_RETRY_PROMPT}\n{prompt}" if instructions or room_speakers else _RETRY_PROMPT
            )
            summary, reply_length = _ask_summary(ask, retry_prompt + instructions + rule, masked)
    if summary is None:
        raise RuntimeError(f"Failed to parse LLM response after retry ({reply_length} characters).")
    summary = _unmask_summary(summary, masker)
    if room_speakers:
        for item in summary.action_items:
            if isinstance(item.assignee, str) and item.assignee.strip().casefold() == (
                const.SPEAKER_ROOM.casefold()
            ):
                item.assignee = _UNKNOWN_ASSIGNEE
    return summary


def format_summary_markdown(summary: Summary) -> str:
    """Convert Summary to markdown string for insertion into transcript file."""
    lines = ["\n## Summary\n", summary.brief, ""]

    if not summary.is_trivial:
        if summary.action_items:
            lines.append("\n### Action Items\n")
            for item in summary.action_items:
                deadline = f" by {item.deadline}" if item.deadline else ""
                lines.append(f"- [ ] **{item.assignee}:** {item.action}{deadline}")
            lines.append("")

        if summary.key_decisions:
            lines.append("\n### Key Decisions\n")
            for decision in summary.key_decisions:
                lines.append(f"- {decision}")
            lines.append("")

    lines.append("\n---\n")
    return "\n".join(lines)


def note_language(md_content: str) -> str | None:
    """The language code in a note's frontmatter, or None."""
    frontmatter = FRONT_MATTER.match(md_content)
    if frontmatter is None:
        return None
    code = _LANGUAGE_CODE.search(frontmatter.group(1))
    return code.group(1) if code else None


def note_has_room_speakers(md_content: str) -> bool:
    """Recognize generated Room labels only in notes that record their origin."""
    frontmatter = FRONT_MATTER.match(md_content)
    return frontmatter is not None and ROOM_SPEAKERS_FIELD in frontmatter.group(1).splitlines()


def summarize_note(md_content: str, transcript: str, settings: Settings) -> Summary:
    return summarize(
        transcript,
        settings,
        language=note_language(md_content),
        room_speakers=note_has_room_speakers(md_content),
    )


def extract_transcript_from_markdown(md_content: str) -> str:
    """Extract the transcript portion (from '# Meeting ...' onward).

    Skips YAML frontmatter, any existing summary section, the raw half of an older
    diarized note, and the command that runs the recording again: its --with may name
    somebody who never spoke, and masking knows the names of those who did.
    """
    # Find the transcript header
    match = TRANSCRIPT_TITLE.search(md_content)
    if match:
        return RUN_AGAIN.sub("", _RAW_TRANSCRIPT.sub("", md_content[match.start() :]))
    return ""


def inject_summary_into_markdown(existing_md: str, summary_md: str) -> str:
    """The note with this summary between its front matter and its transcript, in the place of the
    one it had. What a person has written there stays."""
    frontmatter = FRONT_MATTER.match(existing_md)
    start = frontmatter.end() if frontmatter else 0
    transcript = TRANSCRIPT_TITLE.search(existing_md, start)
    end = transcript.start() if transcript else start
    between = existing_md[start:end]
    had = _SUMMARY.search(between)
    before, after = (between[: had.start()], between[had.end() :]) if had else ("", between)
    return existing_md[:start] + before + summary_md + after + existing_md[end:]


def has_summary(md_content: str) -> bool:
    title = TRANSCRIPT_TITLE.search(md_content)
    return _SUMMARY.search(md_content, 0, title.start() if title else len(md_content)) is not None


def put_summary(path: Path, summary: Summary) -> None:
    """Into the note as it is now: the minutes the LLM took somebody may have worked on it."""
    text = format_summary_markdown(summary)
    if not rewrite_note(path, lambda now: inject_summary_into_markdown(now, text)):
        raise TapebackError(
            f"{path} is not there any more. To add a summary, run `tapeback summarize` on the "
            "note where it is now."
        )


def maybe_summarize(md_path: Path | str | None, settings: Settings) -> None:
    """Summarize a transcript file if summarization is enabled and API key is available.

    Called from CLI after saving transcript. Failures are non-fatal.
    """
    if md_path is None:
        return

    path = Path(md_path)

    if not settings.summarize:
        return

    if not _llm.provider_chain(settings):
        click.echo(
            "Warning: No LLM API key set, skipping summarization. "
            "Set TAPEBACK_LLM_API_KEY or a provider-specific API key environment variable.",
            err=True,
        )
        return

    try:
        md_content = read_note(path)
        transcript = extract_transcript_from_markdown(md_content)
        if not transcript.strip():
            click.echo("Warning: No transcript content found, skipping summarization.", err=True)
            return

        # No "Summarizing..." here: the pipeline reports the stage through its status
        # callback, which is what reaches the run record; printing it again doubled it.
        put_summary(path, summarize_note(md_content, transcript, settings))
        click.echo("Summary added.", err=True)
    except Exception as exc:
        click.echo(f"Warning: Summarization failed: {exc}", err=True)
