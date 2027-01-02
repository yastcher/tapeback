import hashlib
import re
from dataclasses import dataclass, replace
from statistics import fmean

from tapeback import const
from tapeback._quality import has_speech, is_hum, strip_hallucinations
from tapeback._stt_models import ENGINE_MODELS
from tapeback.models import Gap, GapCause, Segment

# Words with probability below this are marked as uncertain (italic in markdown).
# 0.35 is tuned for multilingual speech: English loanwords inside Russian sentences
# (code-switching) often come back with 0.3-0.5 probability even when correct.
WORD_LOW_CONFIDENCE = 0.35
# How sure Whisper has to be, on average, of the words of a line under const.MIN_SEGMENT_DURATION.
# On recorded calls it was that sure of 70% of such lines and of 95% of the longer ones.
SURE_OF_A_SHORT_LINE = 0.7
# A pause this long starts a new line of the same speaker. Whisper hides the pauses inside its
# segments, and the engine's models end one at each: at Whisper's second their speech falls to bits,
# at two it has as many lines as Whisper's (docs/spec/2026-12-27-speech-models.md).
LINE_PAUSE_SECONDS = 1.0
ENGINE_LINE_PAUSE_SECONDS = 2.0
# A transcript line as _format_segments_block writes it, `[01:02:03] **Name:** text`:
# its hours, minutes, seconds and speaker, for the code that reads a note back.
ROOM_SPEAKERS_FIELD = "room_speakers: true"
SPEAKER_LINE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\] \*\*([^*\n]+):\*\* ", re.MULTILINE)
# What stands above the transcript: the front matter, then a summary if there is one, and the title.
FRONT_MATTER = re.compile(r"\A---\n(.*?)^---\n", re.MULTILINE | re.DOTALL)
# To the rule under it, the next heading or the transcript.
_SUMMARY_SECTION = re.compile(r"\n?^## Summary\n(?:(?!#{1,2} |---\n).*\n)*(?:---\n)?", re.MULTILINE)
_SUMMARY_HASH = re.compile(r"""^summary_hash: *["']?(\w+)["']? *\n""", re.MULTILINE)
# Since the version that leaves a hash of every summary, a note says this too.
_MODEL_FIELD = re.compile(r"^stt_model: ", re.MULTILINE)
# A summary as the versions before that wrote it, and a part of it that somebody has changed.
_OLDER_SUMMARY = re.compile(
    r"\n?## Summary\n\n(?:(?!#).*\n)+?"
    r"(?:\n### Action Items\n\n(?:- \[ \] \*\*.+?:\*\* .+\n)+\n)?"
    r"(?:\n### Key Decisions\n\n(?:- .+\n)+\n)?"
    r"\n---\n"
)
_OLDER_PARTS = re.compile(r"^(?:### Action Items|### Key Decisions|---)$", re.MULTILINE)
# What the transcript begins with: its title, whatever that says by now and whatever somebody has
# written under it, told by the line about its length, or by the first thing said; or that alone.
_WORDS = r"(?:(?!#{1,6} |---\n).*\n)*?"
_LENGTH, _SAID = r"\*\*Duration:\*\* .+ \| \*\*Language:\*\* ", r"\[\d{2}:\d{2}:\d{2}\] "
_BEGINNINGS = tuple(
    re.compile(f"^{beginning}", re.MULTILINE)
    for beginning in (
        rf"# .+\n{_WORDS}{_LENGTH}",
        _LENGTH,
        rf"# .+\n{_WORDS}(?:---\n{_WORDS})?{_SAID}",
        _SAID,
    )
)
# Notes of 0.9 had the transcript twice, as You and Other first. The second has the speakers.
_RAW_TRANSCRIPT = re.compile(
    r"^## Transcript\n.*?^## Diarized Transcript\n+", re.MULTILINE | re.DOTALL
)
# The notice with the command that runs a recording again, as format_markdown writes it.
RUN_AGAIN = re.compile(
    r"^> \[!warning\] .* To try again, run `.*` in the vault.*\n\n", re.MULTILINE
)


def transcript_start(markdown: str) -> int:
    """Where the transcript of a note begins; the end of a note that has none."""
    found = (beginning.search(markdown) for beginning in _BEGINNINGS)
    return next((match.start() for match in found if match), len(markdown))


def transcript_of(markdown: str) -> str:
    """A note from its transcript on, and of two halves the one with the speakers."""
    return _RAW_TRANSCRIPT.sub("", markdown[transcript_start(markdown) :])


@dataclass(frozen=True)
class WrittenSummary:
    """The summary tapeback has put into a note."""

    start: int
    end: int
    as_written: bool  # nobody has changed a word of it


def summary_of(markdown: str) -> WrittenSummary | None:
    """Told by the hash in the front matter (ADR-026): what else stands under such a heading is
    somebody's own, unless a part of it is in tapeback's form. The notes of older versions have no
    hash, and there the form alone tells."""
    front = FRONT_MATTER.match(markdown)
    about = front[0] if front else ""
    sections = list(_SUMMARY_SECTION.finditer(markdown, len(about), transcript_start(markdown)))
    left = _SUMMARY_HASH.search(about)
    if left is None and _MODEL_FIELD.search(about):
        return None
    same = [
        section
        for section in sections
        if (_hash(section[0]) == left[1] if left else _OLDER_SUMMARY.fullmatch(section[0]))
    ]
    found = same or [section for section in sections if _OLDER_PARTS.search(section[0])]
    return WrittenSummary(*found[0].span(), bool(same)) if found else None


def remember_summary(markdown: str, start: int) -> str:
    """The note with the hash of the summary that begins there."""
    front = FRONT_MATTER.match(markdown)
    section = _SUMMARY_SECTION.match(markdown, start, transcript_start(markdown))
    if not front or not section:
        return markdown
    about = _SUMMARY_HASH.sub("", front[0]).removesuffix("---\n")
    return f'{about}summary_hash: "{_hash(section[0])}"\n---\n{markdown[front.end() :]}'


def _hash(section: str) -> str:
    """Of its words alone: an editor moves empty lines and spaces about."""
    words = [line.strip() for line in section.splitlines() if line.strip() not in ("", "---")]
    return hashlib.sha256("\n".join(words).encode()).hexdigest()[:8]


IN_PROGRESS = "recording in progress"
LIVE_TITLE = "# Live Transcript "


def _hms(seconds: float) -> tuple[int, int, int]:
    """Whole hours, minutes and seconds of a time, which is never negative here."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return hours, minutes, secs


def _format_timecode(seconds: float) -> str:
    """Format seconds as [HH:MM:SS]."""
    return f"[{_format_duration_hms(seconds)}]"


def _format_duration_human(seconds: float) -> str:
    """Format duration as human-readable string (e.g. '1h 23m 45s')."""
    hours, minutes, secs = _hms(seconds)

    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _format_duration_hms(seconds: float) -> str:
    """Format duration as HH:MM:SS."""
    hours, minutes, secs = _hms(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _merge_consecutive_speakers(
    segments: list[Segment],
    pause_threshold: float = LINE_PAUSE_SECONDS,
    max_block_seconds: float = const.MAX_BLOCK_SECONDS,
) -> list[tuple[float, str | None, str]]:
    """Merge consecutive segments from the same speaker into one block.

    Segments from the same speaker are NOT merged when the gap between them
    exceeds pause_threshold — this preserves intentional pauses within a
    single speaker's speech.

    A block is also closed once it spans max_block_seconds, so an uninterrupted
    monologue still gets timecodes to navigate by.

    Returns list of (start_time, speaker, merged_text).
    """
    if not segments:
        return []

    merged: list[tuple[float, str | None, str]] = []
    current_start = segments[0].start
    current_end = segments[0].end
    current_speaker = segments[0].speaker
    current_texts = [segments[0].text]

    for seg in segments[1:]:
        gap = seg.start - current_end
        too_long = seg.end - current_start >= max_block_seconds
        if seg.speaker == current_speaker and gap < pause_threshold and not too_long:
            current_texts.append(seg.text)
            current_end = seg.end
        else:
            merged.append((current_start, current_speaker, " ".join(current_texts)))
            current_start = seg.start
            current_end = seg.end
            current_speaker = seg.speaker
            current_texts = [seg.text]

    merged.append((current_start, current_speaker, " ".join(current_texts)))
    return merged


def _mark_low_confidence_words(segment: Segment) -> Segment:
    """Create a new Segment with low-confidence words marked in italic.

    Consecutive low-confidence words are grouped into a single italic span:
    ``*Sorry could you* repeat`` instead of ``*Sorry* *could* *you* repeat``.
    """
    if not segment.words:
        return segment

    parts: list[str] = []
    low_group: list[str] = []

    for word in segment.words:
        text = word.word.strip()
        if not text:
            continue
        if word.probability < WORD_LOW_CONFIDENCE:
            low_group.append(text)
        else:
            if low_group:
                parts.append(f"*{' '.join(low_group)}*")
                low_group = []
            parts.append(text)

    if low_group:
        parts.append(f"*{' '.join(low_group)}*")

    if not parts:
        return segment

    return Segment(
        start=segment.start,
        end=segment.end,
        text=" ".join(parts),
        words=segment.words,
        speaker=segment.speaker,
    )


def _strip_hallucinated_text(segment: Segment) -> Segment:
    """Drop subtitle-corpus phrases from a segment's text.

    A cleaned segment loses its words: the italic pass rebuilds the text from them and
    would put the phrase back, so its unsure words go unmarked. Rendering is the last
    stage, and nothing after it needs their timings.
    """
    cleaned = strip_hallucinations(segment.text)
    if cleaned == segment.text:
        return segment
    return replace(segment, text=cleaned, words=None)


def _is_noise(segment: Segment) -> bool:
    """A hum, or a guess too short to be believed.

    A piece diarization rebuilt from a segment's words is measured by that segment:
    the words of a longer segment can span less than a second. Text without words comes
    from a cloud model, which does not say how sure it is.
    """
    own = segment.end - segment.start
    duration = max(own, segment.source_duration or 0.0)
    if is_hum(segment.text, cut_out=duration > own):
        return True
    words = segment.words
    return (
        duration < const.MIN_SEGMENT_DURATION
        and bool(words)
        and fmean(w.probability for w in words) < SURE_OF_A_SHORT_LINE
    )


def _format_segments_block(segments: list[Segment], stt_model: str) -> list[str]:
    """Format a list of segments into timecoded markdown lines.

    Low-confidence words (probability < WORD_LOW_CONFIDENCE) are marked with *italics*.
    """
    by_engine = stt_model in ENGINE_MODELS
    kept = [s for s in segments if not _is_noise(s)]
    if not by_engine:  # these make up no subtitles over silence
        kept = [_strip_hallucinated_text(s) for s in kept]
    kept = [s for s in kept if has_speech(s.text)]
    kept = [_mark_low_confidence_words(s) for s in kept]
    pause = ENGINE_LINE_PAUSE_SECONDS if by_engine else LINE_PAUSE_SECONDS
    merged = _merge_consecutive_speakers(kept, pause)

    lines: list[str] = []
    for start_time, speaker, text in merged:
        timecode = _format_timecode(start_time)

        if speaker:
            lines.append(f"{timecode} **{speaker}:** {text}")
        else:
            lines.append(f"{timecode} {text}")
        lines.append("")

    return lines


@dataclass(frozen=True)
class TranscriptMeta:
    """Everything the note needs that is not the transcript itself.

    Grouped rather than passed as loose arguments: these all describe the run, they
    all come from the same place in the pipeline, and the parameter list had grown
    past the point where call sites stayed readable.
    """

    session_name: str
    audio_rel_path: str
    duration_seconds: float
    language: str
    # As TAPEBACK_STT_MODEL and `process --model` take it: two notes of one recording may differ
    # by nothing else.
    stt_model: str
    # True when transcription was interrupted and the note covers only part of the
    # recording. A partial transcript that looks complete is worse than none, because
    # nothing prompts a re-run: `run_again` tells the reader of it.
    partial: bool = False
    # True when the system audio held no sound for the whole recording: the note then
    # carries the user's side only, which nothing else in it would say.
    monitor_silent: bool = False
    gaps: tuple[Gap, ...] = ()
    room_speakers: bool = False
    # What went wrong and another run may mend, each with that run's command.
    run_again: tuple[tuple[str, str], ...] = ()


_GAP_CAUSES: dict[GapCause, str] = {
    "restarted": "its recorder stopped and was restarted",
    "not restarted": "its recorder stopped and could not be restarted",
    "no sound": "no sound reached its recorder",
}


def _never_recorded(channel: str, meta: TranscriptMeta) -> bool:
    """Whether one gap is the whole recording, to the second the note counts in."""
    return any(
        gap.channel == channel and gap.start < 1 and gap.end > meta.duration_seconds - 1
        for gap in meta.gaps
    )


def _session_date_time(session_name: str) -> tuple[str, str]:
    """The date and HH:MM of a session named YYYY-MM-DD_HH-MM-SS; 00:00 if it has no time."""
    parts = session_name.split("_")
    time_str = parts[1].replace("-", ":") if len(parts) > 1 else "00:00"
    return parts[0], ":".join(time_str.split(":")[:2])


def format_markdown(segments: list[Segment], meta: TranscriptMeta) -> str:
    """Generate markdown with YAML front matter and one transcript.

    Left out are hums, and guesses under a second (_is_noise).
    Each segment starts with [HH:MM:SS] timecode.
    """
    date_str, time_display = _session_date_time(meta.session_name)

    duration_hms = _format_duration_hms(meta.duration_seconds)
    duration_human = _format_duration_human(meta.duration_seconds)

    lines = [
        "---",
        f"date: {date_str}",
        f'time: "{time_display}"',
        f'duration: "{duration_hms}"',
        f"language: {meta.language}",
        f"stt_model: {meta.stt_model}",
        f'audio: "[[{meta.audio_rel_path}]]"',
        "tags:",
        "  - meeting",
        "  - transcript",
    ]
    if meta.partial:
        lines.append("  - partial")
        lines.append("partial: true")
    if meta.room_speakers:
        lines.append(ROOM_SPEAKERS_FIELD)
    lines += [
        "---",
        "",
        f"# Meeting {date_str} {time_display}",
        "",
        f"**Duration:** {duration_human} | **Language:** {meta.language}",
        "",
    ]
    if meta.monitor_silent and not _never_recorded("monitor", meta):
        lines.append(
            "> [!warning] The system audio was silent for the whole recording, so only your "
            "side is here: if others spoke, the meeting app played to an output tapeback "
            "did not record."
        )
        lines.append("")
    for wrong, again in meta.run_again:
        lines.append(f"> [!warning] {wrong}. To try again, {again}.")
        lines.append("")
    for gap in meta.gaps:
        name = const.CHANNEL_NAMES[gap.channel].capitalize()
        span = f"{_format_duration_hms(gap.start)} to {_format_duration_hms(gap.end)}"
        lines.append(f"> [!warning] {name} was not recorded from {span}: {_GAP_CAUSES[gap.cause]}.")
        lines.append("")
    lines += ["---", ""]
    lines.extend(_format_segments_block(segments, meta.stt_model))

    return "\n".join(lines)


def format_live_markdown(
    segments: list[Segment],
    session_name: str,
    language: str,
    stt_model: str,
    status: str = IN_PROGRESS,
) -> str:
    """Generate a simplified live markdown transcript (no duration).

    Updated atomically during recording so the user can open it mid-meeting.
    Replaced by the final polished transcript after recording stops.
    """
    date_str, time_display = _session_date_time(session_name)

    lines = [
        f"{LIVE_TITLE}{date_str} {time_display}",
        "",
        f"**Language:** {language} | **Status:** {status}",
        "",
        "---",
        "",
    ]

    if segments:
        lines.extend(_format_segments_block(segments, stt_model))
    else:
        lines.append("*Waiting for first transcription cycle...*")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*Live preview. Final transcript with diarization will replace this file.*")
    lines.append("")

    return "\n".join(lines)
