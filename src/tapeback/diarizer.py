"""Who said what: the engine that tells the speakers apart, and their labels on the words."""

import contextlib
import wave
from collections.abc import Callable, Mapping
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np

from tapeback import const
from tapeback.channel import classify_segment_by_channel, load_stereo_channels
from tapeback.models import Diarization, DiarizationSegment, Segment, Word
from tapeback.settings import Settings

__all__ = [
    "SpeakersUnknown",
    "assign_speakers",
    "consolidate_segments",
    "find_speakers",
    "merge_channel_segments",
]


class SpeakersUnknown(RuntimeError):
    """The engine could not run at all; the note goes on without speakers and says why."""


def find_speakers(
    settings: Settings, audio_path: Path, on_status: Callable[[str], None]
) -> Diarization:
    """The speakers of a 16 kHz mono WAV by the engine chosen, one label a person."""
    try:
        if settings.diarize_engine == "pyannote":
            from tapeback import _pyannote

            return _pyannote.diarize(settings, audio_path, on_status)
        from tapeback import _nemotron

        return _nemotron.diarize(settings, audio_path, on_status)
    except Exception as exc:
        # Native code, a network and model files lie under either engine, each with errors of
        # its own, and the transcript is worth its note whatever they do.
        why = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        # The note quotes it, and a note may go to an LLM.
        raise SpeakersUnknown(why.replace(str(Path.home()), "~")) from exc


def merge_channel_segments(
    mic_segments: list[Segment],
    monitor_segments: list[Segment],
    pause_threshold: float,
) -> list[Segment]:
    """Merge segments from both channels, sorted by start time.

    After sorting, consecutive segments from the same speaker are consolidated
    (see consolidate_segments).  Overlapping segments from different speakers are
    kept separate.
    """
    merged = sorted(mic_segments + monitor_segments, key=lambda s: s.start)
    return consolidate_segments(merged, pause_threshold)


def consolidate_segments(segments: list[Segment], pause_threshold: float) -> list[Segment]:
    """Merge consecutive segments from the same speaker into one, as the note's blocks are.

    Only across a gap shorter than pause_threshold, and not past const.MAX_BLOCK_SECONDS:
    merging every run of one speaker made a call in which only the user was heard one
    segment, which the note's block cap could not cut. Handles both adjacent and
    overlapping segments.  Preserves word lists by concatenation, unless one of the two has
    none: the note is made of the words, and would lose that one's text.
    """
    if not segments:
        return []

    result: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        prev = result[-1]
        if (
            prev.speaker
            and prev.speaker == seg.speaker
            and seg.start - prev.end < pause_threshold
            and max(prev.end, seg.end) - prev.start < const.MAX_BLOCK_SECONDS
        ):
            # Merge: extend previous segment
            words = prev.words + seg.words if prev.words and seg.words else None
            sources = [d for d in (prev.source_duration, seg.source_duration) if d is not None]
            result[-1] = Segment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=prev.text + " " + seg.text,
                words=words,
                speaker=prev.speaker,
                source_duration=max(sources, default=None),
            )
        else:
            result.append(seg)

    return result


def _find_speaker_for_time(
    start: float,
    end: float,
    diarization_segments: list[DiarizationSegment],
    *,
    nearest: bool,
) -> str | None:
    """The speaker whose turn covers the most of a time range; of equal ones, the first in the
    list, and so for a word without a length the first whose turn it lies in."""
    best_speaker = None
    best_overlap = 0.0

    for dseg in diarization_segments:
        overlap = max(0.0, min(end, dseg.end) - max(start, dseg.start))
        inside = start == end and dseg.start <= start <= dseg.end
        if overlap > best_overlap or (inside and best_speaker is None):
            best_overlap = overlap
            best_speaker = dseg.speaker

    # No overlap — find nearest segment
    if nearest and best_speaker is None:
        mid = (start + end) / 2
        min_dist = float("inf")
        for dseg in diarization_segments:
            dist = min(abs(mid - dseg.start), abs(mid - dseg.end))
            if dist < min_dist:
                min_dist = dist
                best_speaker = dseg.speaker

    return best_speaker


def _resegment_by_words(
    segment: Segment, diarization: Diarization, *, nearest: bool
) -> list[tuple[Segment, str | None]]:
    """Split at speaker changes, leaving unmatched mic speech in its own run."""
    turns = diarization.segments
    if not segment.words:
        speaker = _find_speaker_for_time(segment.start, segment.end, turns, nearest=nearest)
        return [(segment, speaker)]

    runs: list[tuple[str | None, list[Word]]] = []
    for word in segment.words:
        speaker = _find_speaker_for_time(word.start, word.end, turns, nearest=nearest)
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append(word)
        else:
            runs.append((speaker, [word]))

    result: list[tuple[Segment, str | None]] = []
    if diarization.engine == "pyannote":
        runs = [
            run
            for _, group in groupby(runs, key=lambda run: run[0] is None)
            for run in _fold_short_runs(list(group))
        ]
    for speaker, words in runs:
        text = "".join(w.word for w in words).strip()
        if text:
            result.append(
                (
                    Segment(
                        start=words[0].start,
                        end=words[-1].end,
                        text=text,
                        words=words,
                        source_duration=segment.source_duration or segment.end - segment.start,
                    ),
                    speaker,
                )
            )

    return result if result else [(segment, None)]


def _run_seconds(words: list[Word]) -> float:
    return words[-1].end - words[0].start


def _fold_short_runs(
    runs: list[tuple[str | None, list[Word]]],
) -> list[tuple[str | None, list[Word]]]:
    """Give a run of words shorter than a second to the speech around it.

    pyannote's turns are not word-accurate: under a second, another speaker is mostly a
    boundary placed a word or two off, or a cluster made of such words. Kept on its own
    line, it added a speaker who was not in the meeting. The words stay, with the run
    before them, or with the one after when they open the segment. A segment of short
    runs only stays whole, under the speaker of its longest run.

    Nemotron's short runs are replies, and its words are left as they are (ADR-023).
    """
    if all(_run_seconds(words) < const.MIN_SEGMENT_DURATION for _, words in runs):
        speaker = max(runs, key=lambda run: _run_seconds(run[1]))[0]
        return [(speaker, [word for _, words in runs for word in words])]

    folded: list[tuple[str | None, list[Word]]] = []
    opening: list[Word] = []
    for speaker, words in runs:
        if _run_seconds(words) < const.MIN_SEGMENT_DURATION:
            if folded:
                folded[-1][1].extend(words)
            else:
                opening.extend(words)
        elif folded and folded[-1][0] == speaker:
            folded[-1][1].extend(words)
        else:
            folded.append((speaker, opening + words))
            opening = []
    return folded


def _resolve_speaker_label(
    diarized_speaker: str,
    channel: str | None,
    speaker_order: list[str],
    user_speaker: str | None,
    names: Mapping[str, str],
    numbered_label: str,
) -> str:
    """Pick a display label for a diarized speaker, honouring channel override: a known
    voice's name, else "Speaker N" counted among the speakers without one."""
    if channel == "mic":
        return const.SPEAKER_YOU
    if channel is None and user_speaker and diarized_speaker == user_speaker:
        return const.SPEAKER_YOU
    if diarized_speaker in names:
        return names[diarized_speaker]
    unnamed = [s for s in speaker_order if s != user_speaker and s not in names]
    idx = unnamed.index(diarized_speaker) + 1 if diarized_speaker in unnamed else len(unnamed) + 1
    return numbered_label.format(idx)


def _classify_sub_segment(
    sub_seg: Segment,
    stereo_data: tuple[np.ndarray, np.ndarray, int] | None,
) -> str | None:
    """Classify a sub-segment by channel energy, or None if no stereo data."""
    if stereo_data is None:
        return None
    mic, monitor, sr = stereo_data
    return classify_segment_by_channel(sub_seg.start, sub_seg.end, mic, monitor, sr)


def _label_from_channel_only(channel: str | None) -> str | None:
    """Fallback label when no speaker could be assigned to a sub-segment."""
    if channel == "mic":
        return const.SPEAKER_YOU
    if channel == "monitor":
        return const.SPEAKER_LABEL_FMT.format(1)
    return None


def assign_speakers(
    segments: list[Segment],
    diarization: Diarization,
    user_speaker: str | None = None,
    stereo_wav: Path | None = None,
    names: Mapping[str, str] | None = None,
    *,
    room: bool = False,
) -> list[Segment]:
    """Assign speaker labels to each Segment based on channel energy + diarization.

    For segments with word timestamps, splits at diarization speaker boundaries
    so that words from different speakers become separate segments.

    When stereo_wav is provided, per-segment channel energy determines
    "You" (mic-dominant) vs "Others" (monitor-dominant). Ambiguous segments
    fall back to the diarized speaker and user_speaker.

    Speaker naming:
    - mic-dominant or user_speaker -> "You"
    - a diarized speaker in names -> that name (a known voice, or the one `--with` names)
    - Others -> "Speaker 1", "Speaker 2", ... (numbered by appearance order)
    - Room pass -> "Room N", or "Room" when none of the turns match

    Does NOT mutate input segments — creates new ones.
    """
    if not diarization.segments:
        return (
            [replace(s, speaker=const.SPEAKER_ROOM) for s in segments] if room else list(segments)
        )
    numbered_label = const.SPEAKER_ROOM_LABEL_FMT if room else const.SPEAKER_LABEL_FMT

    stereo_data: tuple[np.ndarray, np.ndarray, int] | None = None
    if stereo_wav is not None:
        with contextlib.suppress(ValueError, wave.Error):
            stereo_data = load_stereo_channels(stereo_wav)

    speaker_order: list[str] = []
    result: list[Segment] = []

    for seg in segments:
        for sub_seg, speaker in _resegment_by_words(seg, diarization, nearest=not room):
            if speaker and speaker not in speaker_order:
                speaker_order.append(speaker)

            channel = _classify_sub_segment(sub_seg, stereo_data)
            if speaker:
                label: str | None = _resolve_speaker_label(
                    speaker,
                    channel,
                    speaker_order,
                    user_speaker,
                    names or {},
                    numbered_label,
                )
            else:
                label = const.SPEAKER_ROOM if room else _label_from_channel_only(channel)

            result.append(replace(sub_seg, speaker=label))

    return result
