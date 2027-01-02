"""What a recording was told where it began, and what of it holds for whoever stops it (ADR-010).

The tray and another terminal have settings of their own. What the start refused stays refused,
what either would mask is masked, and the meeting goes no farther than the start was to send
it: not off this machine, and not to a company instead of an address the person named. A stop may
keep it nearer.
"""

import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Annotated, Any, TypedDict

from pydantic import AfterValidator, SecretStr

from tapeback import const
from tapeback._speaker_name import speaker_name_problem
from tapeback._stt_models import ENGINE_MODELS, WHISPER_LANGUAGES, WHISPER_SIZES, model_for, why_not
from tapeback._user_env import in_the_users_file
from tapeback.settings import Settings, env_name

# How far a meeting goes, and to which address. Companies are not told apart: a key is never
# kept with a recording, so which of them gets it is up to the stop, and its keys.
type _Place = tuple[int, str]
_HERE: _Place = (0, "")
_A_COMPANY: _Place = (3, "")

# Where the note goes, and which model hears the call: the language is the model's.
_VAULT = ("vault_path", "meetings_dir", "attachments_dir")
_MODEL = ("stt_model", "language")
_KEPT = (*_VAULT, *_MODEL, "llm_model", "llm_local_model")
# By their names: any other is a folder, or a place on the Hub.
_KNOWN_MODELS = {*ENGINE_MODELS, *WHISPER_SIZES}

# Stands in a kept address for what may be a key.
_STRUCK_OUT = "***"
# What looks like a host and not like the beginning of a login: with a dot, or an IP address.
_HOST = re.compile(r"[.:]|^localhost$")


def _looked_at_by_name(about: dict[str, Any]) -> dict[str, Any]:
    """These settings are, and somebody who has sent a folder may have written them in any shape."""
    for name in ("stt_backend", *_MODEL, "llm_provider", "llm_base_url"):
        if not isinstance(about.get(name, ""), str):
            raise ValueError(f"{name} is not a text")
    return about


_SHAPED = AfterValidator(_looked_at_by_name)


class Told(TypedDict, total=False):
    """Kept in the session. An older tapeback's holds a part of it, or nothing."""

    # Only what a start without options would not say: a stop may ask for more.
    diarize: bool
    diarize_mic: bool
    # Who is on each side, nobody named included.
    your_name: str
    other_name: str
    summarize: bool
    mask_pii: bool
    mask_terms: str
    # Who hears the speech and who writes the summary, but for a key.
    speech: Annotated[dict[str, Any], _SHAPED]
    summary: Annotated[dict[str, Any], _SHAPED]
    vault: dict[str, str]
    # Which of the vault, the models and the language were set for that terminal or folder alone.
    # The person's own file says the rest, and may have been mended since.
    over: list[str]


def at_the_start(settings: Settings) -> Told:
    told: Told = {
        "your_name": settings.your_name,
        "other_name": settings.other_name,
        "summarize": settings.summarize,
        "mask_pii": settings.mask_pii,
        "mask_terms": settings.mask_terms,
        # A model on this machine is chosen by the language, and may know no other.
        "speech": _set_about("stt_", settings) | {"language": settings.language},
        "summary": _set_about("llm_", settings) | {"llm_base_url": _own_api(settings)},
        "vault": {name: str(getattr(settings, name)) for name in _VAULT}
        | {"vault_path": str(settings.vault_path.absolute())},
        "over": sorted(_set_over_the_file(settings, _KEPT)),
    }
    if not settings.diarize or settings.diarize_mic:
        told |= {"diarize": settings.diarize, "diarize_mic": settings.diarize_mic}
    return told


def from_elsewhere[Session: Told](told: Session, settings: Settings) -> Session:
    """What of it holds when the recording lies in a folder that is not tapeback's: somebody else
    may have sent it, and it would name the program to run here. So only what refuses does. A
    summary that was to stay nearer than `settings` would send it is not made."""
    kept = told.copy()
    kept.pop("vault", None)
    kept["over"] = [*_MODEL]  # their own file is not mine
    place = _where_the_transcript_goes(settings.model_copy(update=kept.pop("summary", {})))
    if _holds(place, _where_the_transcript_goes(settings)):
        kept["summarize"] = False
    speech = kept.pop("speech", {})
    if {"stt_backend", *_MODEL} <= speech.keys():
        # These three and no other: any setting could be written among them.
        kept["speech"] = {name: speech[name] for name in ("stt_backend", *_MODEL)}
        if speech["language"] not in WHISPER_LANGUAGES:
            kept["speech"]["language"] = "auto"
        if speech["stt_backend"] == "local" and speech["stt_model"] not in _KNOWN_MODELS:
            kept["speech"]["stt_model"] = model_for(kept["speech"]["language"])
    for whose in ("your_name", "other_name"):
        if speaker_name_problem(kept.get(whose) or "Ann") is not None:
            del kept[whose]
    return kept


def with_model[Session: Told](told: Session, settings: Settings) -> Session:
    """The same, with the speech model named for this run. The start's language stays if it knows
    it."""
    speech = told.get("speech", {})
    language = speech.get("language", settings.language)
    if why_not(settings.stt_model, language) is not None:
        language = settings.language
    named = told.copy()
    named["speech"] = speech | {"stt_model": settings.stt_model, "language": language}
    return named


def at_the_stop(settings: Settings, told: Told) -> Settings:
    """The settings to make the note with: the stop's own, held to what the start was told. What was
    set for the start alone is so here as well: the command for the note holds in any terminal."""
    held: dict[str, Any] = {
        "diarize": settings.diarize and told.get("diarize", True),
        "diarize_mic": told.get("diarize_mic", settings.diarize_mic),
        "your_name": told.get("your_name", settings.your_name),
        "other_name": told.get("other_name", settings.other_name),
        "summarize": settings.summarize and told.get("summarize", True),
        "mask_pii": settings.mask_pii or told.get("mask_pii", False),
        "mask_terms": _masked_by_either(settings, told),
        # Found before the LLM it may have come with gives way to the start's.
        "stt_api_key": SecretStr(settings.speech_key()),
    }
    speech, summary, over = told.get("speech", {}), told.get("summary", {}), told.get("over", ())
    if _holds(_where_speech_goes(settings.model_copy(update=speech)), _where_speech_goes(settings)):
        held |= speech
    elif speech.get("stt_backend") == settings.stt_backend:
        held |= _set_there_alone(settings, speech, _MODEL, over)
    if _holds(
        _where_the_transcript_goes(settings.model_copy(update=summary)),
        _where_the_transcript_goes(settings),
    ):
        # The stop's key is for the place the stop would have used, and for no other.
        held |= summary | {"llm_api_key": SecretStr("")}
    elif summary.get("llm_provider") == settings.llm_provider:
        held |= _set_there_alone(settings, summary, ["llm_model"], over)
        held |= _set_there_alone(settings, summary, ["llm_local_model"], over)
    vault = _set_there_alone(settings, told.get("vault", {}), _VAULT, over)
    if "vault_path" in vault:
        held |= vault | {"vault_path": Path(vault["vault_path"])}
    return settings.model_copy(update=held)


def _set_there_alone(
    settings: Settings, told: Mapping[str, Any], names: Collection[str], over: Collection[str]
) -> dict[str, Any]:
    """What the start was told of these, which go together, when one of them was set for it alone;
    nothing when another value is set for this terminal or this folder."""
    kept = {name: told[name] for name in names if name in told}
    other = {name for name, value in kept.items() if str(getattr(settings, name)) != str(value)}
    asked = other | ({"whisper_model"} if "stt_model" in other else set())
    if not {*over} & {*names} or _set_over_the_file(settings, asked):
        return {}
    return kept


def _set_over_the_file(settings: Settings, names: Collection[str]) -> set[str]:
    """Those set otherwise than in the person's own file: in the terminal, in the .env of the folder
    or by an option."""
    return {
        n for n in names if n in settings.model_fields_set and not in_the_users_file(env_name(n))
    }


def what_was_held(own: Settings, held: Settings) -> str:
    """What the start's word changed for the stop, as the person reads it; "" when nothing."""
    summary = held.summarize and _where_the_transcript_goes(own) != _where_the_transcript_goes(held)
    local = held.llm_provider == const.LLM_LOCAL
    changed = {
        "no diarization": own.diarize and not held.diarize,
        "transcription on this machine": own.stt_backend != held.stt_backend,
        "no summary": own.summarize and not held.summarize,
        "masking on": held.summarize and held.mask_pii and not own.mask_pii,
        "more words masked": held.summarize and own.mask_pii and _more_words(own, held),
        "a summary made on this machine": summary and local,
        "a summary by your own API, without its key": summary and not local,
    }
    words = ", ".join(word for word, is_so in changed.items() if is_so)
    return f"As told where the recording started: {words}." if words else ""


def _more_words(own: Settings, held: Settings) -> bool:
    """Whether the start had words to mask that the stop's settings do not, its own names aside."""
    theirs, mine = (
        {term.strip().casefold() for term in terms.split(",")}
        for terms in (held.mask_terms, f"{own.mask_terms},{own.your_name},{own.other_name},")
    )
    return not theirs <= mine


def _set_about(prefix: str, settings: Settings) -> dict[str, Any]:
    return {
        name: value
        for name, value in settings
        if name.startswith(prefix) and not isinstance(value, SecretStr)
    }


def _where_speech_goes(settings: Settings) -> _Place:
    return _HERE if settings.stt_backend == "local" else _A_COMPANY


def _where_the_transcript_goes(settings: Settings) -> _Place:
    if settings.llm_provider == const.LLM_LOCAL:
        return _HERE
    if settings.llm_provider != const.LLM_ENDPOINT:
        return _A_COMPANY
    # What listens at an address of this machine may still pass it on.
    return 1 if settings.llm_endpoint_is_here else 2, _own_api(settings)


def _own_api(settings: Settings) -> str:
    """The address the person named, as it may be kept: a login, a query and a fragment may hold
    a key, and so may all of what is no address, or has a login with a slash not escaped."""
    if not settings.llm_base_url.strip():
        return ""
    address = settings.llm_address
    if address is None or ("@" in address.path and not _HOST.search(address.hostname or "")):
        return _STRUCK_OUT
    login, _, host = address.netloc.rpartition("@")
    return address._replace(
        netloc=f"{_STRUCK_OUT}@{host}" if login else host,
        path=address.path.rstrip("/"),
        query=address.query and _STRUCK_OUT,
        fragment=address.fragment and _STRUCK_OUT,
    ).geturl()


def _holds(start: _Place, stop: _Place) -> bool:
    """Whether the meeting goes where the start was to send it, and not where the stop would."""
    return start != stop and start[0] <= stop[0]


def _masked_by_either(settings: Settings, told: Told) -> str:
    """The terms of both, and the names of the stop that the note does not go by."""
    goes_by = {told.get(whose, getattr(settings, whose)) for whose in ("your_name", "other_name")}
    names = sorted({settings.your_name, settings.other_name} - goes_by)
    names = [n for n in names if speaker_name_problem(n, reserved=[const.SPEAKER_YOU]) is None]
    terms = [told.get("mask_terms", ""), settings.mask_terms, *names]
    return ",".join(dict.fromkeys(filter(None, terms)))
