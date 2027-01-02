"""The speech models that run on this machine, the languages each knows, and the one a language
means when nobody chose (ADR-024)."""

import re
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from tapeback._models import PinnedModel, lacks


@dataclass(frozen=True)
class EngineModel:
    """A speech model on transcribe.cpp."""

    name: str  # as TAPEBACK_STT_MODEL has it
    title: str
    knows: str  # its languages, for a person to read
    languages: frozenset[str]
    file: PinnedModel
    vram_floor_mib: int  # what the card must have free for it


GIGAAM = EngineModel(
    name="gigaam-v4",
    title="GigaAM v4",
    knows="Russian and English",
    languages=frozenset({"ru", "en"}),
    file=PinnedModel(
        what="speech model",
        repo="handy-computer/gigaam-v4-e2e-rnnt-gguf",
        filename="gigaam-v4-e2e-rnnt-Q8_0.gguf",
        revision="442d9ac7b0e71f6db48ad8021600a51bf48509c8",
        sha256="debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29",
        size=255076352,
    ),
    vram_floor_mib=400,
)
# fmt: off
PARAKEET = EngineModel(
    name="parakeet-ultra",
    title="Parakeet Ultra",
    knows="25 European languages",
    languages=frozenset(
        {
            "bg",
            "cs",
            "da",
            "de",
            "el",
            "en",
            "es",
            "et",
            "fi",
            "fr",
            "hr",
            "hu",
            "it",
            "lt",
            "lv",
            "mt",
            "nl",
            "pl",
            "pt",
            "ro",
            "ru",
            "sk",
            "sl",
            "sv",
            "uk",
        }
    ),
    file=PinnedModel(
        what="speech model",
        repo="handy-computer/parakeet-ultra-gguf",
        filename="parakeet-ultra-Q8_0.gguf",
        revision="a1539be1b849ea7463b88343e5277b373d0c4ea9",
        sha256="007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
        size=740363168,
    ),
    vram_floor_mib=1000,
)
# fmt: on
ENGINE_MODELS = {model.name: model for model in (GIGAAM, PARAKEET)}

# faster-whisper's own lists, which a test compares: importing it takes seconds.
# fmt: off
WHISPER_SIZES = (
    "large-v3-turbo", "turbo", "large", "large-v3", "large-v2", "large-v1", "distil-large-v3.5",
    "distil-large-v3", "distil-large-v2", "medium", "medium.en", "distil-medium.en", "small",
    "small.en", "distil-small.en", "base", "base.en", "tiny", "tiny.en",
)
WHISPER_LANGUAGES = frozenset({
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn",
    "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si",
    "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl",
    "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh",
})
# fmt: on
# The sizes that know English alone.
ENGLISH_ONLY = re.compile(r"\.en$|^distil-")

# The file with Whisper's weights, as faster-whisper takes them.
WHISPER_WEIGHTS = "model.bin"

# How Whisper decodes, by the names Settings has for it. The other models take none of this.
WHISPER_SETTINGS = (
    "compute_type",
    "beam_size",
    "temperature",
    "batch_size",
    "hotwords",
    "vad_filter",
    "chunk_length",
    "condition_on_previous_text",
    "no_speech_threshold",
    "language_detection_segments",
    "multilingual",
    "hallucination_silence_threshold",
)


def in_words(model: str) -> str:
    """A model for a person to read, with the languages it knows but for Whisper's hundred."""
    if known := ENGINE_MODELS.get(model):
        return f"{known.title}, for {known.knows}"
    return f"Whisper {model}" if model in WHISPER_SIZES else model


def model_for(language: str) -> str:
    """The model to take when nobody named one. Only what a person pinned is asked, never the
    sound."""
    if language == "auto":
        return GIGAAM.name
    knowing = (name for name, model in ENGINE_MODELS.items() if language in model.languages)
    return next(knowing, WHISPER_SIZES[0])


def why_not(model: str, language: str) -> str | None:
    """What stands against transcribing this language with this model, for a person to read."""
    if language not in WHISPER_LANGUAGES | {"auto"}:
        return (
            f"TAPEBACK_LANGUAGE={language} is no language Whisper has a code for; "
            "take a code such as de or ja, or auto"
        )
    if known := ENGINE_MODELS.get(model):
        title, knows, languages = known.title, known.knows, known.languages
    elif model not in WHISPER_SIZES:
        return None if "/" in model or Path(model).is_dir() else _no_such_model(model)
    elif ENGLISH_ONLY.search(model):
        title, knows, languages = f"Whisper {model}", "English", frozenset({"en"})
    else:
        return None
    if language in languages | {"auto"}:
        return None
    others = [name for name, other in ENGINE_MODELS.items() if language in other.languages]
    return (
        f"{title} knows {knows}, not TAPEBACK_LANGUAGE={language}; "
        f"take {' or '.join([*others, WHISPER_SIZES[0]])} in `tapeback setup`"
    )


def _no_such_model(name: str) -> str:
    return (
        f"{name} is no speech model tapeback knows; TAPEBACK_STT_MODEL takes "
        + ", ".join(f"{name} ({other.knows})" for name, other in ENGINE_MODELS.items())
        + f" or one of Whisper's ({len(WHISPER_LANGUAGES)} languages): {', '.join(WHISPER_SIZES)}"
    )


def whisper_not_here(model: str) -> str | None:
    """Why there is no Whisper in the folder a model is named by. Asked where it is needed and not
    when the settings load: a disk comes and goes, and much of tapeback needs no speech model."""
    if model in ENGINE_MODELS or model in WHISPER_SIZES:
        return None
    folder = Path(model).expanduser()
    if folder.is_dir():
        found = (folder / WHISPER_WEIGHTS).is_file()
        lacking = f"a folder with no Whisper in it, no {WHISPER_WEIGHTS}: {model}"
        return None if found else f"TAPEBACK_STT_MODEL names {lacking}"
    try:
        validate_repo_id(model)
    except HFValidationError:
        return f"TAPEBACK_STT_MODEL names a folder that is not there: {model}"
    return None


def no_whisper_in(model: str) -> str | None:
    """The same, and why there is none in a repository, as far as the Hub says."""
    if problem := whisper_not_here(model):
        return problem
    if "/" not in model or Path(model).expanduser().is_dir() or not lacks(model, WHISPER_WEIGHTS):
        return None
    return (
        f"huggingface.co has no {WHISPER_WEIGHTS} in {model}: Whisper has to be converted to "
        "CTranslate2, as Systran/faster-whisper-large-v3 is"
    )
