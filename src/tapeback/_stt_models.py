"""The speech models that run on this machine, and the languages each knows (ADR-024)."""

from dataclasses import dataclass

from tapeback._models import PinnedModel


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
