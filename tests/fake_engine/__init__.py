"""The diarization engine and the voice model, faked at their boundary: people are tones."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from tapeback import _nemotron, _voice
from tapeback._models import PinnedModel
from tests.fake_hub import hub, pinned_weights

HERE = Path(__file__).parent


class FakeVoiceModel:
    """WeSpeaker's ONNX session: a voice is where in the bands the features move most, which is
    where a person's tone warbles."""

    def __init__(self, path: str, providers: list[str]) -> None:
        assert Path(path).is_file()
        assert providers == ["CPUExecutionProvider"]

    def run(self, _outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        features = inputs["feats"]
        assert features.dtype == np.float32
        bands, moving = np.arange(features.shape[2]), features[0].std(axis=0) ** 4
        pitch = float(moving @ bands / moving.sum())
        return [np.exp(-((bands - pitch) ** 2) / 2)[None]]


def install_voice_model(tmp_path: Path, monkeypatch) -> list[tuple]:
    """The voice model in the cache of a faked Hub, whose calls are returned."""
    blob, pin = pinned_weights(tmp_path)
    _serve(_voice, pin, monkeypatch)
    monkeypatch.setattr("tapeback._voice.onnxruntime.InferenceSession", FakeVoiceModel)
    return hub(monkeypatch, blob, cached=True)


def install(tmp_path: Path, monkeypatch) -> list[tuple]:
    """Both models there, and the engine first on its process's import path."""
    calls = install_voice_model(tmp_path, monkeypatch)
    _serve(_nemotron, _voice.MODEL, monkeypatch)
    monkeypatch.setenv("PYTHONPATH", str(HERE))
    monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "nemotron")
    return calls


def _serve(module, pin: PinnedModel, monkeypatch) -> None:
    """The module's own pin, for a stand-in's few bytes."""
    monkeypatch.setattr(module, "MODEL", replace(module.MODEL, sha256=pin.sha256, size=pin.size))
