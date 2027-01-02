"""The engine and the voice model, faked at their boundary: people are tones."""

import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np

from tapeback import _nemotron, _stt_models, _voice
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
    """Every model there, and the engine first on its process's import path."""
    calls = install_voice_model(tmp_path, monkeypatch)
    _serve(_nemotron, _voice.MODEL, monkeypatch)
    for name, model in _stt_models.ENGINE_MODELS.items():
        file = replace(model.file, sha256=_voice.MODEL.sha256, size=_voice.MODEL.size)
        monkeypatch.setitem(_stt_models.ENGINE_MODELS, name, replace(model, file=file))
    # And tapeback's own code from beside these tests: a copy of the tree tests itself.
    monkeypatch.setenv("PYTHONPATH", f"{HERE}{os.pathsep}{HERE.parents[1] / 'src'}")
    return calls


class Engines(list[subprocess.Popen]):
    """The models' processes in the order tapeback starts them, and those of them that were begun
    beside another."""

    def __init__(self) -> None:
        super().__init__()
        self.beside: list[subprocess.Popen] = []


def watched(monkeypatch) -> Engines:
    engines = Engines()

    class Engine(subprocess.Popen):
        def __init__(self, args, **options) -> None:
            others = [engine for engine in engines if engine.poll() is None]
            super().__init__(args, **options)
            if any(str(part).endswith("_worker") for part in args):  # and not ffmpeg
                engines.append(self)
                engines.beside += [self] if others else []

    monkeypatch.setattr(subprocess, "Popen", Engine)
    return engines


def worker(monkeypatch, name: str) -> ModuleType:
    """An engine's process as a module of this one, where its lines are counted as tested, on the
    fakes it would import there. The real packages are back when the test ends."""
    monkeypatch.syspath_prepend(HERE)
    fakes = ("transcribe_cpp", "tones", "faster_whisper", "faster_whisper.vad")
    for module in (*fakes, "tapeback._engine_worker", name):
        monkeypatch.setitem(sys.modules, module, None)
        monkeypatch.delitem(sys.modules, module)
    return importlib.import_module(name)


def they_say(monkeypatch, **lines: list[str]) -> None:
    """What a speech model hears of everyone, a line for each time they speak in a channel."""
    monkeypatch.setenv("FAKE_SPEECH", json.dumps(lines))


def _serve(module, pin: PinnedModel, monkeypatch) -> None:
    """The module's own pin, for a stand-in's few bytes."""
    monkeypatch.setattr(module, "MODEL", replace(module.MODEL, sha256=pin.sha256, size=pin.size))
