"""What the engine's processes share: the lines they print (`_engine` reads them), the model on
its device, and the sound."""

import json
import wave

import numpy as np
import transcribe_cpp

FULL_SCALE = 32768.0


def say(**event: object) -> None:
    print(json.dumps(event), flush=True)


def open_model(model_file: str, device: str) -> tuple[transcribe_cpp.Model, str]:
    """The model, and where it landed: "vulkan" when a "gpu" is asked for and there is one, or
    "cpu"."""
    card = _graphics_card() if device == "gpu" else None
    if card:
        return transcribe_cpp.Model(model_file, device=card), "vulkan"
    return transcribe_cpp.Model(model_file, backend="cpu"), "cpu"


def _graphics_card() -> transcribe_cpp.BackendDevice | None:
    """A card of its own memory, through Vulkan. An integrated one shares the CPU's memory and
    heat, and the CPU alone is already many times faster than the call."""
    devices = transcribe_cpp.backends()
    return next((d for d in devices if d.kind == "vulkan" and d.device_type == "gpu"), None)


def read(wav: wave.Wave_read, seconds: float) -> np.ndarray:
    """The next seconds of a 16-bit mono recording, as the models take sound; fewer at its end."""
    pcm = wav.readframes(int(wav.getframerate() * seconds))
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / FULL_SCALE
