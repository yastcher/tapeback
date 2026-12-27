"""Since driver 620 nvidia-smi gives the temperature with a fraction. tapeback read whole numbers
alone, and the line about the graphics card was missing from every run, without a word."""

from types import SimpleNamespace

from tapeback import _gpu


def _answers(monkeypatch, line: str) -> None:
    answer = SimpleNamespace(stdout=f"{line}\n", returncode=0)
    monkeypatch.setattr(_gpu.subprocess, "run", lambda *_args, **_kwargs: answer)


def test_a_temperature_with_a_fraction_is_reported(monkeypatch):
    _answers(monkeypatch, "1830, 56.75, 2428, 0x0000000000000001")
    reported: list[str] = []

    with _gpu.sample_gpu(reported.append):
        pass

    assert reported == [
        "GPU: sm 1830 MHz avg / 1830 min, max 57°C, 2428 MiB peak, throttled 0% of 1 samples"
    ]


def test_free_memory_with_a_fraction_is_a_number_too(monkeypatch):
    """Unknown memory does not stop a load, and one without room for it keeps the card's memory
    until tapeback ends."""
    _answers(monkeypatch, "299.6")

    assert _gpu.get_free_vram_mib() == 299
