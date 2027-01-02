"""Regression: a Whisper download that was cut off was never finished.

The model's small files come first. The next run took the folder they lay in for the model and
failed for want of the weights, and so did every run after it, until somebody deleted the folder.
"""

from unittest.mock import patch

from tapeback.settings import Settings
from tapeback.transcriber import Transcriber
from tests.fake_hub import whisper_in_cache


def test_the_next_run_finishes_it(tmp_path, monkeypatch, capsys):
    whisper_in_cache(monkeypatch, tmp_path, "config.json", "tokenizer.json", "vocabulary.txt")

    with patch("tapeback._whisper.WhisperModel") as model:
        Transcriber(Settings(stt_model="tiny", device="cpu"))

    model.assert_called_once_with("tiny", device="cpu", compute_type="int8", local_files_only=False)
    assert "Downloading the speech model tiny, once...\n" in capsys.readouterr().err
