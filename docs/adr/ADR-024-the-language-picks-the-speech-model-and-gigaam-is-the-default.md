# ADR-024 — The language picks the speech model, and GigaAM is the default

**Status:** accepted 2026-12-27 (`src/tapeback/_stt_models.py`, `_transducer.py`,
`_transducer_worker.py`, `_engine.py`, `_foreign.py`, `transcriber.py`, `cli_setup.py`;
`settings.py`: `stt_model`).

**Context.** Whisper was the only model that ran here (ADR-001), and on a CPU it took nearly as
long as the meeting did. transcribe.cpp, the diarizer's engine (ADR-023), runs two more: Sber's
GigaAM v4 for Russian and English, and Parakeet Ultra, Moondream's further training of NVIDIA's
Parakeet, for 25 European languages. On an hour and a half of recorded calls, Russian with
English terms, each of them stood alone against the other two in 4.7% of places, and Whisper in
4.1% (`docs/spec/2026-12-27-speech-models.md`).

**Decision.**
- GigaAM v4 is the default. Parakeet Ultra is for the other European languages, Whisper for the
  rest of its 100 and for whoever wants a glossary. One setting names them all,
  `TAPEBACK_STT_MODEL`; whoever has set it keeps their model.
- With no model set, `TAPEBACK_LANGUAGE` picks one. Nothing else does: not what tapeback hears,
  nor the card, nor the load. A name that is no model, and a model that does not know the pinned
  language, are refused before anything is recorded. A Whisper of one's own that is not there, on
  the disk or on the Hub, is told of when the recording starts, and the call is recorded
  (2027-01-02).
- A note in a language GigaAM does not know says so and gives the command that makes it again:
  when under a fifth of the words of one side are common in Russian or English, or there is
  under a word in three seconds of speech.
- `tapeback setup` asks which model to take and downloads it there and then. `process --model`
  takes another one for one run. The note names its model.
- GigaAM and Parakeet get pieces of speech of at most 25 s from the voice detector that comes
  with faster-whisper. Their tokens make words, and words make a segment until a pause of half a
  second or the end of a sentence. Files and device are as in ADR-023.
- A line under a second stays in the note when it holds a word. Hums are left out, and words
  Whisper was not sure of.
- What was made for Whisper stays Whisper's: the decoding settings, the glossary, the italics of
  unsure words, the filter of the subtitles it makes up over silence.

**Why.**
- An hour of a call takes 5 minutes on a laptop's processor instead of 40, the download is
  243 MiB instead of 1.6 GB, and an NVIDIA card needs no CUDA libraries.
- The language is what a person knows before the call, and what the models differ in most.
- A setting and never a guess: the engine's own language model heard Welsh in English rooms and
  Belarusian in a Russian reader, and a wrong guess would cost a note.
- Whisper stays on faster-whisper. The engine runs it too, but gives no times of its words, and
  speakers, silence and pauses are all decided by words.

**Consequences.**
- Whoever upgrades with no model set gets a download once and other words in the next note. If
  they speak neither Russian nor English and set no language, it is nonsense with a notice.
- Six Slavic languages look like Russian to that notice, so the documentation, `setup` and
  `status` name the languages wherever they name the model.
- GigaAM takes no glossary, and in a text dense with English terms it makes 1 to 3 errors more in
  a hundred words than Whisper.
- ADR-016 stands: one model for transcript and speakers is still the target.

Scenarios: `docs/spec/2026-12-27-speech-models.md`, held by `tests/test_speech_models.py`,
`tests/test_stt_models.py`, `tests/test_own_whisper.py`, `tests/test_setup.py`, `tests/test_foreign.py`,
`tests/test_transducer.py`, `tests/test_transducer_engine.py` and
`tests/regressions/test_short_replies_stay.py`; the real models run in the e2e suite, and the
packaging stands transcribe with GigaAM and with Whisper (`tests/smoke/transcribe.sh`).
