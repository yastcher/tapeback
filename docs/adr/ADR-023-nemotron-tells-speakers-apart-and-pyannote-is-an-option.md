# ADR-023 — Nemotron tells speakers apart out of the box, and pyannote is an option

**Status:** accepted 2026-12-26 (`src/tapeback/_nemotron.py`, `_nemotron_worker.py`,
`_engine.py`, `_voice.py`, `_models.py`, `_pyannote.py`, `diarizer.py`, `speaker_merge.py`;
`settings.py`: `diarize_engine`).

**Context.** pyannote needs a Hugging Face account, two accepted licenses, a token and 4.7 GB
of torch before the first note has speakers, and most people stopped there. It also gave short
replies to the wrong person and took as long as the call on a CPU. NVIDIA's
Nemotron-3-Diarization runs on transcribe.cpp, a 23 MB wheel, from a 104 MiB file anybody may
download. Measured on meetings where the speaker of every word is known, it gave 0.6–1.3% of
the speech to the wrong person against pyannote's 12–28%, and in real and simulated rooms it
was no worse anywhere (`docs/spec/2026-12-26-nemotron-diarization.md`).

**Decision.**
- `TAPEBACK_DIARIZE_ENGINE` is `nemotron`, in the base package. `pyannote` stays for more than
  eight people on one side, with its extra and its token. tapeback never switches by itself:
  with eight speakers found, the output names the setting.
- The engine runs in a process of its own (`_nemotron_worker`), as Whisper does (ADR-003). It
  is fed by the minute.
- Nemotron gives no voices. `_voice` makes one for each speaker from up to 16 pieces of their
  own speech with nobody else talking, with WeSpeaker's ResNet34, the model inside pyannote's
  pipeline, on onnxruntime and a numpy filterbank. A profile file that names pyannote's
  pipeline holds the same voices, and the next save names the voice model. `voices learn`
  takes 15 seconds of such speech, and never a voice that somebody else's lines hold longer:
  a quiet person can pass for the user's echo there, where no words tell one from the other.
- Each engine has its own rules after it. For Nemotron: two labels with one voice (cosine
  0.8) are one person, whose voice is then made of what they said under both; a word inside two
  turns at once goes to whoever began first; and an echo is left out. An echo is a label that, where it sounds alone, has under a word in two
  seconds while the other channel is at least four times louder. Its words go with
  it, but for those somebody else's turn holds too and those louder than the other channel:
  they are answers given over it. The clearest echo is set aside first and the others are
  judged without it: somebody who only ever spoke over the user has no moment alone until
  then. The rules of ADR-020, folding included, run for pyannote alone.
- The graphics card through Vulkan when `resolve_device` clears it (ADR-004), the CPU
  otherwise, and the CPU again when the card's run fails, crashes or does not start in two
  minutes. The CPU's run starts no graphics driver, or a broken one would take it down too.
  An integrated card is not used.
- Both models are pinned by revision and checksum (ADR-012). Whatever keeps the engine from
  running, the note is written without speakers and says how to run it again; that run takes
  the words from the first (ADR-003). Whatever keeps the voice model from running, the
  speakers are told apart and not named.
- `transcribe-cpp` is pinned exactly.

**Why.**
- The accounts and the token were the reason people did without speakers.
- ADR-020's rules answer pyannote's mistakes. On Nemotron's turns folding short runs raised
  wrong speech from 0.3–1.0% to 5.8–6.5%, and dropping small labels lost the sixth person.
- An echo is the user's voice, faint. On 18 recorded calls people said two words a second or
  more in their own time, and the microphone was at most 1.2 times as loud as they were; the one
  echo had 0.01 to 0.12 by model, and the microphone was 12 times louder. The words are counted,
  not timed: one of GigaAM's may last 40 ms, and all of somebody who only says "yes" would
  cover a twentieth of their time. By few words alone, a person Whisper could
  not make out would be dropped with the words it did; by loudness alone, a quiet person
  beside a noisy microphone. What share of the user's talk a label repeats tells nothing: 35%
  for the echo, and 35% for a person in a short call.
- A process of its own gives the card back, keeps the engine's log off the terminal, and
  confines a driver's crash: with diarization on for everyone, one would cost a note.
- The voice model stays, so nobody's profile is lost. Six others were compared; none was
  clearly better.
- The engine is young, and a dependency resolved at install time has broken every fresh
  install before.

**Consequences.**
- A ninth person on one side is given to one of the eight.
- A person who never speaks two seconds at a stretch has no voice and stays "Speaker N".
- ADR-016 stands: one model for transcript and speakers is still the target.

Scenarios: `docs/spec/2026-12-26-nemotron-diarization.md`, held by `tests/test_nemotron.py`,
`tests/test_nemotron_voices.py`, `tests/test_nemotron_failures.py`,
`tests/test_nemotron_engine.py` and `tests/test_echo.py`; the real models run in the e2e suite
and in `tests/smoke/transcribe.sh`.
