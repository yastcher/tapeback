# Tell speakers apart without an account

Status: accepted by the maintainer on Dec 26, with pyannote kept as an option for a side of
more than eight people, and in code since the same day. The decisions that hold are ADR-023.

## What the user gets

- Speakers are told apart right after install: no Hugging Face account, no terms to
  accept, no token, no extra package. The first run downloads two models, 129 MiB.
- The note is ready sooner. An hour of a call takes about 25 s on a GTX 1650 Ti instead of
  about 7.5 minutes, and about 3 minutes on a laptop CPU, where pyannote took as long as
  the call.
- Short replies stay with the person who said them, and someone who spoke little keeps
  their own label.
- A new install is about 4.7 GB smaller: no torch, no pyannote. Someone who upgrades can
  remove `tapeback-diarize`: that gives back about 1.2 GB, and a reinstall the rest, since the
  NVIDIA libraries torch brought lie in the same folder as the ones Whisper needs.
- People learned by voice before the change are still known, by either engine.
- Up to eight people on one side of a call. For more there is pyannote, as before: its
  package, its token and one setting.

## The task as understood

- Problem: the token and the accepted terms stop people before their first diarized note;
  the quality and the wait are the second reason.
- Known: the maintainer wants Nemotron in pyannote's place, and pyannote left only for whoever
  has more than eight people to tell apart.
- Ambiguous: how pyannote is chosen, and what becomes of its package and settings. Answered
  below as defaults.
- Easiest to get wrong: carrying over rules that were written for pyannote's mistakes.

## Measured on 2026-12-26

Laptop: i7-10750H at 25 W, GTX 1650 Ti 4 GB. Engine: NVIDIA Nemotron-3-Diarization, Q8 GGUF
(109 MB), through transcribe.cpp 0.6.0; pyannote 3.1 as the product runs it, with ADR-020's
merge.

Three 10-minute meetings put together from separate recordings, so that who speaks is known
for every word: 3 people, 4 people with the most alike voices, 6 people. Each has 114–126
changes of speaker, 50–56 of them replies under a second, and no overlapping speech. Speech
given to the wrong person, and in brackets the short replies:

| | 3 people | 4 alike | 6 people |
|---|---|---|---|
| pyannote 3.1 and the merge | 12.5% (50%) | 27.9% (81%) | 25.5% (82%) |
| voices of Whisper's stretches, no diarization model | 2.7% (33%) | 3.9% (45%) | 5.6% (55%) |
| Nemotron | 0.6% (1%) | 1.3% (12%) | 1.3% (15%) |

- On recorded calls Nemotron found the right number of speakers in every one; pyannote had
  split one person in two. On calls of two all three ways agree on about 98% of the speech.
- Both take a faint echo of the user's own voice for a speaker: 30 dB under the real one,
  present while the user talks, almost without words.
- Speed: 114–173x on the GPU through Vulkan, 21–22x on the CPU. The CPU's answer matched the
  GPU's on 99.9% of the speech.
- Memory: 2.5 GB for 90 minutes handed over whole, 284 MB handed over by the minute, with
  exactly the same turns. On the CPU, fed by the minute: 20x, 294 MB. On the card it takes
  about 140 MiB.
- With the card full, loading a model raises the engine's `OutOfMemory`; the process lives.
- Two of tapeback's rules harm these turns. Folding runs under a second into the speech
  around them (`_fold_short_runs`): wrong speech 0.3–1.0% without it, 5.8–6.5% with it.
  Dropping a label with under a twentieth of the speech (`speaker_merge.py`): it lost the
  sixth person.
- Folding only inside one person's sentence, with no pause on either side, moved no word at
  pauses up to 0.35 s and made things worse at 0.5 s. So no folding at all.
- The labels of real speakers on recorded calls carry 2.2–3.5 words a second and are covered
  by words for 89–110% of their time; the echo carried 0.02 a second and was covered for 3%.
  The words under the echo are not the other person's: they are quiet there and loud on the
  user's own microphone at the same moment.
- The voice model needs no torch: Kaldi's filterbank in numpy gave the same voices as
  torchaudio's (cosine 1.000000).

## Decisions

Each is the agent's default unless a name stands by it.

1. **Nemotron-3-Diarization through transcribe.cpp is the engine; pyannote is an option**
   (maintainer). `TAPEBACK_DIARIZE_ENGINE` is `nemotron` unless it says `pyannote`. tapeback
   never switches by itself: with eight speakers found, the output says that eight is the
   limit and names the setting. The model's licence, OpenMDW-1.1, allows use at work; the
   runtime is MIT. Not taken: voices of Whisper's stretches alone (short replies);
   community-1 (the same token and torch); NVIDIA's own runtime (a second binary to ship).
2. **A voice for each speaker from their own clean speech.** WeSpeaker ResNet34-LM in ONNX
   (CC-BY-4.0, 27 MB, the authors' own repository), on `onnxruntime`, which faster-whisper
   already brings. It is the model inside pyannote, so profiles stay valid: a file that
   names pyannote's pipeline is read as the same voices, and the next save names the voice
   model. A voice is the mean over up to 16 pieces of at most 6 s where nobody else speaks. Under
   6 s of such speech a speaker has no voice and stays "Speaker N"; from there on a stranger
   reached 0.68 at most, against the 0.8 a name needs. `voices learn` asks for 15 s: a sample
   made of scraps once gave a stranger a known person's name.
3. **Fewer rules for Nemotron; pyannote keeps its own.** Labels with one voice (cosine 0.8)
   are one person, as now. The twentieth, the fragment rules and the folding of short runs
   (ADR-020) answer pyannote's mistakes and run for pyannote alone. For Nemotron, a label with
   under a word in two seconds of the time it sounds alone is an echo when the other channel is
   at least four times louder meanwhile. Its words are dropped, with a line saying so, since
   they are the user's own coming back; a word somebody else's turn holds too, or one louder
   than the user, is an answer given over the echo and stays. The first measure is a rate, not a
   count of words, or a person who said "yes" twice would be an echo; the second
   keeps a person Whisper could not make out. `voices learn` leaves an echo out by the second
   alone: it has no words to go by.
4. **Diarization in the base package.** `transcribe-cpp==0.6.0` and `onnxruntime` become
   dependencies: a 23 MB wheel for any Python, x86-64 and ARM. The engine is pinned exactly:
   it is young, and a dependency resolved at install time has broken every fresh install
   before. The `diarize` extra and the `tapeback-diarize` packages stay as they are, and now
   mean pyannote for more than eight people: they leave the "everything" install lines and
   `flake.nix`'s `full`. Nothing is uninstalled behind the user's back; README and the
   changelog say what may go.
5. **Settings.** `TAPEBACK_HF_TOKEN`, `TAPEBACK_CLUSTERING_THRESHOLD` and
   `TAPEBACK_MAX_SPEAKERS` serve pyannote alone, and their descriptions say so. `status` and
   `setup` speak of the token only when pyannote is chosen. `TAPEBACK_DIARIZE` stays on by
   default, and now works without setup.
6. **Device.** The rule of ADR-004 as it is: Vulkan when `resolve_device` clears the card, the
   CPU otherwise, and the CPU when Vulkan is missing, fails or hangs. The engine runs in a process of
   its own, as Whisper does (ADR-003): a driver's crash is then a failure like any other, the
   card is free again when the process ends, and the engine's own log stays off the terminal.
   Decided while writing the code.
7. **Sound goes in by the minute.** Memory stays flat, and the progress is known after each.
8. **Models are pinned** by repository, revision and checksum, downloaded once into the
   Hugging Face cache and used offline after that, as the local summary's model is (ADR-012).
   When the first download fails, the note is written without speakers and says how to run
   it again. That line is for the reader: a summary request goes without it, since `--with`
   may name somebody who never spoke, whom masking does not know of (ADR-009).

ADR-023 records decisions 1–4. ADR-020 gains a dated line, that it now describes the optional
engine, and ADR-021 one about the profiles' model name; ADR-016 stays the target. The changelog
entry leads with what it means for a user: installation becomes much simpler and speakers work
out of the box (maintainer).

## Shape

- `_models.py`: `PinnedModel` and its verified download, moved out of `_llama_server.py`.
- `_voice.py`: the filterbank, the ONNX session, and a speaker's voice from their clean pieces.
- `_nemotron.py` and `_nemotron_worker.py`: a 16 kHz channel to turns, by the minute, on the
  device chosen, with progress; the second is the engine's own process.
- `_pyannote.py`: what `diarizer.py` holds of pyannote today, moved as it is.
- `diarizer.py`: picks the engine and says what it lacks (nothing for Nemotron; the package or
  the token for pyannote); `assign_speakers` folds short runs for pyannote alone.
- `speaker_merge.py`: ADR-020's rules for pyannote; one voice under two labels for both.
- `models.Diarization` gains the engine's name, by which `assign_speakers` and `drop_echo` pick
  its rules; naming, `voices learn` and the room pass do not notice it.

## Acceptance

```gherkin
Scenario: A fresh install tells speakers apart
  Given tapeback installed with no extra and no token
  When I process a call with two people on the other side
  Then the note has Speaker 1 and Speaker 2, and nothing asked me for an account

Scenario: A short reply keeps its speaker
  Given one person talks and the other answers "yes" between two sentences
  When the call is processed
  Then the reply is a line of its own under the second person

Scenario: An echo is not a person
  Given a faint second voice on the other side with no words under it
  When the call is processed
  Then the note has one speaker there, and the words under the echo are nobody's line

Scenario: A name gets nobody else's voice
  Given a quiet person whom loudness alone would take for the user's echo
  When I name them and run `tapeback voices learn`
  Then no voice is kept for that name, and the output says whose lines hold the voice

Scenario: A voice learned before the change is still known
  Given a profile file written by the previous version
  When that person is on a call
  Then the note has their name, and the file is still readable afterwards

Scenario: More than eight people on one side
  Given Nemotron found eight speakers, the most it can
  Then the output says so and names the setting for pyannote
  When I choose pyannote, with its package and token
  Then the call is diarized as before this change, and my learned voices are still known

Scenario: No network
  Given both models are in the cache
  When I process a call offline
  Then speakers are told apart
  Given they are not
  Then the note is written with the other side as Other, and says how to run it again

Scenario: The card is hot, busy or missing, or its driver crashes or hangs
  When Vulkan cannot be used
  Then diarization runs on the CPU, says so, and the note is the same
```

How each is proved: flows through the CLI with the engine faked at its boundary; one real run
of both models on `tests/smoke/speech.wav` in the packaging stands, which until now had to
skip diarization; the e2e quality suite, which no longer needs a token.

## Order

`--with` first: it touches the same files. Then, one commit each:

1. Tests: a model nobody faked fails instead of downloading, as live vendors already do.
   Most flows skip diarization today only because the token is empty.
2. Pinned models shared by the summary and the new code; the voice model and its filterbank,
   held against the features and the profile the old stack gives.
3. The engine and its rules together: the engine with the old folding would be the worse
   product of the two.
4. pyannote behind the setting: its code and rules in a module of their own, its tests run
   with it chosen, the token asked for only then.
5. `uv.lock`, the packages and their stands. The smoke test diarizes for the first time.
6. Documents: ADR-023, dated lines in ADR-004, ADR-020 and ADR-021, README, the changelog.

After the first upgrade on a machine with `tapeback-cuda`: read the `Whisper: … on cuda` line.

## Measured before the code, the same day

The rooms and mono files this spec left open: Nemotron is no worse anywhere that counts, so
step 3 stands.

- Three real rooms, ten minutes each (AMI meetings of its test part, four people round one
  table microphone, 22-34% of the speech said over somebody else): wrong speech 24%, 18% and
  17% against pyannote's 24%, 21% and 26%. Where one person speaks at a time it is 12%, 6%
  and 9% against 11%, 7% and 19%. People found, of four: 4, 4 and 3 against 4, 3 and 2.
- The three put-together meetings heard by one microphone in a simulated room (reverberation
  0.5 s, people 0.8-3 m away): 1.1%, 1.0% and 0.7% against 67%, 38% and 8%.
- One person at the microphone, five recordings through the room pass: one speaker in all
  five; pyannote found one in one of them, two or three in the others.
- Mono, four recordings mixed down to one channel: 6.4%, 3.8%, 0.7% and 0.6% against 1.9%,
  3.8%, 4.6% and 1.3%. The first three are about a minute long. Nemotron's mistakes there are
  words inside two people's turns at once: they go to whoever began first, which is pyannote's
  order too and was the best of five orders tried.
- The room's sound before loudness levelling gave 14-23% instead of 17-24%. Not taken here:
  the diarizer would need a file of its own (BACKLOG).
- The authors' ONNX file and the one measured give the same numbers to the bit, and pyannote's
  own wrapper gives the same voice (cosine 1.000000). `tests/voice_reference.npz` keeps what
  the old stack heard in `tests/smoke/speech.wav`.
- The engine costs half a second and 79 MB to import, so it is imported when it runs.
- What tells an echo from a person, on recorded calls. Words for 78-91% of the time for
  people, 2% for the echo. In words a second of their own time, 18 calls and three speech models:
  1.99 and more for people, 0.01 (Whisper) to 0.12 (Parakeet) for the echo. The microphone against this side while the label
  sounds: 0.07-1.17 times as loud under people, 12 times under the echo. The user's words over
  the label: 0-9% and 88%. The share of the user's talk the label repeats: 0-35% and 35%, so
  that one is no use.
