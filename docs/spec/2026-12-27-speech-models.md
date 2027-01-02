# Pick the speech model: GigaAM, Parakeet or Whisper

Status: accepted by the maintainer on Dec 27, with GigaAM as the default. In code since the same
day; the decisions that hold are ADR-024.

## What the user gets

- Notes are ready much sooner. Without a graphics card an hour of a call is transcribed in about
  5 minutes instead of 40, with one in 2 instead of 5. The first run downloads 243 MiB instead of
  1.6 GB, and an NVIDIA card needs no CUDA libraries.
- Which model to take depends on the language alone:

  | You speak | Model | |
  |---|---|---|
  | Russian, English, or both | GigaAM v4 | the default |
  | another European language, of 23 | Parakeet Ultra | `TAPEBACK_STT_MODEL=parakeet-ultra` |
  | any other, of Whisper's 100 | Whisper | `TAPEBACK_STT_MODEL=large-v3-turbo` |

- `tapeback setup` asks which one, in these words, and downloads it. A language pinned in
  `TAPEBACK_LANGUAGE` picks the model by itself, and a note in a language the model does not know
  says so and gives the command that makes it again.
- The words are close to Whisper's. On a read script dense with English terms Whisper makes 1 to 3
  errors fewer in a hundred words than GigaAM, and it alone takes a glossary.
- One command makes a note again with another model: `tapeback process <recording> --model NAME`.
- Short replies stay in the note: "Yes." no longer goes missing for lasting under a second.
- Speakers, known voices, the room pass, the live note, the summary and picking up an interrupted
  run work the same with each model. Whoever has set a model keeps it.

## The task as understood

- Problem: Whisper was the only model that runs here, and on a CPU it takes nearly as long as the
  meeting did.
- Known: the maintainer wants the person to choose between Whisper, Parakeet and Sber's model
  (Dec 26), by a setting and never by a guess (Dec 19); GigaAM by default, and Parakeet and then
  Whisper named wherever the documentation speaks of other languages (Dec 27).
- Ambiguous: what becomes of somebody who upgrades and speaks neither Russian nor English.
- Easiest to get wrong: what the rest of tapeback takes from Whisper without saying so. Word
  times (speakers, silence and pauses are all decided word by word), the confidence that puts
  a word in italics, the language of the note, the leading space of a word, and lines that last
  under a second.

## Measured

The same laptop as in the Nemotron spec: i7-10750H at 25 W, GTX 1650 Ti 4 GB. transcribe.cpp 0.6.0,
Q8 models, pieces of speech of at most 25 s; Whisper large-v3-turbo as the product runs it, its
glossary included. Parakeet Ultra is Moondream's further training of NVIDIA's Parakeet TDT v3,
published in October 2026: same size, same languages.

**Recorded calls**, Russian with English terms, an hour and a half of the other side. There is no
reference text, so every place goes to a vote: how often a model stands alone against two that
agree.

| | alone | of it: missed, extra, another word | six words in a row lost |
|---|---|---|---|
| Whisper turbo | 4.1% | 1.7, 1.0, 1.4 | once |
| GigaAM v4 | 4.7% | 0.9, 1.9, 1.9 | never |
| Parakeet Ultra | 4.7% | 1.2, 1.9, 1.6 | never |
| Parakeet TDT v3 | 6.4% | 2.8, 1.8, 1.9 | six times |

Terms stay in Latin letters with each: GigaAM wrote 96% as many Latin words as Whisper, Ultra 102%.

**The read script** (`2026-12-19-parakeet.md`), three takes: errors, and terms in Latin letters of 29.

| | take 1 | take 2 | take 3 |
|---|---|---|---|
| Whisper, on the card | 4.8%, 24 | 7.2%, 19 | 3.2%, 26 |
| GigaAM v4 | 5.9%, 22 | 8.8%, 18 | 5.9%, 24 |
| Parakeet Ultra | 7.0%, 15 | 10.2%, 12 | 8.3%, 16 |
| Parakeet TDT v3 | 9.4%, 10 | 13.1%, 8 | 9.9%, 13 |

**English in a room**, three AMI meetings of four people round one microphone, talking over each
other: Whisper 48%, 27% and 33% of the words wrong, GigaAM 55%, 35% and 46%, Ultra 44%, 24% and 28%.

**Time.** Seconds of speech a second: on the CPU GigaAM 12, Ultra 8.5, Whisper 1.6; on the card 33, 35
and 8 to 14. The two channels of a call hold about as much speech as it lasted. The card holds
300 MiB for GigaAM and 820 for Ultra; loading takes half a second.

**Threads.** The decoder of both models runs on the processor, on the card too, in steps so small
that the engine's threads mostly wait for one another. By default there is one for nearly every
processor the system counts, and beside eight busy processes ten seconds of speech took GigaAM
13 s on the card and 13 on the CPU: whoever goes on working after a call would wait for its note
longer than the call took. With two threads beside the card it is 0.5 s, and with one a core on
the CPU 3.6. On a quiet machine they cost nothing: 2.35 s against 2.2 for 72 seconds of speech on the
card, 0.70 against 0.78 for ten on the CPU. Parakeet is the same, less sharply (3 s against 0.4 on the
card). The diarizer has no such steps: on the card the number changes nothing.

**Word times.** GigaAM's words start 0.19 s after Whisper's (the median) and end 0.05 s after; Ultra's
0.09 s and 0.11 s. Each token of GigaAM lasts 40 ms, and so do five in six of its words of three
letters. On the put-together meetings, whose speakers are known, with Nemotron's turns, the words
given to the wrong person are as few: Whisper 0.0%, 0.6% and 1.1%, GigaAM 0.7%, 0.6% and 1.3%, Ultra
0.8%, 0.6% and 1.5%. Starting the words 0.1 to 0.3 s earlier changed nothing.

**One voice in both channels.** Told by loudness, phrase by phrase, GigaAM's lost 24 words of the user
on four calls, 23 of them their own. Told by the words that stand in both channels and are louder in
the other one, on 18 calls: two sentences, both the user's own. With a loudspeaker mixed in as loud as
the call that left 66 to 90% of the other side's words under the user, and twice as loud all of them.

Told by its sound a copy is hard to miss. The other side is in the microphone of all 18 calls, though
all were in a headset: 50 times quieter, and later by 4 to 34 ms, the same to a tenth of a millisecond
through a call. The user's voice is in the other channel of one. The rule takes nothing from any of
them, 90 thousand words, and nothing at 176 delays made wrong on purpose. With a loudspeaker 0.4 to
1.5 m from the microphone in a simulated room, 0.3 to 2 times as loud as the call, mixed into three
calls, 150 s of each, and heard by GigaAM, 0 to 5 of 144–293 words of theirs stay under the user, and
0 to 2 of the user's own are lost.

Where the sides of a file do not stand as they sounded, a delay does not tell who spoke (2027-01-02).
The microphone's side moved in the same 21 pieces, copies left of 2347 and words of the other side
lost of 2904, with the rule of 2026-12-28 and now:

| Microphone early by | Copies left | Theirs lost |
|---|---|---|
| 0.05 s | 763, now 20 | 0 |
| 0.1 s | 1837, now 21 | 0 |
| 0.15 s | 2346, now 21 | 785, now 0 |
| 0.5 s | 2347, now 2347 | 1535, now 0 |
| 1.3 s | 2347, now 2347 | 1517, now 0 |

Farther than the sides of a new recording can stand, 0.2 s, the microphone may as well have the user's
own voice first, and nothing is left out.

The same pieces one after another for an hour, the microphone's clock 100 parts in a million slower:
4734 of 34848 words of theirs lost and 23655 of 27096 copies left, now 0 and 408, and 336 with one clock. By
time, 97 to 100% of what the other side said stood in the microphone beside loudspeakers, and 54 to 65%
in calls with the user's echo; counted by phrases the two were 91 to 100% and 62 to 80%. On 20 recorded
calls, 25 transcripts, nothing is taken.

The real echo, 11 times quieter than the voice and 1.0 to 1.1 s late, a program there has half
suppressed. GigaAM and Whisper wrote no more of the user's words after it than anywhere else; the
some 30 others GigaAM made of its eight minutes went with the label the diarizer gave them (ADR-023).
It takes 2 to 9 seconds for a call, on a machine busy with other work.

**The mic gate** silenced the microphone under the level of silence and under 0.3 of the other side's.
GigaAM hears no more of the other side with the second bar at 0.13 and without the first, and more of
the user: 2209 words instead of 2181 on four calls, 22 instead of 13 in three minutes of the call with
the loudest loudspeakers, and 153 instead of 38 in three minutes with a microphone made four times
quieter.

**The live note's seams.** Its pieces are a minute long, each with the last two seconds of the one
before. GigaAM hears a word in both within 0.06 s of the same moment. On 11 seams of three calls,
against 24 seconds around each heard at one go: with the second piece taking over at its first word
past the middle of what the two share, no word is lost and 5 are there twice or heard otherwise. The
rule before it, which left out a phrase that begins where one was heard already, lost 20 and doubled
26.

**Lines under a second.** The note left them all out as noise. Cut at pauses and at the ends of
sentences, 37% of GigaAM's segments last under a second and hold a tenth of its text, and all but 8
of 402 were heard by another model too; 5 of the 8 are hums. Of Whisper's such lines, after the
filters for silence and for the other side's voice in the microphone, 65% are words it was sure of
(0.7 or more on average), 22% words it was not, 14% hums. Keeping the first adds eight lines to a
hundred of a Whisper note, and one in sixteen of them repeats a word the other side says at that
moment. GigaAM hears more of them: 26 to 34% of the lines in its notes of recorded calls are up to
three words long, against 1 to 12% in the Whisper notes that left short lines out.

**A language GigaAM does not know**, FLEURS, 29 of them: it writes next to nothing (Georgian,
Hebrew, Korean, French), or what it heard in letters it knows (German, Polish). Of the words it
writes for Russian and English calls 46% or more are among two hundred common ones of the two
languages, and never fewer than 28% in fifty words in a row; for a news text read aloud it was 25%
and 20%. For 13 of the 29 it is 17% or less, all of them written in Latin letters. For ten more it
writes less than a word in three seconds of speech, where on calls people say two a second. Six
Slavic languages come out like Russian, in Cyrillic, 23 to 27%, and nothing in the text tells. So
the common words judge Latin text alone: in Cyrillic they would find no language of the 29, and take
a dry Russian report for one, 10% of whose words are among them (made up for the purpose). Numbers
come out in digits and count as words heard.

Bounds: of Parakeet's languages Russian and English alone were tried here. For the rest there are
the published figures (FLEURS: Ultra under v3 in every one).

## Decisions

Each is the agent's default unless a name stands by it.

1. **GigaAM v4 is the default** (maintainer). Whoever set no model gets it at the next recording:
   a download once, and other words in the note. Whoever set one keeps it.
2. **The choice is `TAPEBACK_STT_MODEL`**, the setting that names the local model already:
   `gigaam-v4`, `parakeet-ultra`, or Whisper's sizes as before. The backend stays `local`: nothing
   leaves the machine. Not taken: a new `TAPEBACK_TRANSCRIPT_MODEL` (the maintainer's idea of
   Dec 19): it was to get away from WHISPER in the name, which is done, and the same setting
   names OpenAI's model, so a second one would split it in two. A name that is none of these and
   no path or repository is refused when the settings load, with the list: `gigaam` or `parakeet`
   must not turn into a failed download after the call. Whether one's own Whisper is there is asked
   later, where it is needed (2027-01-02): a disk comes and goes, and a tray, a summary and a stop
   were refused for it. A folder that is not there, however it is written (only `owner/name` is a
   repository), and either of them without `model.bin`, OpenAI's own repository for instance, hold
   nothing faster-whisper can run: `tapeback process` refuses it at once, and `tapeback start` and
   the tray record the call and say so at its beginning.
3. **The language picks the default, nothing else does.** With no model set, `TAPEBACK_LANGUAGE`
   decides by the table above: `de` means Parakeet, `ja` Whisper, and `auto` GigaAM. A language
   somebody pinned is their word on what is spoken; refusing it would break their setup at an
   upgrade. A model that was set and does not know the pinned language is refused when the
   settings load, before a recording, with the names of those that do. tapeback never changes
   model by what it hears, by the card or by the load (maintainer, Dec 19).
4. **A note says when its language is not the model's.** With `auto` nobody told tapeback what is
   spoken, and GigaAM would write nonsense in silence. When its words read like neither Russian nor
   English (under a fifth of them common ones), or there are next to none for all the speech (under one
   in three seconds), the note and the output say so, with the command that makes the note again with
   Parakeet and the option for Whisper; the note's language is `unknown`. The words are judged on
   each side of the call by itself, from fifty of them on: a teacher's German is lost however much
   Russian the pupil speaks. The silence is judged over the whole call: the coughs of somebody who
   only listened are "speech" without words too. Six Slavic languages pass
   for Russian (Measured), so the documentation says which languages the model knows wherever it
   names the model, and so do `tapeback setup`, `status` and the line that opens each run.
   Not taken: the engine's language model, 27 MB. In English rooms it heard Welsh and Dutch, in
   a Russian reader Belarusian.
5. **`tapeback setup` asks which model**, Enter keeps the one in use, `--model NAME` answers for a
   script. The model is downloaded there and then, while the person is at the terminal, not after
   their next call. With a cloud backend there is nothing to ask. The minutes are the test
   laptop's:

   ```
   Speech model. Minutes to transcribe an hour of a call on a laptop,
   with a graphics card / on the processor alone:
     1  GigaAM v4       Russian and English                2 /  5
     2  Parakeet Ultra  23 more European languages         2 /  7
     3  Whisper turbo   100 languages, takes a glossary    5 / 40
   Which one? [1]:
   ```
6. **One engine for both, the diarizer's**: transcribe.cpp, pinned in the base package (ADR-023),
   in a process of its own (ADR-003). It gets pieces of speech of at most 25 s, found by the voice
   detector that comes with faster-whisper: GigaAM was made for no more, and Parakeet's memory grows
   with the piece, 4.3 MB a second. Speech up to 3 s apart goes in one piece, since a word is heard
   better among others: on a call the words that differ from Whisper's fell from 12.1 to 10.4% for
   Parakeet and from 12.4 to 12.0% for GigaAM. The recording is read five minutes at a time, so
   memory does not grow with it.
   Not taken: Whisper on the same engine. It runs there too, and the CUDA 12 libraries with
   `tapeback-cuda` could go, but the engine gives Whisper no word times (0.6.0 and its main branch
   on Dec 26), and speakers, silence and pauses are all decided by words. Worth asking again when it
   does.
7. **The files**: `handy-computer/gigaam-v4-e2e-rnnt-gguf`, 243 MiB, MIT, and
   `handy-computer/parakeet-ultra-gguf`, 706 MiB, CC-BY-4.0, both Q8, pinned by revision and
   checksum (ADR-012). Not taken: Parakeet TDT v3, NVIDIA's own (worse in every measurement above, at
   the same size); GigaAM-Dev, a third party's version tuned to IT terms (no better on the read
   script); GigaAM Multilingual v2 (three times the size, and Parakeet has the languages). Nor Vosk,
   looked at on Jan 2, 2027: its best model for Russian makes twice GigaAM's errors on the same twenty
   phrases of FLEURS, 9.0% against 4.4%, and writes without punctuation or capitals, and none of the 29
   English terms of the read script in Latin letters. In the languages left to Whisper its small models
   make two to ten times the errors of TinyASR (BACKLOG §40).
8. **Words are put together from tokens**, for both models by one rule. A word lasts from its first
   letter to its last: Parakeet counts the pause after a comma into the word before it.
   Words make a segment until a pause of half a second or the end of a sentence, so a reply of the
   other side stands between two sentences, not after the last of them. A line of the note goes on
   over a pause shorter than two seconds, where Whisper's goes on over one: Whisper hides the
   pauses inside its segments. With one second, recorded calls had three to five times as many
   lines that only went on with the same speaker; with two, about as many as Whisper's notes.
9. **A line under a second stays when it holds a word.** Left out are hums ("mm-hmm"), however long,
   and words Whisper was not sure of (maintainer, Dec 27). GigaAM gives no confidence, and Parakeet's
   is on a scale of its own (nearly every token above 0.9), so both count as sure, as OpenAI's words
   do; for the same reason no word of theirs is in italics.
10. **The language of the note, and its model.** For GigaAM the letters of the text say which of the
    two languages it is. Parakeet hears the language itself, takes no hint and does not name it: the
    note has the pinned one, or `unknown`, as with OpenAI, and the summary follows the text. The
    front matter names the model too, `stt_model:`, as `--model` takes it: two notes of one
    recording may differ by nothing else. So does the command a note gives to make it again: the
    setting may be another model by then.
11. **Settings made for Whisper stay Whisper's**: the glossary, the beam, the temperatures and the
    rest. The engine takes no terms for GigaAM, and on Parakeet they changed nothing. Whoever has
    set one is told in one line that this model does not use it. The filter that cuts out the
    subtitles Whisper makes up over silence is for its text alone: in 25 thousand words of calls
    the other two wrote none of them, and a real "thanks for watching" would be lost to it. So is
    the silence filter, which judges every word by its level: these models are given speech alone
    and make nothing up over silence, and a word of theirs may last a twentieth of a second. It
    took one word in seven of a quietly recorded call. Nor is a stretch of theirs left out for
    being quieter than the other side: what came over from it is told by its sound, and the mic
    gate silences only what leaks out of the loudspeakers (ADR-025).
12. **The device** is chosen as the diarizer's: the card through Vulkan when `resolve_device` clears
    it (ADR-004), the CPU otherwise and after a failure on the card. The engine gets two threads
    beside the card and one a core on the CPU, not its default (Measured, "Threads").
13. **Without the model there is no note**, as with Whisper: the first run without a network ends
    saying where the recording stays and how to process it later.

ADR-024 records decisions 1–6 and 9, ADR-025 the last of 11; ADR-001 gains a dated line.

## Shape

- `_stt_models.py`: the local models in one table: name, languages, pinned file, memory. A name that
  is not in it goes to Whisper.
- `transcriber.py` keeps what surrounds a model: the cache, the two channels in order, what is kept
  after Ctrl+C. It asks the model for the words.
- `_whisper.py`: faster-whisper, moved as it is, with its worker (`_worker.py`, `_isolated.py`).
- `_engine.py`: transcribe.cpp in a process of its own, moved out of `_nemotron.py`: its start, its
  progress, its death, the card and then the CPU.
- `_transducer.py` and `_transducer_worker.py`: GigaAM and Parakeet: tokens to words and segments;
  the second is the engine's process and finds the pieces of speech.
- `settings.py`: the default by language; an unknown name and a language the model does not know are
  refused.
- `cli_setup.py`: the question, `--model` and the download; `cli.py`: `process --model`.
- `scripts/bench_transcribe.py`: the new names.

## Acceptance

```gherkin
Scenario: A fresh install transcribes a call
  Given nothing is set
  When I record a call in Russian or English
  Then GigaAM transcribes it, the output says so and names its languages, and the note has the
    language of the call

Scenario: The first run has no network
  When I stop a recording and the model cannot be downloaded
  Then the output says where the recording stays, and the command it ends with makes the note later

Scenario: The live note is on
  When the call is being recorded, and its first piece waits for the model
  Then the output says that the model is being downloaded, or in one line why it cannot be, once

Scenario: The model is picked in setup
  When I run `tapeback setup` and pick Parakeet
  Then it is downloaded at once, and the next call is transcribed by it

Scenario: The language is pinned and the model is not
  Given TAPEBACK_LANGUAGE=de
  Then Parakeet transcribes, and with TAPEBACK_LANGUAGE=ja Whisper does

Scenario: A language the chosen model does not know
  Given TAPEBACK_LANGUAGE=de and TAPEBACK_STT_MODEL=gigaam-v4
  Then tapeback refuses before anything is recorded and names the models that know German

Scenario: A call in a language nobody named
  Given nothing is set, and a call in German
  When it is processed
  Then the note says that it reads like neither Russian nor English, and gives the commands for
    Parakeet and for Whisper

Scenario: A name that is not a model
  Given TAPEBACK_STT_MODEL=gigaam
  Then tapeback refuses before anything is recorded and lists the names

Scenario: My own Whisper is on a disk that is not there
  Given TAPEBACK_STT_MODEL=/run/media/disk/my-whisper, and no such folder
  When I record a call
  Then the output, or the tray's log, says at its beginning that it will get no transcript, and why
  And the line the call ends with makes its note later
  And `tapeback process` refuses at once, while the summary and `voices learn` work

Scenario: The rest of the note does not notice
  Given GigaAM or Parakeet
  When I process a call with two people on the other side
  Then every line has its speaker, a known voice has its name, and no word is in italics

Scenario: A short reply is a line of its own
  Given one person asks and the other says "yes" at once
  Then the answer is in the note, under who gave it, and a "mm-hmm" is not

Scenario: A call recorded quietly
  Given GigaAM or Parakeet, and either side recorded under the level of silence
  Then every word the model heard is in the note

Scenario: Somebody says "yes" while I speak
  Given GigaAM or Parakeet, and a "yes" four times louder than my microphone
  Then my sentence is in the note, and the "yes" too, each under who said it

Scenario: The other side comes out of my loudspeakers
  Given the microphone hears the other side, quieter or louder than the call has it
  Then the other side's words are in the note once, under who said them, and the output says how
    many were left out of my side

Scenario: The two sides of the file do not stand as they sounded
  Given the other side comes out of my loudspeakers, and the microphone's side begins early
  Then their words are in the note once, under them
  And farther than 0.2 s, as in an older recording, they stay under me as well, and none is lost

Scenario: My microphone has a clock of its own
  Given a USB microphone, loudspeakers and a long call
  Then the end of the note is as clean as its beginning

Scenario: A program lets me hear myself
  Then my words are in the note under me, however little the other side says

Scenario: I answer before the loudspeakers are silent
  Given the model hears the end of their sentence and my answer as one
  Then my answer is in the note under me, and their sentence under them

Scenario: My voice comes back from the other side
  Given the call has my phrases again, half a second late, with diarization or without
  Then all I said is in the note under me, with a microphone set low as well
  And what came back stands there once more, under the other side (BACKLOG §42)

Scenario: A colleague in my room is in the same call
  Given she is in it from her own laptop, and my microphone hears her before the network brings her
  Then all she says stands in the note under her, however near she sits
  And what my microphone heard of it stands under You as well (BACKLOG §42)

Scenario: We say goodbye together
  Then "bye, bye" is in the note under each of us

Scenario: We say the same one after the other
  Given a greeting said back, a "right" to my "right?", or a number read back, quieter than I am
  Then each of us has said it in the note

Scenario: A stereo file whose two microphones both hear everybody
  Then all that was said is in the note, and once

Scenario: Somebody there says "yes" and no more
  Given a quiet person whom loudness alone would take for my echo
  Then they are a speaker of the note, with every "yes"

Scenario: Somebody speaks with pauses
  Given GigaAM or Parakeet
  Then a speech with pauses of a second is one line, and two seconds of silence start the next

Scenario: Nobody speaks for a while
  Given ten minutes of a silent microphone in the middle of a call
  Then the note has nothing there, and the silence takes no time

Scenario: The note came out badly
  Given a note made with GigaAM
  When I run `tapeback process` on its recording with --model large-v3-turbo
  Then there is a second note, transcribed by Whisper, and my setting is as it was

Scenario: The card is hot, busy, missing or broken
  Then the words are the same, heard on the CPU, and the output says so

Scenario: An interrupted run is picked up
  Given the other side was transcribed and the run was stopped
  When I process the recording again with the same model
  Then only the microphone is transcribed; with another model, both are

Scenario: Whisper was set before the change
  Given TAPEBACK_STT_MODEL=large-v3-turbo
  Then Whisper runs as before
```

How each is proved: flows through the CLI with the engine faked at its boundary, as in
`tests/test_nemotron.py`, where people are tones and the fake hears them; one real run of each model
in the e2e suite; the packaging stands transcribe with the installed default and with Whisper.

## Order

In the Nemotron branch, on top of it (maintainer, Dec 27). One commit each:

1. Short replies stay in the note.
2. Whisper, and the engine's process, behind seams: moved, no behaviour changed.
3. GigaAM and Parakeet: pieces, words, the device; the choice, the default and the languages.
4. `process --model`; `tapeback setup` asks and downloads.
5. A note says when its language is not the model's.
6. The stands, the benchmark, the e2e suite.
7. ADR-024, README, the changelog.

Later: Whisper on the same engine, when it gives word times; a model that does the transcript and
the speakers in one pass (ADR-016), of which the engine already runs the first ones.
