# Changelog

All notable changes to this project will be documented in this file.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

<!-- New entries go HERE, via scripts/changelog_add.py — never under a dated release. -->
<!-- Subsections in order: Security / Added / Changed / Fixed / Removed / Docs. -->

### Security
- **The length of your recordings no longer goes to pyannote's authors.** pyannote.audio 4 sends them statistics of its use: how long each recording is, how many speakers it was told to look for, a session number; never the sound or the words. tapeback turns that off. `PYANNOTE_METRICS_ENABLED=true` turns it on again.
- **A stop from another terminal or the tray could send a meeting where its start would not.** `--no-summarize`, masking, a summary or a transcription on your machine and the address of your own API counted only in the terminal they were set in. A stop elsewhere could send a transcript you had refused to send, or the names you mask, or give a company what was meant for a model on your machine. The recording now keeps them. Restart a tray that was running before the upgrade: it does not know of this.
- A setting tapeback refuses is named without the others: the error could print an API key or a token whole.
- The process that transcribes no longer imports Python files from the directory tapeback was started in: a `json.py` lying in Downloads ran as you.
- A downloaded model file that does not match its pinned checksum is deleted. It used to be refused once and accepted by the next run.
- **With masking on, the name of a recording no longer goes to the LLM.** `tapeback start Anna-Petrova` sent it in the title of the note, however well the transcript was masked.
- `~/tapeback`, which tapeback makes for your notes when no vault is set, is readable by you alone. One that is there already keeps its permissions: `chmod 700 ~/tapeback`.

### Added
- **Speakers are told apart right after install.** Installing tapeback becomes much simpler: no Hugging Face account, no licenses to accept, no token, no 5 GB package. The first run downloads two models, 129 MiB, and every note after that says who spoke. It is faster and more accurate, too: an hour of a call takes half a minute on a laptop graphics card and three minutes on a CPU, and a short "yes" stays with the person who said it. The voices you have taught tapeback are still known. If the models cannot be downloaded, the note comes without speakers and says how to run it again.
- **Name the other person of a one-on-one call:** `tapeback start --with Anna`, or `tapeback process call.wav --with Anna` for a stereo recording. The other side goes by that name in the note, with or without diarization. The name is not used when diarization hears a second voice there, when the voice is like one you know by another name, or when it is nothing like the one you know by that name.
- **Pick the speech model yourself:** `tapeback setup` asks which one and downloads it at once, and `tapeback process <recording> --model NAME` makes a note again with another. The note says which model made it, and when a call was in a language GigaAM does not know, how to make it again.

### Changed
- **Notes are ready much sooner: GigaAM transcribes by default, not Whisper.** An hour of a call takes about 5 minutes on a laptop's processor instead of 40, and 2 instead of 5 with a graphics card. The first run downloads 243 MiB instead of 1.6 GB, and an NVIDIA card needs no CUDA libraries. GigaAM knows Russian and English. **For another European language there is Parakeet, for any other Whisper:** set `TAPEBACK_LANGUAGE`, and tapeback takes the model that knows it. If you have set `TAPEBACK_STT_MODEL`, your model stays. Two things only Whisper has: your glossary (`TAPEBACK_HOTWORDS`) and italics for the words it was unsure of. For either, `tapeback setup --model large-v3-turbo`.
- `TAPEBACK_YOUR_NAME` is taken where the recording starts, not where it is stopped.
- **pyannote is an option now, for more than eight people on one side of a call.** Set `TAPEBACK_DIARIZE_ENGINE=pyannote`; its package and token are as before. Without that setting `TAPEBACK_HF_TOKEN`, `TAPEBACK_MAX_SPEAKERS` and `TAPEBACK_CLUSTERING_THRESHOLD` do nothing, as the output says of the last two when they are set, and the `tapeback-diarize` package can be removed.
- `tapeback voices learn` takes 15 seconds of a person's own speech with nobody talking over it: a voice learned from scraps could give a stranger their name.
- `tapeback voices learn` does not add a voice to a person it is nothing like: with two people of one name in a profile, both went by it in every later note. A name typed in other letters, `ann` for `Ann`, is the same person, and a note with both is refused.
- **A recording that got no note is one command away from it.** When the processing fails, a setting is refused or the tray is quit during a call, the recording is kept with all its start was told, and the line about it ends with `tapeback process <its directory>`. It works in any terminal, and for the directories earlier versions left, too. `tapeback status` names the recordings without a note and their commands, for a terminal that was closed meanwhile. Until now such a line said where the sound lay, and after a failed merge no command could make a note of it.
- **Quit a running tray when you upgrade, and start it again.** The old one goes on with the new files and makes no note of any call after that, which only its log says. The recordings stay, and `tapeback process <their directory>` makes the notes.

### Fixed
- **Pressing Ctrl+C twice to stop a recording no longer costs you its note.** A second press within two seconds counts as one. A later one ends the work at once, with what is ready: a note of the words heard by then, or of all of them without the speakers and the summary. Before a word is heard the recording is kept, and the last line names the command for its note. It used to say "Aborted" and leave files no command made a note of. A call you broke off in the middle is not sent for a summary any more.
- **A letter typed in the terminal could cut a note short.** While a long call is being prepared, ffmpeg read what you typed, and a "q" ended it there: the note had the first minutes and not a word about the rest. In a shell loop over a list of files it ate the list.
- **A quiet microphone no longer costs you your words.** What you said under a fixed level was taken for silence, and so was what you said while the other side was three times louder. GigaAM and Parakeet hear it now; with Whisper it is as before.
- **Short replies stay in the note.** Everything said in under a second was left out as noise, so "Agreed?" stood there and "Yes." did not, nor a "No." with a pause after it. Now only a hum ("mm-hmm"), however long, and a word Whisper was unsure of are left out. A reply that is a number stays, too.
- **A terminal whose recording was stopped elsewhere could take over the next one.** When the next recording began right after the stop, Ctrl+C in the old terminal ended it, and a live transcript set to upload could send its sound. A `tapeback stop` pressed twice could end it too. Each now keeps to the recording it began or was asked to stop.
- **The tray could say it was idle while the microphone was being recorded.** Two quick clicks on its icon were enough. And when its recording was stopped in a terminal, it went on showing it, and its Stop could end the next one. It now keeps to the recording it shows and goes back to idle once that is over. Quitting it no longer ends a recording that runs in a terminal.
- **Two `tapeback start` at once both recorded, and a stop ended only one.** After a hotkey pressed twice the other one's recorders went on, the microphone included, until they were killed by hand. The second start is now refused.
- Stopping a recording moments after its start could leave a recorder running, your microphone's included, for as long as the computer was on.
- **A recording could erase an earlier one of the same name.** When `daily` gets no note, because its processing failed or was interrupted, its audio stays. The next `tapeback start daily` recorded over it, then removed it. Every recording now has a directory of its own, and the note keeps the name you gave.
- **A side that was not recorded at all was noticed only at the stop.** The sound server can give a recorder nothing, not even silence. After 10 seconds the terminal now says so, with the command that may bring the sound back, and the note says what was not recorded, up to the stop.
- **The two sides of a call could stand seconds apart in the note.** A device that woke up late, or a break in its sound, moved all its later words earlier. What each side said now stands where it was heard.
- **Words went missing from stereo notes, about one in a hundred:** Whisper gives some words no length, and the silence filter took them for silence. "Not on Friday" could become "not Friday". In a mono recording such a word could stand under the next speaker.
- **Ctrl+C while Whisper transcribes keeps what it has heard by then.** The note came out without a word, and a Whisper that ran out of memory half-way left no note at all. Now the note has everything up to that moment, and your side of the call too when only the other one broke off.
- With `TAPEBACK_LIVE=true` the meeting's note is begun as soon as you stop. The last minute of the draft was waited for, up to two minutes, and nobody reads it; its model could go on beside the next one, or after another terminal had stopped the recording. The draft also stayed in the vault when another terminal, or the tray, stopped it.
- A phrase Whisper gave without its words is no longer lost when the same person speaks right before or after it.
- **What the other side says out of your loudspeakers stands in the note once, under who said it.** It could stand under your name as well. Such a copy is told by its sound, so an answer in the same words stays, and the output says how many words were left out.
- `tapeback process` that fails, is stopped with Ctrl+C or has its terminal closed no longer leaves a copy of the meeting's sound in `/tmp`, nor a model at work.
- Processing a recording again reuses the words of the last run, as the README said, so only the speakers and the summary take time. It used to transcribe the whole meeting again, and to pay for a cloud upload again.
- A run that ends without a note leaves no copy of the sound in the vault. Every try used to add one, `call_1.wav`, 690 MB for an hour.
- A note links its own recording when the vault already had one of that name; it used to link the other meeting's.
- The line about the graphics card (clock, temperature, memory, throttling) is back in the output: NVIDIA's driver 620 writes the temperature with a fraction, and tapeback dropped the whole line.
- The speakers a cloud model told apart stay in the note when it gave the beginning of the call no speaker. The whole other side used to become "Other".
- Speech on the other side that has no speaker is "Other" in the note, when the diarizer hears nobody and when a cloud model leaves a phrase without a label. It had no label at all, and when the diarizer heard nobody its short replies were left out.
- **A Whisper download that was cut off is finished by the next run.** It used to leave a part of the model in the cache, and every run after that failed until somebody deleted it. The output now says when the model is being downloaded.
- The filter of the subtitles Whisper makes up over silence took real words along: the first one after a "Thanks for watching.", and in Russian a whole question about subtitles.
- **What a command cannot do, it says in one line:** a file with no sound in it, a model that could not be downloaded, a second `tapeback start`, a summary without an LLM key. It was a page of Python's traceback, in the tray's log too.
- A recording and a file can have any name with a letter or a digit in it: `tapeback start "weekly standup"` makes `weekly-standup`, and `tapeback process "My meeting.mp3"` works. A space or a dot used to be an error.
- With `TAPEBACK_LIVE=true` the terminal says that the speech model is being downloaded, and says in one line, once, why a live note gets no words: it was a page of Python's traceback every minute. A minute when one side is silent is not a warning any more, and the live note no longer pushes finished transcripts out of the cache a stopped run is picked up from.
- **The live note loses less.** A sentence said across the end of a minute is whole: it used to break off in the middle. When the speech model fails half-way through a minute, the rest of it is read again. One side's words stay when the other side fails, and so does a reply that two people begin at once.
- A Whisper of your own that cannot work, in OpenAI's original format or in a folder that is not there, is reported when the recording starts, in the tray's log too, and by `tapeback process` at once. It used to come out after the call, as "Unable to open file 'model.bin'".
- **`tapeback stop` left the microphone recording when a setting was refused.** A time zone or a language mistyped during the call, or another `.env` in the folder you stop it from, was enough. The recording now ends whatever the settings are, and the line about the refused one ends with the command that makes the note. `tapeback status` shows the recording in that case, too.
- A recording begins 0.4 seconds sooner: the sound server was asked for its sources twice.
- **Ctrl+C stops an upload to OpenAI.** The pieces of a long recording that were left were all sent after you had pressed it, and then the note had no word, though some had come back. Now no other piece is sent, the command ends at once, and the note has the words that are there. The next run does not pay for them again.
- A disk that fills up while a recording is copied to the vault no longer leaves half of it there under its name.
- **A live note begins as soon as its vault is there.** A disk mounted a moment after the start cost the live note of the whole call. Without its speech model it no longer reads the whole recording into memory every minute, and a warning of Whisper comes once, not with every minute.
- A stereo WAV of 24 or 32 bits, as field recorders and sound editors save it, is processed like any other. It ended in a page of Python's traceback, and one of 8 bits was heard as noise.
- **What you write into a note stays, also while tapeback works on it.** A summary can take half an hour with a local model, and `tapeback voices learn` minutes. Both then wrote the note as they had first read it: what you had typed since was gone, and a note you had moved came back under its old name. What stood above the transcript went with every summary, and on a full disk the transcript did. A summary you have changed, a task ticked in it, now stays below the new one.
- **A name put right in a note is put right for the calls to come.** `tapeback voices learn NOTE "Ana=Anna"` corrects a slip, two names typed for each other can change places, and somebody you know can go by another name: what was kept of the voice goes along. It used to stay under the old name as well, and then later notes named nobody, while two names swapped became one. What was said and what you wrote into the note yourself keep their words, and a recording named after a person keeps its link.
- Somebody you know by the name you go by yourself (`TAPEBACK_YOUR_NAME`) is no longer you in the note: both sides of the call used to be one person. They are Speaker N, and the output says how to give them another name.
- `tapeback voices learn` no longer takes a colleague's voice for Anna's. When a note made without diarization had the whole other side under her name, the voice heard longer was kept as hers, and named her in every later note. Now two voices in one person's lines teach nothing, and the output says how to tell them apart.
- `tapeback setup` and `tapeback status` say when the package for summaries is missing, and call it as the AUR and the `.deb` do. It used to come out after the call, with a command for pip. So they do of the package for a transcription in the cloud, and `tapeback start` warns of it.
- The words of past calls, which make a second run quick, are readable by you alone: `~/.local/share/tapeback/resume` was open to every user of the machine.
- A note you have given a title of your own is summarized like any other. It was refused, as one without a transcript.
- **A full disk ends in a line that says what to do.** A stop with no space for its own small file ended in a page of Python's traceback. With the recordings on another disk (`TAPEBACK_SESSIONS_DIR`) both sides went on being recorded, the microphone included, and after a refused `tapeback start` nothing but a kill by hand ended that. Now they end, and the note is made by the next `tapeback stop`, once there is space.
- `tapeback voices learn` no longer takes a voice out of another recording. When you had deleted the sound of a note and the next call took its name, the old note taught the voices of the new call.
- Quitting the tray while the sound of a call is being prepared ends that work too. ffmpeg went on by itself for minutes, writing beside the recording.

## [0.12.0] — 2026-12-23

### Added
- Add `--diarize-mic` to tell room speakers apart in stereo recordings.
- Pick a summary template for standups, customer calls, or project updates. You can also give tapeback a text file with your own instructions. The note keeps the same sections.

### Changed
- **The merged recording keeps the longer channel whole:** the shorter one is padded with silence instead of the longer one being cut.
- OpenAI transcription defaults to gpt-transcribe. Cloud notes keep channel text but not word timings or speaker labels. Explicit legacy models warn before shutdown.

### Fixed
- Show the FFmpeg error when merging a recording fails.
- Keep `--no-diarize` when another terminal stops a recording.
- **A recorder that dies mid-meeting no longer ends the recording silently.** The terminal names the channel, the time and the reason, the recorder is restarted, and the note marks the stretch that was not recorded. When both die at once, both are restarted; only a stop ends a recording.
- **Ctrl+C always gives a note.** A Ctrl+C that ended the recorders a moment before tapeback looked made it exit without one.
- **`tapeback status` and the tray no longer end a recording** whose recorder had died, and a stop from another terminal no longer races the one in progress.
- **A recording stopped within its first second says so in one line** instead of a traceback blaming the devices.
- **A recording whose processing fails says so in one line** with where its audio stays, instead of a traceback; the run log keeps the error.
- Summary errors report the reply length without printing its text. The masking preview also shows custom instructions without sending them.
- Keep quiet system-audio words in stereo transcripts when local speech detection supports them. The mic filter is unchanged.

## [0.11.0] — 2026-11-25

### Added
- Known voices go by name in the note. A speaker whose voice matches a voice profile in `~/.local/share/tapeback/voices/`, readable by you alone, takes that person's name; anyone else stays Speaker N. `tapeback voices learn <note> "Speaker 2=Anna"` makes a profile from a note's speaker and names it there, `voices list` shows who is known, `voices forget` deletes a voice. With `TAPEBACK_MASK_PII` on, these names are masked before the summary request.
- `TAPEBACK_YOUR_NAME` puts your own name in place of You, in the note and in its summary.

## [0.10.3] — 2026-11-24

### Added
- `tapeback start` warns when the other side is not being recorded. A meeting app playing to another output leaves the monitor silent; after 20 seconds of that, tapeback names the app and the command that moves it, and after two minutes it warns on the silence alone. A note whose system audio was silent throughout says so, and is not diarized: on a CPU that took longer than the recording, for nothing.

### Fixed
- Two people on a call are no longer merged into one speaker of the note. Speakers were joined when their long-term spectra were alike, and a call's codec makes everyone's alike; pyannote's own voice embeddings now tell them apart, and a small cluster of garbled or overlapping speech no longer becomes a speaker of its own.
- A long stretch of one speaker no longer becomes a single block of the note. With the other side silent, a whole call came out as one block under one timecode; a block now closes at a pause or after a minute, as everywhere else.

### Removed
- `TAPEBACK_SPECTRAL_MERGE_THRESHOLD`: the spectral merge it tuned is gone.

## [0.10.2] — 2026-10-30

### Added
- Architecture tests: the rules of AGENTS.md that code can break fail the test suite, among them a heavy import at the CLI's start, an SDK imported outside its module, text sent past the masking seam and a file over 500 lines. Development-only.
- A CRAP check before a release: `scripts/pre_release_qa.sh` fails on a function whose complexity outgrows its tests, and the limit only comes down. Development-only.
- Mutation testing before a release: mutmut changes the functions of nine modules, and `scripts/pre_release_qa.sh` fails when more of the changes go unnoticed by the tests than before. Development-only.

### Fixed
- A recording no longer depends on a pipe nobody read. parecord's messages went there: 64 KiB of them would have stalled the recorder, and its next message after the starting process exited would have killed it. They now go to `monitor.log` and `mic.log` in the session directory, which a failed session keeps.
- File descriptors no longer leak: one per transcription, and one per readiness poll while a local summary's model loads.
- A subtitle credit cut out of the middle of a sentence no longer comes back in the note. Local Whisper gives every segment its words, and the pass that marks unsure words in italics rebuilt the text from them, credit included.
- A Cyrillic transcript no longer fails the run under a locale whose encoding is not UTF-8. Caching a finished channel for a resume wrote it in that encoding, which cannot hold Cyrillic; the cache is now ASCII.
- A recording cut off inside an audio frame, as a killed process can leave one, is processed instead of failing with ValueError.
- Diarization no longer merges two speakers through a third. A speaker joins a merged group only when it resembles every member, not just one of them.
- A word said in a pause is no longer written twice or lost. A segment is cut between two words now, at the widest silence inside the pause, rather than through whatever word the pause's middle fell on.

## [0.10.1] — 2026-10-17

### Changed
- The Arch packaging stand gives the audio server a stub instead of installing pipewire-pulse and 29 more packages, none of which it runs: the smoke transcribes a file and never records. Development-only.

### Fixed
- `scripts/aur-publish.sh` publishes every PKGBUILD under `packaging/`, `tapeback-cuda` included. It named its packages one by one, and README offered `yay -S tapeback-cuda`, a package never published. A package AUR already holds is skipped, so a rerun for the same version publishes only what is new.
- Two install hints named the wrong thing. `tapeback tray` without its extra asked for pystray and Pillow, though the extra is dbus-next; the `tapeback-llm` AUR package told users to set `ANTHROPIC_API_KEY` and the rest, which tapeback reads from the environment only.

### Docs
- The README's uninstall commands work. They named every extra, so pacman refused the whole list when one was not installed and apt could not find one never installed; and `apt remove tapeback` leaves the extras behind, as apt does not remove packages installed from files along with their base. Arch takes `yay -Rc tapeback`, Debian and Ubuntu `dpkg -r` with the base last.
- The README names `local` and `openai_compatible` in the provider table, where a reader picks one, and `tapeback setup` in the quick start. It no longer says a `~` in `TAPEBACK_SESSIONS_DIR` is not expanded.
- `.env.example` shows the real default beam size, 4, and no longer suggests `GROQ_API_KEY` and the like in the file, where tapeback never reads them.
- A test fails a PR whose README misses an LLM provider, a package or a setting, or names one that does not exist. CONTRIBUTING, DEPLOY and `docs/release-testing.md` match the scripts again. Development-only.

## [0.10.0] — 2026-10-17

### Added
- `TAPEBACK_LLM_PROVIDER=local` writes the summary on this machine. Once transcription and diarization have given the GPU back, tapeback starts llama.cpp's `llama-server`, and stops it after the answer. The model, Qwen3.5-4B in 4 bits, downloads once on the first summary; `TAPEBACK_LLM_LOCAL_MODEL` names another GGUF. A model that does not fit in VRAM is retried once with half the context, the server waits up to ten minutes for a GPU thermal clamp to release before it starts, and one answer may take up to 30 minutes. A local summary never falls back to a cloud provider. The `tapeback-llm-local` package brings the server: on AUR it depends on `llama-cpp` from [extra], and the `.deb` carries a pinned llama.cpp release.
- `TAPEBACK_LLM_PROVIDER=openai_compatible` reaches any OpenAI-compatible API named by `TAPEBACK_LLM_BASE_URL` and `TAPEBACK_LLM_MODEL`, with its key in `TAPEBACK_LLM_API_KEY`. It never falls back to the other providers, nor they to it, and masking applies as with any provider. An address with credentials in it is refused, plain http to another host warns, and the request asks for one answer, not a stream. `TAPEBACK_LLM_TIMEOUT` (600 s) bounds one answer from it or from a cloud provider.
- `tapeback status` shows whether the LLM key and the HF token are set, never their values; for `openai_compatible` the endpoint's host and port, for `local` the model and the server it found.
- `tapeback setup` turns diarization and the summary on or off: flags for scripts, questions in a terminal. It edits `~/.config/tapeback/.env` in place, keeping its other lines, its mode and a symlink, and says when the environment or `./.env` overrides what it wrote.

### Changed
- Diarization looks for a thermal clamp on the GPU before it starts, as transcription does: a clamped card sends it to the CPU, which diarizes faster in that state, under the same `TAPEBACK_THERMAL_CLAMP_*` settings. It also reports its progress through the recording, the device it runs on and the GPU's clocks for the stage, and its warnings reach the run record.
- `tapeback summarize --provider` accepts every provider, `local` and `openai_compatible` included.
- A diarized note holds one transcript. It used to print the raw You/Other transcript and then the same text again with the speakers told apart, and the summary read both. `tapeback summarize` on an older note sends only its diarized half.
- The test-coverage floor rises from 90% to 94.5% and from now on only moves up. It used to be checked against the total rounded to a whole percent, so 93.6% would have passed a floor of 94; it is now checked to two decimals. Development-only.
- The LLM transport (providers, keys, the fallback chain, retries) moves from `summarizer.py` to `_llm.py`, and the five tables that described a provider become one. Development-only.
- Whisper's choice of device and compute type moves from `transcriber.py` to `_device.py`, under the 500-line limit; diarization takes its device from there too. Development-only.

### Fixed
- A `~` in a path setting is the home directory. README's quick start writes `TAPEBACK_VAULT_PATH=~/...`, and nothing expanded it: the vault became a directory named `~` inside wherever tapeback was started.
- A summary is written in the note's language. The prompt asked for "the same language as the transcript", and a small local model followed its English instructions instead and summarised a Russian meeting in English; it now names the language Whisper detected.
- The default LLM models are replaced: vendors had retired most of them or closed them to new keys, so a summary without `TAPEBACK_LLM_MODEL` failed. The defaults are now `claude-sonnet-5-5` (anthropic), `gpt-6-luna` (openai), `openai/gpt-oss-120b` (groq), `gemini-3.8-flash` (gemini), `nvidia/nemotron-3-super-120b-a12b:free` (openrouter), `deepseek-flash` (deepseek) and `qwen-plus` (qwen). An anthropic reply that opens with the model's reasoning no longer fails the summary.
- tapeback no longer dies in a directory whose `.env` belongs to another app, and no longer prints that file's values, secrets included, in the error. Keys tapeback does not know are ignored.
- Diarization gives its GPU memory back when it finishes. A long-running tray kept it reserved between recordings, leaving the next transcription too little VRAM for the GPU.
- Diarization no longer drops the words of a short piece. It cuts a segment wherever it hears another voice, and a piece under a second was dropped as a speech-detection artifact. It now joins the speech around it: pyannote's turns are not word-accurate, and on a line of its own such a piece gave a meeting a speaker who was not there.
- A text-only remote model (`gpt-transcribe`) no longer repeats the user's words once per pause. Its transcript has no word timestamps, yet the mic's was cut at every pause and each piece kept the whole text.
- The test suite no longer reads the machine's GPU. Transcriber tests compared the real card's free VRAM with the 1200 MiB floor and failed whenever something else held it. Development-only.
- The release check and the version bump see a package name with two parts, such as `tapeback-llm-local_X.Y.Z_`: its README line would have kept the old version. Development-only.

### Docs
- The README's LLM setup puts the key in `TAPEBACK_LLM_API_KEY`. The provider's own variable (`GEMINI_API_KEY` and the rest) is read from the environment, never from the config file, so the documented file never gave summarization a key.
- `.env.example` no longer suggests `TAPEBACK_CHUNK_LENGTH=2`, which the README measures as much slower; it shows the default, 30.
- The README warns that free models, OpenRouter's default among them, may keep or train on what they receive, and gives ollama.com's and anyapi.ai's addresses for `openai_compatible`.

## [0.9.10] — 2026-10-10

### Changed
- The packaging stands transcribe a short two-voice recording with the installed package instead of stopping at `tapeback --version`, and run daily as well: a dependency release can break a published version with no commit here. Development-only.

### Fixed
- Fresh installs transcribe again. PyAV 19, out since September 29, broke faster-whisper's audio decoding with `open() got an unexpected keyword argument 'metadata_errors'`, and the 0.9.9 `.deb`, AUR and `pip` installs all took it. PyAV is now held below 19.
- The `.deb` depends on `ca-certificates`. Without it, on a minimal Ubuntu 22.04, the first model download failed with `CERTIFICATE_VERIFY_FAILED`.

## [0.9.9] — 2026-10-06

### Security
- In-progress recordings no longer live in `/tmp/tapeback`. That path sits in a world-writable directory and was created with `mkdir(exist_ok=True, mode=0o700)`, which sets the mode only when it actually creates the directory — an existing one was accepted with no check of owner, mode or symlink. On a shared machine another local user could pre-create it and then read every meeting: raw microphone and system audio, captured before any masking applies. Sessions now go to `~/.local/state/tapeback/sessions` (on disk, user-owned, kept across a reboot so an interrupted meeting can still be processed) or wherever `TAPEBACK_SESSIONS_DIR` points, and the directory is verified private before use rather than assumed to be. This also ends recordings failing on a quota-limited tmpfs `/tmp`.

### Added
- Optional remote speech-to-text backends (`TAPEBACK_STT_BACKEND`; default stays `local` / faster-whisper). OpenAI is the first remote backend (`openai`). New settings: `TAPEBACK_STT_MODEL` (local default `large-v3-turbo`, OpenAI default `whisper-1`; `TAPEBACK_WHISPER_MODEL` is deprecated), `TAPEBACK_STT_API_KEY` (preferred over `OPENAI_API_KEY` for STT), and `TAPEBACK_STT_CONCURRENCY`. Remote STT requires `tapeback[stt]` (openai SDK; `tapeback[llm]` also installs it) and uploads meeting audio off the machine — PII masking cannot apply there. For the OpenAI backend, model capabilities are derived automatically: `whisper-1` keeps timestamps + local pyannote; `gpt-transcribe` skips local diarization (soft target ≤600s per upload, hard cap 1500s); `gpt-4o-transcribe-diarize` returns remote speaker labels (soft target ≤600s, hard cap 1400s). Long meetings are sliced under the 25 MiB size cap, the soft target, and the per-model hard duration cap.
- Remote STT resilience knobs: `TAPEBACK_STT_TIMEOUT` (default 900s — diarize slices need minutes of server time), `TAPEBACK_STT_MAX_RETRIES`, `TAPEBACK_STT_RETRY_BASE_DELAY`, `TAPEBACK_STT_HEARTBEAT_SECONDS`, `TAPEBACK_STT_FFMPEG_TIMEOUT`. Uploads use an app-owned OpenAI client (SDK retries off), retry timeouts/transient HTTP errors with backoff and in-flight heartbeats, and cache finished chunks so `tapeback process` on the same WAV only re-uploads what is missing.

### Changed
- Recordings are named in local time, not UTC: the note's file name, date and time. `TAPEBACK_TIMEZONE` sets another zone.
- `TAPEBACK_WHISPER_MODEL` now emits a `FutureWarning` (visible by default) instead of a hidden `DeprecationWarning`.
- `start` / `stop` / `process` print one stderr line when a remote STT backend is enabled, so uploads are not silent (live mode notes that audio is uploaded during the meeting and again after stop).
- Releases are cut by `scripts/release.sh patch|minor|major`, which refuses a tree `scripts/pre_release_qa.sh` has not passed (gate, e2e quality, .deb smoke). The version and the dated CHANGELOG section are written only there; between releases new entries go under `[Unreleased]` via `scripts/changelog_add.py`. `scripts/gate.sh` runs the CI checks locally. Development-only; released packages are unaffected.
- CI tests Python 3.13 and 3.14 on a pinned Ubuntu 24.04 runner. Packaging smoke adds Ubuntu 26.10 and an Arch build of the AUR package. The Gemini PR-review workflow is gone. Development-only.

### Fixed
- Two people no longer merge into one speaker in the note. A short echo or cross-talk cluster resembling both used to join them.
- Stopping a recording no longer waits five seconds. Stopped recorders stayed zombies, and the check took them for running.
- `tapeback start` no longer crashes with `No recording in progress` when `tapeback stop` already finished the session from another terminal.
- `tapeback start` also exits cleanly when a peer `stop` clears the session in the remaining window between the last `is_recording()` check and `recorder.stop()` (`NoActiveRecording`).
- Remote OpenAI STT no longer dies silently after a long SDK default timeout (~30 minutes with no status): owned timeouts, retries, heartbeats, and shorter default slice targets keep near-max diarize uploads visible and recoverable instead of failing with nothing saved.
- `TAPEBACK_WHISPER_MODEL` no longer leaks into remote backends: with `TAPEBACK_STT_BACKEND=openai` and no `TAPEBACK_STT_MODEL`, the deprecated alias is ignored and the OpenAI default `whisper-1` is used.
- Unknown OpenAI STT model ids are rejected at settings load with an explicit allowlist (`whisper-1`, `gpt-transcribe`, `gpt-4o-transcribe-diarize`) instead of silently falling through to gpt-transcribe capabilities.
- AUR: no stray `tapeback-debug` package, no debugedit errors on every bundled library.
- Release pages no longer carry a stray `Default.gitignore` file.
- The test suite no longer writes run records and resume-cache entries into your real `~/.local/share/tapeback`, where they evicted real ones. Development-only.

### Docs
- README's install commands name the current release. They still said 0.9.5, and now follow every release.

## [0.9.8] — 2026-08-05

### Added
- Optional PII masking for the LLM request (`TAPEBACK_MASK_PII`, off by default). Summarization is the only thing tapeback sends off the machine; with masking on, emails and phone numbers are replaced by `[EMAIL_1]` / `[PHONE_1]` placeholders before the transcript is sent — on the retry and on every fallback provider too — and the real values are restored in the summary written to the vault. The transcript on disk is never masked.
- `tapeback summarize --show-masked` prints the exact text that would go to the provider and stops — no request, no API key needed — with a tally of how many distinct values were masked. Without it "masking is on" is unfalsifiable from the outside, which for a privacy switch is the whole problem.
- `TAPEBACK_MASK_TERMS` masks names and other terms you list, case-insensitively and word-bounded, longest term first. This is the part that carries: across 56 real transcripts the built-in email and phone rules matched nothing, because what people say aloud in meetings is names. Matching is literal — every inflected form needs its own entry, since guessing them would silently rewrite unrelated words. Terms colliding with a transcript label (`You`, `Other`, `Speaker 1`) are refused with a warning.
- Progress during transcription: a percentage through the audio every 10 seconds, reported per channel (`transcribe mic: 40% (2:31 / 6:18)`). A long run now shows movement instead of a single opening line, and a channel stuck in a repeat loop is visible as a percentage that stops advancing.
- The resolved model, device and compute type are printed after the model loads (`Whisper: large-v3-turbo on cuda/float16`). A run that silently fell back to CPU used to be indistinguishable from a healthy GPU run; now it isn't. Shows `batch_size=N` when batching is enabled.
- Timings for two stages that previously ran untimed — reading the stereo channels and gating the mic. Their cost used to appear as unexplained dead time between stages.
- GPU telemetry during transcription (`TAPEBACK_GPU_TELEMETRY`, on by default): one line per stage with average/minimum SM clock, peak temperature, peak VRAM, and the share of samples where the card was thermally or power limited. On thermally constrained laptops a long run can spend most of its time clamped, which until now was indistinguishable from a slow model. Observation only — tapeback never changes clock or power caps. No-op without `nvidia-smi` or on CPU.
- Re-running an interrupted recording no longer redoes a channel it had already finished (`TAPEBACK_RESUME_CACHE`, on by default). A completed channel is cached against the audio and every setting that affects what Whisper outputs, so changing the model, glossary, language or any decoding parameter invalidates it. Partial channels are never cached — reusing a truncated one would make the next run call it complete. Resuming part-way *through* a channel was rejected deliberately: it would require `clip_timestamps`, which faster-whisper documents as disabling `vad_filter`, and VAD is half of why hallucinations on silence went away.
- Tests can no longer reach a live LLM vendor. Isolation swept `TAPEBACK_*` only, but provider keys are read under their own names (`ANTHROPIC_API_KEY`, `GROQ_API_KEY`, ...), so on a machine with any of them exported every test had a working provider chain and one forgotten mock would have billed the real API. Development-only; released packages are unaffected.
- Per-run JSON records (`TAPEBACK_RUN_LOG`, on by default) in `~/.local/share/tapeback/runs/`: the settings the run actually used, every status line, and the outcome (`completed` / `aborted` / `failed` with the error). Previously a run that failed or was interrupted left nothing behind, so there was no way to tell which configuration produced a given transcript — or why a recording never got one. Credentials are never recorded; the stored settings are an explicit allow-list.

### Changed
- **English technical terms now survive Russian speech.** New `TAPEBACK_HOTWORDS` setting, shipping a software-meeting glossary by default, biases decoding towards domain vocabulary. On a 31-minute recording it raised distinct English terms preserved in Latin script from 25 to 33 and cut the share of low-confidence words from 81.5 to 59.4 per 1000 — "tapeback", previously transcribed as "ты пупа ты бэк", now comes back as "tapeback". It reduces hallucinations rather than adding them. Replace the list with your own domain vocabulary, or set it empty to disable.
- The default glossary moved to its own module, [`src/tapeback/glossary.py`](src/tapeback/glossary.py), and was rebuilt from terms harvested out of real transcripts: `RabbitMQ` (seen as "RebitMQ"), `LayoutLMv3` ("Layout MV3"), `ONNX Runtime` ("Onyx, Runtime"), `Qwen` ("QVN"), `OpenVINO` ("OpenSWIFO"). `docTR` was tried and dropped — it still came back as "Dr. OCR", the hotword losing to the phonetic match with an ordinary English word, and a term that does not work still spends the token budget.
- **`TAPEBACK_COMPUTE_TYPE=auto` now resolves to `int8_float16` on CUDA instead of `float16`** — faster *and* smaller, which is not the usual trade-off. Measured on a GTX 1650 Ti with large-v3-turbo, same clip twice each: 14.16× vs 3.90× real time, 1115 MiB vs 2139 MiB. Quality does not pay for it: decoding the same audio both ways gave near-identical text, and across a benchmark grid int8_float16 had the lower share of low-confidence words. ctranslate2 falls back on its own where the type is unsupported.
- **Transcription is several times faster: `TAPEBACK_CHUNK_LENGTH` default raised 7 → 30.** Whisper's encoder is fixed at 30 seconds and faster-whisper zero-pads every window back to it, so a smaller value never made a pass cheaper — it only made the run need more of them. Measured on a 145 s recording: `2` → 390.6 s (slower than real time), `7` → 116.8 s, `30` → 41.4 s. Quality improved rather than regressed: on a 13-minute reference recording the new value produced no subtitle-corpus hallucinations at all, against 4 at `10` and 2 at `7`. If you set `TAPEBACK_CHUNK_LENGTH` yourself, remove the override.
- Enabling `TAPEBACK_BATCH_SIZE` now warns which settings batched inference silently ignores (`no_speech_threshold`, `condition_on_previous_text`, and every `temperature` value after the first). These are anti-hallucination settings, and the run otherwise looked identical.
- `nvidia-smi` is now queried through one helper shared by transcription and diarization, so a missing binary, a driver error and a hung query all degrade the same way instead of each module handling it differently.

### Fixed
- **Processing a long recording needs a third of the memory it did.** Channel analysis kept both stereo channels as float32 for the whole run and built them by converting the entire interleaved buffer at once, so a 37-minute 48 kHz recording peaked at 1272 MB and held 868 MB throughout. The channels are now read in chunks and kept as int16 — the format they are stored in — for a peak of ~434 MB and 434 MB held. On a machine with little free RAM this is the difference between running and thrashing swap, which in turn heats the CPU and drives the GPU into a thermal clamp.
- Four RMS calculations widened their samples before squaring; three did not. With int16 channels a near-full-scale sample squares past the type's range: two sites would have silently reported the loudest audio as the quietest, and `identify_user_speaker` — which accumulates across a whole speaker — went negative and produced a complex square root.
- **A CUDA out-of-memory no longer costs the whole GPU until you restart.** Transcription now runs in a child process (`TAPEBACK_ISOLATE_TRANSCRIPTION`, on by default). The leak is real and unfixable from Python — ctranslate2 builds the model on the C++ side, and a load that fails partway leaves its allocation behind with nothing in Python holding a reference; neither dropping the exception's traceback nor `CT2_CUDA_ALLOCATOR=cuda_malloc_async` recovers it. A process that exits does, though: measured on the configuration that used to strand the card, free VRAM went 3674 MiB → 95 MiB in-process and 3674 MiB → **3674 MiB** with isolation. Segments stream back line by line, so a worker killed mid-run still leaves its finished work with the parent. Credentials are not passed to the worker.
- Below `TAPEBACK_MIN_FREE_VRAM_MIB` free VRAM, tapeback uses the CPU instead of attempting a CUDA load that would leak on failure.
- **Ctrl+C no longer throws away the transcription.** The interrupt propagated out of the segment loop, so everything decoded so far was discarded — a run going for over two hours could produce nothing at all, which is how sixteen recordings ended up with no transcript. The segments already decoded are now kept and saved, the note is tagged `partial` with a visible warning so it cannot be mistaken for a complete one, and the second channel is skipped rather than making you interrupt twice. A further Ctrl+C still stops the process.
- VRAM is released even when transcription fails or is interrupted, so a failure there no longer starves the diarization that runs next.
- **Transcription no longer grinds for hours on a thermally clamped GPU.** On laptops sharing one heatsink between CPU and GPU, the controller cuts the GPU's power budget in response to a hot *system* — measured at 5 W against a 50 W default, clocks pinned to 300 MHz, while the GPU itself sat at 74 °C and the CPU package at 93 °C. The CPU is roughly 8× faster in that state (2.39× real time against 0.31×), so tapeback checks before each transcription stage and moves to the CPU, saying so. The check is retaken per stage — each runs in its own worker — so a clamp that clears between channels puts the next one back on the GPU rather than stranding the whole recording. Tunable via `TAPEBACK_THERMAL_CLAMP_CHECK`, `TAPEBACK_THERMAL_CLAMP_WAIT` and `TAPEBACK_THERMAL_CLAMP_CPU_FALLBACK`; `TAPEBACK_STAGE_PAUSE_SECONDS` sheds heat between stages to avoid the clamp in the first place.
- The clamp is not waited out by default. It clears on *system* idle, not on the GPU cooling: the shortest release measured was 451 s, and with a browser keeping the CPU busy it stayed latched for over an hour with the GPU at 72 °C. A short wait therefore almost never succeeds and only delays the CPU fallback, so `TAPEBACK_THERMAL_CLAMP_WAIT` now defaults to 0. Any wait that does happen is reported with elapsed time — an earlier version waited silently, which looked exactly like a hang.
- **Re-processing a recording that already lives in the vault no longer copies the audio again.** The vault never overwrites, so each re-run left another `_1.wav`, `_2.wav` beside the original; on the author's machine roughly 2.2 GB of a 5.5 GB audio directory was duplicates of recordings simply transcribed more than once.
- The microphone channel is no longer transcribed in a language of its own. Each channel ran its own auto-detection, and the mic — gated to near silence while you are only listening — had almost nothing to detect from, so it guessed wrong: notes came out labelled `language: en` with Russian text and stray Cyrillic inside English sentences. The monitor channel is now transcribed first and its detected language is reused for the mic. An explicitly configured `TAPEBACK_LANGUAGE` still wins over both.
- The "Diarized Transcript" section is no longer emitted when it only renames speakers. Every transcript that carried it duplicated the whole thing — same timecodes, same text, same recognition errors, with `Other` replaced by `Speaker 1` — doubling the file for no information. It now appears only when diarization actually splits the conversation between speakers.
- A long uninterrupted stretch of one speaker no longer collapses into a single block. Merging was bounded only by speaker changes and pause length, so a 31-minute recording rendered as two blocks whose last timecode was `[00:00:45]` — the text was intact but unnavigable. Blocks are now capped at 60 seconds.
- Whisper's subtitle-corpus hallucinations are stripped from transcripts: "Субтитры DimaTorzok", "Редактор субтитров …", "Корректор …", "Продолжение следует…" and similar. They appear mid-sentence, so the phrase is cut out and the surrounding speech kept; a segment that was nothing else is dropped.
- Tests no longer read the developer's `~/.config/tapeback/.env`. `Settings` declares that file as a source, so every test constructing `Settings()` inherited the ambient machine configuration — a machine with `TAPEBACK_CHUNK_LENGTH=2` set produced different results than CI, and assertions on default values were silently machine-dependent.

## [0.9.7] — 2026-06-18

### Added
- `tapeback-cuda` package (AUR + `.deb`) — installs the CUDA 12 cuBLAS/cuDNN runtime into the bundled venv, so GPU transcription works on CUDA 13 systems without manual setup. `yay -S tapeback-cuda` (or the matching `.deb`).

## [0.9.6] — 2026-06-18

### Added
- Per-stage timing in processing output — merge, split, load model, transcribe (mic and monitor separately), diarize, and summarize each report how long they took.
- Settings to tame wrong-language detection and hallucinations on quiet channels: `TAPEBACK_LANGUAGE_DETECTION_SEGMENTS`, `TAPEBACK_MULTILINGUAL` (per-segment detection for code-switching), and `TAPEBACK_HALLUCINATION_SILENCE_THRESHOLD`.
- Optional batched inference (`TAPEBACK_BATCH_SIZE`, off by default) — faster-whisper's `BatchedInferencePipeline`, several× faster transcription on GPU.

### Changed
- Faster post-recording processing: dropped a redundant ffmpeg pass that mixed both channels into a mono file the dual-channel pipeline never used.
- Faster transcription: default beam size lowered 5→4. The temperature fallback ladder is now exposed via `TAPEBACK_TEMPERATURE` (default keeps the full ladder, which breaks Whisper out of hallucination loops on noisy audio).
- Cleaner, faster mic channel: the mic is now silenced where you're only listening (mic quiet / monitor dominant) before transcription, so Whisper no longer hallucinates repeat loops on the pauses. Toggle with `TAPEBACK_GATE_MIC_SILENCE`.
- Whisper model loads from the local cache without contacting HuggingFace on every start — faster startup and no hang when offline (after the first download).

### Fixed
- CPU fallback during transcription and diarization now triggers only on real CUDA / out-of-memory / cuBLAS errors; unrelated failures surface instead of being masked by a slow CPU retry.
- The CUDA error that triggers a CPU fallback is now printed in full, so an out-of-memory failure can be told apart from a cuDNN/driver problem.
- GPU transcription now works on CUDA 13 systems: tapeback preloads the CUDA 12 cuBLAS/cuDNN libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12) on startup so ctranslate2 finds them — no manual LD_LIBRARY_PATH needed.

## [0.9.5] — 2026-05-21

### Fixed
- Tray icon now actually appears on GNOME Wayland (with the AppIndicator extension installed).
v0.9.4 registered with the watcher but the icon stayed invisible because our `WindowId` property was exposed as `u` (unsigned int) — the SNI spec mandates `i` (signed int), and GNOME Shell silently rejects mismatched signatures (`type u does not match expected type i`).
Fixed to `i`; regression test locks the signature so it can't regress.
- Added the AppIndicator accessibility-description SNI extensions (`IconAccessibleDesc`, `AttentionAccessibleDesc`, `OverlayIconAccessibleDesc`). Newer hosts query these and dbus-next raised `DBusError(UNKNOWN_PROPERTY)` when we didn't implement them; the error is gone now.
- `tapeback tray` no longer prints the AppIndicator hint twice. v0.9.4 both logged the message and printed it to stderr; the duplicate is removed (only the logger.warning remains).

### Changed
- AppIndicator hint message is now distro-neutral: lists install commands for Ubuntu/Debian (`apt`), Fedora/RHEL (`dnf`), and Arch (`yay`) instead of only Ubuntu.

## [0.9.4] — 2026-05-21

### Fixed
- `tapeback tray` on modern desktops (GNOME, KDE Plasma): rewrote the tray icon on top of [dbus-next](https://github.com/altdesktop/python-dbus-next) and a custom StatusNotifierItem / DBusMenu implementation. The previous pystray-based path defaulted to the legacy XEmbed protocol, which GNOME/KDE no longer provide on Wayland — the icon either failed to dock at all (`AssertionError: _systray_manager is None`) or appeared as a dead grey circle whose menu didn't open. pystray's AppIndicator backend needs system PyGObject (`gi`), which the bundled `.deb` Python can't access. The new SNI-direct implementation works in the bundled venv with no system C extensions. KDE Plasma works out of the box; GNOME still needs the AppIndicator Support extension installed (one-time, GNOME-side limitation, not ours).
- `.deb` build: switched from `uv python install` + `cp -a` to direct download of [python-build-standalone](https://github.com/astral-sh/python-build-standalone) by pinned date/version. The previous approach depended on `uv python find`'s layout, which differed between local and CI environments — the CI-built `.deb` had a broken bundled Python tree and `tapeback --version` failed with `exec: not found`. Direct download is byte-deterministic and fails fast if the tarball layout changes.

### Changed
- `tapeback-tray` optional-dependency now pulls in `dbus-next` instead of `pystray` + `Pillow`. The tray .deb's postinstall hook reflects the same.
- README install snippet for `.deb`: replaced the dynamic-version `curl | grep` snippet with a plain `VERSION=X.Y.Z` + `wget` + `apt install` form. Simpler to read, simpler to copy-paste.

### Added
- `.github/workflows/deb-e2e.yml` — PR-time end-to-end .deb smoke on a 5-image matrix (Ubuntu 22.04 / 24.04 / 26.04, Debian 12 / 13). Catches packaging regressions before they reach a release tag.
- `scripts/check-workflow-pins.py` + new CI step — validates every SHA-pinned GitHub Action against the GitHub API. Prevents a hallucinated 40-char hex from quietly slipping through to a release runner.
- `docs/release-testing.md` — layered checklist (local docker smoke → CI PR gate → optional `v0.9.X-rcN` tag → manual acceptance) so the .deb path is gated before every release.

## [0.9.3] — 2026-05-20

### Fixed
- Tray on GNOME Wayland: when `tapeback tray` starts on a GNOME-family Wayland session, it now prints an actionable warning explaining that the AppIndicator Support extension is required (the legacy XDG StatusNotifier protocol was removed upstream in GNOME 45+, so without the extension the icon appears but the menu does not respond). KDE Plasma Wayland is unaffected. Closes [#3](https://github.com/yastcher/tapeback/issues/3).

### Added
- Debian/Ubuntu `.deb` packages: built in CI via [nfpm](https://nfpm.goreleaser.com/) and attached to every GitHub Release. Mirrors the Arch split: `tapeback`, `tapeback-tray`, `tapeback-llm`, `tapeback-diarize`. Install with `sudo apt install ./tapeback_*.deb`. The base `.deb` bundles a standalone Python 3.13 (~75 MB extracted) from [python-build-standalone](https://github.com/astral-sh/python-build-standalone), so it works on any modern Ubuntu/Debian regardless of the system Python — including Ubuntu 26.04 LTS, which ships only Python 3.14 and would otherwise break our 3.13-tagged compiled wheels (faster-whisper, ctranslate2, pyav).
- `tapeback --version` flag — reads the installed package version via `importlib.metadata`.

## [0.9.2] — 2026-05-04

### Fixed
- `TAPEBACK_COMPUTE_TYPE=auto` always picked `int8` on 4 GiB cards: the 4096 MiB threshold could never be reached because the card's total VRAM is right at that limit.
`large-v3-turbo` actually needs ~1.5 GiB in float16, so the auto-quantize was spurious.
Auto now resolves purely from device (`cuda` → `float16`, `cpu` → `int8`); pin `TAPEBACK_COMPUTE_TYPE=int8` explicitly if your GPU is genuinely memory-tight.

### Changed
- Live transcription is now opt-in (`TAPEBACK_LIVE` defaults to `false`). Mid-recording transcription competes with the post-recording pipeline for GPU memory on small cards (4 GiB), causing long stalls. Set `TAPEBACK_LIVE=true` to re-enable; `--no-live` still works as a one-shot override.

## [0.9.1] — 2026-05-03

### Fixed
- CPU fallback didn't trigger when faster-whisper raised `RuntimeError` (e.g. `Library libcublas.so.12 is not found`) synchronously from `transcribe()` — eager language detection raises before yielding the segment generator, so the previous fallback (which only wrapped iteration) missed it. Both call-time and iteration-time CUDA failures now fall back to CPU and the recording survives.

## [0.9.0] — 2026-04-20

### Security
- `hf_token` and `llm_api_key` now stored as `pydantic.SecretStr` — prevents leakage through `repr(settings)`, tracebacks, or `model_dump_json()` output
- Path-traversal guard on `tapeback process --name`: session names are now validated (only `[\w-]+` allowed) before being used as vault path components; vault I/O also verifies the resolved destination stays under `vault_path`
- Atomic markdown writes: `save_markdown_to_vault` now uses write-temp + rename so Obsidian can't read a half-written transcript if tapeback crashes mid-write
- Upper version bounds pinned on all dependencies (`<2`, `<3`, etc.) to prevent unreviewed major-version upgrades from breaking the build

### Added
- Live transcription: Whisper transcribes audio in real-time during recording, writing a live markdown file to the vault that can be opened mid-meeting
- `--no-live` CLI flag to disable live transcription and use the old post-recording-only mode
- `TAPEBACK_LIVE` setting (default `true`) — enable/disable live transcription
- `TAPEBACK_LIVE_INTERVAL` setting (default `60`) — seconds between transcription cycles
- `TAPEBACK_LIVE_OVERLAP` setting (default `2.0`) — seconds of overlap between chunks for seamless transitions
- `TAPEBACK_LIVE_MIN_CHUNK` setting (default `5.0`) — minimum new audio (seconds) before triggering a transcription cycle
- `TAPEBACK_NO_SPEECH_THRESHOLD` setting (default `0.4`) — Whisper silence-rejection threshold; lower values suppress training-data hallucinations like "Субтитры DimaTorzok" on long pauses

### Fixed
- CPU fallback lost auto language detection: passed `"auto"` string to Whisper instead of `None`, causing errors on non-English transcripts
- Duplicate "## Diarized Transcript" section when diarization was skipped (via `--no-diarize` or missing HF token) — both sections were identical; now only "## Transcript" is rendered
- Whisper hallucinations on long pauses (e.g. "Субтитры DimaTorzok", "Продолжение следует") — `no_speech_threshold` now set to `0.4` (stricter than Whisper's default `0.6`)

### Changed
- Settings now fail-fast on invalid values: thresholds must be in `[0, 1]`, `pause_threshold` / `live_overlap` must be non-negative, `live_interval` / `live_min_chunk` must be positive, and `live_min_chunk` must be ≤ `live_interval` when live transcription is enabled — surfaced via `pydantic.ValidationError` at `get_settings()` instead of silent mis-behaviour deep in the pipeline
- Internal refactor: extracted `tapeback._gpu` (CUDA memory helper), `tapeback._lazy` (single lazy-load site for `Transcriber`), and `tapeback.speaker_merge` (spectral clustering) — no user-visible change, but `diarizer.py` and `channel.py` are now under the 500-line limit and no longer need `PLR0912` / `PLR0915` ignores
- Default language changed from `en` to `auto` — Whisper now auto-detects the spoken language
- `tapeback start` now detects when recording stops (e.g. via `tapeback stop`) using a polling loop instead of `signal.pause()`
- `TAPEBACK_CHUNK_LENGTH` default raised from `2` to `7`: 2-second chunks fragment Whisper's context and cause hallucinations and broken sentences on non-English speech; `7` balances context against hallucination risk on long pauses
- Low-confidence word threshold (italic marker) lowered from `0.5` to `0.35`: fewer false positives on English loanwords inside Russian/mixed-language speech

## [0.8.10] — 2026-04-04

### Fixed
- Speaker misattribution: words from one monitor speaker assigned to another; switched from whole-segment majority vote to word-level diarization split
- Interleaved single-word segments during simultaneous speech; consecutive same-speaker segments now consolidated
- False extra speaker from echo/crosstalk: minor speakers (< 15s and < 20% of dominant) absorbed with lower merge threshold (0.92)
- Headphone bleed falsely attributed to "You": crosstalk filter drops mic segments where monitor channel is louder

### Added
- Two-section transcript output: raw Whisper transcript (## Transcript) then diarized (## Diarized Transcript) for comparison
- Low-confidence word marking: Whisper words with probability < 0.5 shown in *italics*
- VRAM pre-check before diarization: skips CUDA when free VRAM < 1500 MiB to avoid slow OOM fallback
- Decomposed `diarizer.py` into `diarizer.py` + `channel.py` for channel-related utilities

### Changed
- `TAPEBACK_CHUNK_LENGTH` default lowered from `15` to `2` for finer VAD granularity

## [0.8.9] — 2026-04-02

### Fixed
- Lost speech after long pauses: Whisper VAD merged all speech chunks into one stream, losing speakers separated by silence; added `chunk_length=15` to split VAD output before transcription

### Added
- `TAPEBACK_CHUNK_LENGTH` setting (default `15s`) — max VAD chunk size before splitting for Whisper

## [0.8.8] — 2026-04-02

### Added
- Auto VRAM detection: `TAPEBACK_COMPUTE_TYPE=auto` (new default) picks `int8` when free GPU memory < 4 GiB, avoiding CUDA OOM with fallback to slow CPU
- `TAPEBACK_SPECTRAL_MERGE_THRESHOLD` setting (default `0.96`) for speaker merging sensitivity

## [0.8.7] — 2026-04-01

### Fixed
- Speaker diarization: two different speakers incorrectly merged into one; raised spectral merging cosine similarity threshold from 0.92 to 0.95
- PyAV `UnicodeDecodeError` crash on non-English locales: `os.environ` alone doesn't change the C locale after Python startup; added `locale.setlocale(LC_MESSAGES, "C")` to actually switch glibc's `strerror_r()` output to ASCII

## [0.8.6] — 2026-04-01

### Fixed
- PyAV `UnicodeDecodeError` crash on non-English locales (e.g. Russian): set `LC_MESSAGES=C` to force ASCII error messages from `strerror_r()`

## [0.8.5] — 2026-03-31

### Added
- AUR package `tapeback-tray`: system tray icon as separate meta-package
- `scripts/aur-publish.sh` now publishes all 4 AUR packages (added tapeback-tray)

### Changed
- Consolidated unit tests into integration flow tests, moved shared fixtures to `tests/fixtures.py`

## [0.8.4] — 2026-03-30

### Added
- System tray icon (`tapeback tray`): start/stop recording from the tray, no terminal needed
- `[tray]` optional extra: `uv pip install tapeback[tray]` (pystray + Pillow)

### Changed
- Extracted `LLMProvider` type alias from inline Literal in settings.py
- Replaced monkey-patched `Exception.status_code` in tests with proper `_HttpError` class
- Removed all `[[tool.ty.overrides]]` sections from pyproject.toml — fixed root causes instead
- Moved fixtures to `tests/fixtures.py`, reduced local imports in `pipeline.py`
- Replaced `assert` in summarizer with explicit `RuntimeError` check
- Diarizer: replaced `**kwargs` dispatch with explicit `_run_pipeline()` method

## [0.8.3] — 2026-03-29

### Fix
- install from AUR now worked

## [0.8.2] — 2026-03-29

### Added
- `scripts/aur-publish.sh`: one-command AUR update for all 3 packages (tapeback, tapeback-llm, tapeback-diarize)

### Changed
- `scripts/release.sh` now shows AUR publish step in next-steps output

## [0.8.1] — 2026-03-28

### Changed
- AUR publishing workflow documented in release process

## [0.8.0] — 2026-03-27

### Added
- `scripts/release.sh`: version bump across pyproject.toml, PKGBUILD
- AUR packages: `tapeback-diarize`, `tapeback-llm` (optional extras as separate packages)
- Version validation step in publish.yml (tag must match pyproject.toml)
- Lint + tests run before PyPI publish

### Changed
- **PyPI package renamed to `tapeback`**, CLI command `tapeback`, Python module renamed to `tapeback`
- CLI command renamed from `meetrec` → `echo-vault` → `tapeback` (entry point, help texts, temp dirs, state dir)
- Speaker diarization (pyannote/torch) moved to optional dependency: `tapeback[diarize]`
- LLM SDKs (anthropic/openai) moved to optional dependency: `tapeback[llm]`
- Base install no longer requires PyTorch or LLM SDKs (~2 GB smaller)
- Monitor channel segments default to "Other" speaker when diarization is not available
- PKGBUILD rewritten with venv-based install (Python deps from PyPI, system deps from pacman)
- Nix flake: extras variants (`#llm`, `#diarize`, `#full`) via `nix run`

### Security
- GitHub Actions pinned to commit SHA (prevents supply-chain tag hijacking)
- CI workflow: explicit `permissions: contents: read`
- Publish workflow: type check step added, awk regex dots escaped in changelog extraction

## [0.7.0] — 2026-03-26

### Added
- LLM provider fallback chain: if primary provider fails, tries next available provider
- Spectral similarity speaker merging to reduce pyannote over-segmentation of single speakers
- PyPI publishing via GitHub Actions (Trusted Publisher)
- GitHub Release automation with changelog extraction
- AUR PKGBUILD (`packaging/PKGBUILD`)
- Nix flake (`flake.nix`)
- VHS demo script (`packaging/demo.tape`)

### Changed
- License changed from proprietary to Apache-2.0
- Minimum Python version lowered from 3.14 to 3.13
- Type checker switched from mypy to ty (Astral)
- `DEFAULT_MODELS` moved to `settings.py` as single source of truth
- Default Gemini model updated to `gemini-2.5-flash` (2.0 deprecated)
- README rewritten with installation guide, configuration reference, CLI examples, roadmap
- CLI help texts expanded with examples and usage guidance

### Fixed
- Markdown fence stripping: LLM responses wrapped in ```json``` now parsed correctly

## [0.6.0] — 2026-03-23

### Added
- Free/cheap LLM providers: Groq, Gemini, OpenRouter, DeepSeek, Qwen
- Retry with exponential backoff on 429/529 rate limit errors (3 retries, 5s→10s→20s)
- `models.py`: domain objects extracted into dedicated module
- `vault.py`: Obsidian vault I/O separated from formatting
- Session name validation (alphanumerics, dashes, underscores only)
- Restrictive permissions (0700) on `/tmp/tapeback` temp directories
- mypy strict mode
- Coverage threshold (85%) enforced in CI

### Changed
- `formatter.py`: pure formatting only, no I/O (moved to `vault.py`)
- `diarizer.py` no longer depends on `transcriber.py`, both import from `models.py`
- `summarizer.py` no longer defines domain models, imports from `models.py`
- Expanded ruff rules: W, G, PLC, PLR, S (security)

## [0.5.0] — 2026-03-22

### Added
- LLM summarization: brief summary, action items, key decisions
- `summarize` CLI command for re-summarizing existing transcripts
- `--no-summarize` flag for `start` and `process` commands
- Anthropic and OpenAI provider support
- Non-fatal summarization, transcript always saved first

### Changed
- Python 3.14 migration (PEP 758 exception syntax)
- Testing Trophy refactoring: more integration tests, fewer unit tests

### Fixed
- Audio device hot-switching: `@DEFAULT_MONITOR@`/`@DEFAULT_SOURCE@` follow device changes

## [0.4.0] — 2026-03-21

### Added
- Pause detection: split segments on word gaps >= threshold (configurable)
- CLI integration tests via CliRunner with mocked ML models
- Coverage reporting enabled by default in pytest

### Changed
- Strict typing refactoring across all modules
- Trophy testing approach: integration tests as primary coverage

### Fixed
- Segment splitting at actual silence gaps in raw mic audio

## [0.3.0] — 2026-03-18

### Added
- Stereo channel support: per-channel transcription (mic + monitor)
- Audio normalization (loudnorm) before transcription
- RMS-based crosstalk filtering to reject Whisper hallucinations on silent channels
- Channel-based speaker attribution (mic=You, monitor=Others)

### Fixed
- GPU memory management: free CUDA memory between transcription and diarization

## [0.2.0] — 2026-03-17

### Added
- Speaker diarization via pyannote, identifies "You" vs remote participants
- Speaker identification using mic/monitor RMS energy ratio
- Dual-channel recording (monitor + mic as separate WAV files)

## [0.1.0] — 2026-03-17

### Added
- Initial release
- Dual-channel audio recording via parecord (PulseAudio/PipeWire)
- Local transcription with faster-whisper (CUDA with CPU fallback)
- Markdown output with YAML frontmatter and `[HH:MM:SS]` timecodes
- Obsidian vault integration: saves audio + markdown
- pydantic-settings configuration with `TAPEBACK_` prefix
- `start`, `stop`, `process`, `status` CLI commands
