# tapeback

Local meeting recorder for Linux. Records system audio + microphone via
PipeWire/PulseAudio, transcribes on your machine, tells the speakers apart,
summarizes, and saves Markdown to your Obsidian vault. Transcription stays on your
machine unless you opt into a remote STT backend (OpenAI today). The summary comes from
the LLM provider you choose, or from a model on your machine with
`TAPEBACK_LLM_PROVIDER=local`: then nothing leaves it.

Works with any video call platform: Google Meet, Zoom, Teams, Telegram, Discord, Slack huddles.

![tapeback in Obsidian](docs/obsidian-screenshot.png)

## Features

- **Live transcription** (opt-in): read the transcript while the meeting is still going — tapeback transcribes in the background every 60 seconds (set `TAPEBACK_LIVE=true`)
- **Platform-agnostic**: captures OS-level audio, works with any app
- **Local transcription, no graphics card needed**: an hour of a call takes about five minutes on a laptop's processor, two with a graphics card. GigaAM transcribes Russian and English, Parakeet 23 more European languages, Whisper the rest of its 100 ([which one to take](#speech-models))
- **Optional remote STT**: set `TAPEBACK_STT_BACKEND=openai` to use a remote transcription backend instead of the local model. OpenAI is the only remote backend today (requires `tapeback[stt]` + `TAPEBACK_STT_API_KEY`; meeting audio leaves the machine). Uploads retry on timeouts or transient errors. Finished chunks are cached against the prepared audio and settings.
- **Speaker diarization out of the box**: up to eight people on the other side are told apart right after install, with no account and no token ([details](#speaker-diarization)). With `--diarize-mic` it also separates [the people in the room](#room-speakers)
- **Known voices by name**: a speaker whose voice matches a voice profile is named in the note, the other person of a one-on-one call can be named in advance (`--with Anna`), and your own side can carry your name instead of "You" ([details](#speaker-names))
- **Stereo channel separation**: your mic (left) vs. others (right) for "You" attribution by default
- **Says when the other side is not recorded**: while you record, it names a meeting app that plays to an output tapeback does not record, with the command that moves it ([details](#the-other-side-is-missing-from-the-note))
- **Survives a recorder that dies, and says when one gets no sound**: the first is restarted, for the second the terminal names what helps, and the note says where a channel was not recorded ([details](#a-recorder-stopped-or-got-no-sound))
- **Obsidian-native output**: Markdown with YAML frontmatter, wikilinks to audio files
- **LLM summarization**: Anthropic, OpenAI, Groq, Gemini, DeepSeek, OpenRouter, Qwen (with automatic provider fallback), any OpenAI-compatible API, or a model on this machine (`TAPEBACK_LLM_PROVIDER=local`, no key needed). Choose a [template](#summary-templates); the summary stays in the meeting's language
- **System tray**: start/stop recording from the tray icon, no terminal needed
- **CLI-first**: `tapeback start`, Ctrl+C to stop, done

tapeback is modular — the base package records, transcribes and tells the speakers apart.
The tray icon and LLM summaries are optional and installed separately.

## Installation

### Arch Linux (AUR)

```bash
yay -S tapeback                              # recording, transcription, speakers
yay -S tapeback tapeback-tray                # + system tray icon
yay -S tapeback tapeback-llm                 # + LLM summaries
yay -S tapeback tapeback-llm-local           # + LLM summaries on this machine
yay -S tapeback tapeback-cuda                # + Whisper on the GPU of a CUDA 13 system
yay -S tapeback tapeback-tray tapeback-llm tapeback-llm-local tapeback-cuda  # everything
yay -S tapeback tapeback-diarize             # + pyannote, for more than eight speakers on one side
```

All system dependencies (ffmpeg, PipeWire) are installed automatically.

### Ubuntu / Debian (.deb)

Pre-built `.deb` packages are attached to every
[GitHub Release](https://github.com/yastcher/tapeback/releases). Pick a version
(see the releases page for the current one), download, install:

```bash
wget https://github.com/yastcher/tapeback/releases/download/v0.12.0/tapeback_0.12.0_amd64.deb
sudo apt install ./tapeback_0.12.0_amd64.deb

# Optional extras:
sudo apt install ./tapeback-tray_0.12.0_all.deb       # tray icon
sudo apt install ./tapeback-llm_0.12.0_all.deb        # LLM summaries
sudo apt install ./tapeback-llm-local_0.12.0_amd64.deb  # LLM summaries on this machine (needs tapeback-llm)
sudo apt install ./tapeback-cuda_0.12.0_all.deb       # Whisper on the GPU of a CUDA 13 system
sudo apt install ./tapeback-diarize_0.12.0_all.deb    # pyannote, for more than eight speakers on one side
```

The base package bundles its own Python interpreter (from
[python-build-standalone](https://github.com/astral-sh/python-build-standalone))
so it works on any modern Ubuntu or Debian regardless of the system Python
version. Its system dependencies are `ffmpeg`, `pulseaudio-utils` (for
`parecord` / `pactl`) and `ca-certificates`.

### pip / uv

Install system dependencies first:

```bash
# Arch / Manjaro
sudo pacman -S python uv ffmpeg pipewire-pulse

# Ubuntu / Debian
sudo apt install python3 pipx ffmpeg pulseaudio-utils

# Fedora
sudo dnf install python3 pipx ffmpeg pipewire-pulseaudio
```

Then install tapeback:

```bash
uv tool install tapeback                          # recording, transcription, speakers
uv tool install "tapeback[tray]"                  # + system tray icon
uv tool install "tapeback[stt]"                   # + remote OpenAI STT
uv tool install "tapeback[llm]"                   # + LLM summaries (also installs openai)
uv tool install "tapeback[tray,stt,llm]"          # everything
uv tool install "tapeback[diarize]"               # + pyannote, for more than eight speakers on one side
```

`tapeback[stt]` installs the openai SDK for remote transcription.
`tapeback[llm]` also installs that SDK (plus anthropic), so remote STT works if
you already have the LLM extra. [Local summaries](#local-summaries) need the LLM
extra and llama.cpp's `llama-server` on PATH.

### pipx or Nix

```bash
# pipx
pipx install tapeback
pipx install "tapeback[tray,llm]"                 # everything

# Nix
nix run github:yastcher/tapeback                  # basic
nix run github:yastcher/tapeback#tray             # + system tray icon
nix run github:yastcher/tapeback#llm              # + LLM summaries
nix run github:yastcher/tapeback#full             # everything
nix run github:yastcher/tapeback#diarize          # + pyannote, for more than eight speakers on one side
# local summaries also need llama.cpp's llama-server on PATH (nixpkgs: llama-cpp)
```

## Quick start

```bash
tapeback start                     # start recording, Ctrl+C to stop
```

That's it. The transcript is saved to `~/tapeback/meetings/`.

To save to your Obsidian vault instead:

```bash
mkdir -p -m 700 ~/.config/tapeback    # yours alone: keys go there too
echo 'TAPEBACK_VAULT_PATH=~/Documents/obsidian/vault' >> ~/.config/tapeback/.env
```

Diarization is on and needs nothing; the summary needs an LLM. `tapeback setup` asks which
[speech model](#speech-models) to take and downloads it, turns diarization and the summary on
or off, and says what is still missing.

**If you speak neither Russian nor English on calls, say so before the first one:** the model
that comes by default knows only these two. Set your language, and tapeback takes a model that
knows it:

```bash
mkdir -p -m 700 ~/.config/tapeback
echo 'TAPEBACK_LANGUAGE=de' >> ~/.config/tapeback/.env
```

## Speech models

Which one transcribes depends on the languages of your calls:

| You speak | Take | `TAPEBACK_STT_MODEL` | Download | Minutes for an hour of a call, with a graphics card / without |
|---|---|---|---|---|
| Russian, English, or both | GigaAM v4, the default | `gigaam-v4` | 243 MiB | 2 / 5 |
| another European language | Parakeet Ultra | `parakeet-ultra` | 706 MiB | 2 / 7 |
| any other | Whisper | `large-v3-turbo` | 1.6 GB | 5 / 40 |

The minutes were measured on a laptop with an i7-10750H and a GTX 1650 Ti.

`tapeback setup` asks which one to take, and `tapeback setup --model parakeet-ultra` takes it
without asking. With no model chosen, the language in `TAPEBACK_LANGUAGE` picks one: Parakeet
for `de`, Whisper for `ja`. Nothing else does: tapeback does not change the model by what it
hears.

- **GigaAM** knows Russian and English and no other language. A call in German comes out as
  nonsense or nearly empty; the note then says so and gives the command that makes it again
  with Parakeet. Belarusian, Bulgarian, Czech, Polish, Serbian and Ukrainian look like Russian
  to that check, so choose their model yourself.
- **Parakeet** knows Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish,
  French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese,
  Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian. It hears which one is
  spoken by itself, and does not say which: the note has `language: unknown` unless
  `TAPEBACK_LANGUAGE` names it.
- **Whisper** knows [100 languages](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py),
  those two models' included. It alone takes a glossary (`TAPEBACK_HOTWORDS`) and the other
  [decoding settings](#transcription), and it hears terms a little better: in a text dense with
  English ones it made 1 to 3 errors fewer in a hundred words than GigaAM. Its smaller sizes,
  such as `small`, are quicker and hear worse. On a CUDA 13 system its graphics card needs
  [`tapeback-cuda`](#whisper-falls-back-to-the-cpu-on-cuda-13-systems); the other two use the
  card through Vulkan and need nothing.

If a note came out badly, make it again with another model. The first note stays, and your
setting does too:

```bash
tapeback process ~/tapeback/attachments/audio/2026-03-23_14-30-00.wav --model large-v3-turbo
```

## System tray

Run without a terminal — right-click the tray icon to start/stop recording:

```bash
tapeback tray
```

Icon color shows the current state:
**gray** = idle, **red** = recording, **orange** = processing.

The tray shows and stops one recording: the one started from it, or one in progress when you
ran it. It goes back to gray when that one is stopped in a terminal. A recording you start in a
terminal later is not shown there: end it with `tapeback stop`.

To autostart on login, create `~/.config/autostart/tapeback-tray.desktop`:

```ini
[Desktop Entry]
Name=tapeback
Exec=tapeback tray
Type=Application
X-GNOME-Autostart-enabled=true
```

tapeback's tray speaks the StatusNotifierItem D-Bus protocol directly — no
pystray, no GTK, no XEmbed. KDE Plasma, Hyprland (with waybar), and Sway
(with waybar/eww) display it out of the box on both X11 and Wayland.

### GNOME

GNOME Shell does not display SNI items natively. Install the
**AppIndicator Support** extension (one-time setup, also needed by Slack,
Dropbox, etc.):

```bash
# Ubuntu / Debian
sudo apt install gnome-shell-extension-appindicator
# Fedora
sudo dnf install gnome-shell-extension-appindicator
```

Open the **Extensions** app, enable **Ubuntu AppIndicators** (or
**AppIndicator and KStatusNotifierItem Support**), log out + back in.
`tapeback tray` prints this hint to stderr on startup if it detects an
affected session. See [issue #3](https://github.com/yastcher/tapeback/issues/3)
for background.

## Speaker diarization

tapeback tells the people on the other side apart, up to eight of them, right after
install: no account, no token, nothing to set up. Without diarization
(`TAPEBACK_DIARIZE=false`, `--no-diarize`) your mic is labeled "You" and everything else
"Other".

The first run downloads two models, 129 MiB together; after that it works offline.
[Nemotron-3-Diarization](https://huggingface.co/handy-computer/Nemotron-3-Diarization-gguf),
by NVIDIA, hears who speaks when, short replies included.
[WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) gives each
speaker a voice, so that a [known one](#speaker-names) goes by name. If they cannot be
downloaded, the note comes without speakers and says how to run it again; the second run
takes the words from the first.

An hour of a call takes about half a minute on a laptop graphics card, which is used through
Vulkan, and about three minutes on the CPU. The CPU does it when the card is
[held back by heat](#transcription-is-suddenly-very-slow-and-the-gpu-is-not-even-hot), has
under 300 MiB free, fails, or shares the CPU's memory; the output says which one ran.

The other side can reach your microphone from the loudspeakers. Such a copy is told by its sound
and left out of the note, and the output says how many words went. What two people said in the same
words stays with both. Your own voice, when it comes back from somebody's loudspeakers, stands in
the note twice, and so does a colleague who is in the same call beside you. Headphones keep the two
sides apart.

### More than eight people on one side

When Nemotron finds eight speakers, the most it can, the output says so. For more people
there is [pyannote](https://github.com/pyannote/pyannote-audio). It takes a package with
PyTorch, about 5 GB, an account, a token, and about fifteen times as long:

1. Install `tapeback-diarize` (AUR, `.deb`) or `tapeback[diarize]` (pip, uv).
2. Create an account at [huggingface.co](https://huggingface.co).
3. Accept the license at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   and at [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
4. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
5. Add to `~/.config/tapeback/.env`:

```bash
TAPEBACK_DIARIZE_ENGINE=pyannote
TAPEBACK_HF_TOKEN=hf_your_token_here
```

pyannote's own statistics, which would tell its authors the length of every recording, are
turned off. To send them, set `PYANNOTE_METRICS_ENABLED=true` in the environment.

Voices learned with either engine are known to the other. If you installed
`tapeback-diarize` when it was the only way to tell speakers apart, you can remove it:
`yay -R tapeback-diarize`, or `sudo dpkg -r tapeback-diarize`.

### Room speakers

For an in-person or hybrid meeting, run `tapeback start --diarize-mic`.
Reprocess a stereo WAV with `tapeback process meeting.wav --diarize-mic`.
Set `TAPEBACK_DIARIZE_MIC=true` to use it by default, including from the tray. You can
also set it when running `tapeback stop`; an opt-in at start carries over to stop.

The mic is `Room 1`, `Room 2` and so on instead of `You`. Speech without a matching
voice is just `Room`. The system audio keeps its own labels. It is off by default: with one
person at the microphone, "You" says more than "Room 1". It needs a transcription model
that supports local diarization. `--no-diarize` turns both passes off. A mono recording or live note works as before.

The summary keeps room labels separate from names. An unidentified room speaker can
leave a task under "Unknown". Explicit mask terms still apply to the note and its labels.

### Speaker names

With the default microphone mode, set `TAPEBACK_YOUR_NAME` to use your own name
instead of "You" in the note and summary.

On a one-on-one call, say who you are talking to:

```bash
tapeback start --with Anna
tapeback process call.wav --with "Anna Smith"   # a stereo recording; quote a full name
```

The other side is Anna in the note. The name is not used, and the processing output says why,
when:

- diarization hears a second voice there, or is not sure there is only one: tapeback cannot tell
  whose the name is. They stay "Speaker 1" and "Speaker 2", and
  `tapeback voices learn <note> "Speaker 1=Anna"` names them;
- the voice is one tapeback knows by another name, or likely is, or is nothing like the Anna it
  knows;
- a cloud model labels speakers itself: its labels start anew in every upload, and whose they are
  cannot be told;
- no line of the note is theirs: they said nothing, or a word inside somebody else's phrase.

Somebody who says less than a twentieth of what is said there goes unnoticed, a voice you know
too, and without diarization everybody does: their words are Anna's. No voice is learned from the
option: `tapeback voices learn <note>` does that, with nothing to rename. When it hears two people in
Anna's lines, it learns neither voice as hers, and says how to have them told apart.

A remote speaker whose voice tapeback knows goes by name. Voice profiles live in
`~/.local/share/tapeback/voices/profiles.json`, readable by you alone: each holds a
person's name and samples of their voice from past calls, as numbers a voice can be
compared by. A speaker whose voice reaches cosine 0.8 to one of a person's samples, and is clearly
closer to that person than to anyone else, takes their name; anyone else stays
"Speaker N", counted among the speakers without a name, or takes the one given with
`--with`. So does somebody known by your own name: the two of you would be one person in the note,
and the output says how to give them another. Two speakers can take one name: the diarizer can hear
one person as two. The processing output lists each speaker's similarity, without names, so the run
record stays shareable.

To make a profile, name the speakers of a note:

```bash
tapeback voices learn ~/tapeback/meetings/2026-11-26_20-00-00.md "Speaker 2=Anna" "Speaker 3=Boris"
```

The note says Anna and Boris from then on, and their voices are kept. You can also rename
remote speakers in the note yourself and give the note alone. Do not use renamed room
speakers for learning: it uses the system audio. Known voices gain a sample, which helps
when someone's microphone changes. The system audio is diarized again, and a voice takes 15
seconds of the person's own speech with nobody talking over it, replies under two seconds not
counted.

The same command puts a name right, and what was kept of the voice goes along:

```bash
tapeback voices learn <note> "Ana=Anna"                 # a slip
tapeback voices learn <note> "Anna=Boris" "Boris=Anna"  # the two were mixed up
tapeback voices learn <note> "Anna=Anna Smith"          # somebody you know goes by another name
```

A voice is not learned under a name when it is nothing like the one known by it, or is known by
another: `"Speaker 1=Boris"` does not make Anna's voice Boris's, and the output says how to go on.
Two people of one name need two names: when Anna is in the note already, nobody else there becomes
Anna. Ann and ann are one name, and `"ann=Ann"` says how to write it. In a summary the names are
replaced too, in the form you typed them: after a name has changed for another,
`tapeback summarize <note>` writes it anew.

`tapeback voices list` shows who is known, and `tapeback voices forget Anna` deletes a voice.

Only the system-audio pass of the stereo pipeline matches names. Room and mono speakers,
a remote STT model's own speakers and live notes do not match profiles. A voice profile
is biometric data: keep profiles of people who agreed to it, as data-protection law may
require (GDPR art. 9).

## LLM summarization

After transcription, tapeback can add a brief summary, action items, and key
decisions using an LLM. They are written in the meeting's language, which GigaAM and Whisper
tell. Parakeet does not: with it, name the language in `TAPEBACK_LANGUAGE`, or a small local
model may answer in English. `TAPEBACK_LLM_PROVIDER` picks the LLM: a cloud provider, `local` for
[a model on this machine](#local-summaries), or `openai_compatible` for
[any OpenAI-compatible API](#any-openai-compatible-api).

A cloud provider needs its key. Set it in `~/.config/tapeback/.env`:

```bash
TAPEBACK_LLM_PROVIDER=gemini
TAPEBACK_LLM_API_KEY=...
```

Or export the provider's own variable from the table below in your shell: tapeback
reads those from the environment, not from the file. `tapeback status` shows
whether a key is set, never the key.

| Provider | Env var | Default model |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | claude-sonnet-5-5 |
| `openai` | `OPENAI_API_KEY` | gpt-6-luna |
| `groq` | `GROQ_API_KEY` | openai/gpt-oss-120b |
| `gemini` | `GEMINI_API_KEY` | gemini-3.8-flash |
| `openrouter` | `OPENROUTER_API_KEY` | nvidia/nemotron-3-super-120b-a12b:free |
| `deepseek` | `DEEPSEEK_API_KEY` | deepseek-flash |
| `qwen` | `DASHSCOPE_API_KEY` | qwen-plus |
| `local` | *(no key)* | Qwen3.5-4B, [on this machine](#local-summaries) |
| `openai_compatible` | `TAPEBACK_LLM_API_KEY` | *(none: set `TAPEBACK_LLM_MODEL`)* |

If the primary provider fails, tapeback automatically tries the next available
provider (any provider whose variable is set in the environment). `local` and
`openai_compatible` stay out of it: they never fall back, and nothing falls back to them.

The `openrouter` default is a free model. Free models may keep or train on what they
receive, and a meeting is personal data: check the model's data policy first, or set
`TAPEBACK_LLM_MODEL` to a paid one.

### Summary templates

Templates guide the brief. The note keeps the same sections and still lists only
actual commitments and agreed decisions.

| Template | Focus |
|---|---|
| `default` | The usual summary |
| `standup` | Completed work, planned work, and blockers |
| `customer-sync` | Customer needs, open questions, and next steps |
| `project-update` | Progress, upcoming milestones, and risks |

```bash
tapeback summarize notes.md --template standup
tapeback summarize notes.md --template-file ~/notes/recap.md
```

Set `TAPEBACK_SUMMARY_TEMPLATE` for automatic and manual summaries. To use your
own instructions by default, set it to `custom` and put the file path in
`TAPEBACK_SUMMARY_TEMPLATE_FILE`. Either CLI option overrides that choice for one
note; use only one at a time.

A custom template is a nonempty UTF-8 `.md` or `.txt` file, up to 8 KiB. Write
what to focus on (e.g. "Prioritize unresolved design decisions"). It is not
copied into the note. The provider receives the instructions with the transcript;
[PII masking](#pii-masking) covers both when enabled. Keep secrets out of the
template. Use the local provider to keep both on your machine.

### Local summaries

`TAPEBACK_LLM_PROVIDER=local` writes the summary on this machine, so the transcript
never leaves it. Once transcription and diarization have given the GPU back,
tapeback starts llama.cpp's `llama-server`, and stops it after the answer: the model
holds the VRAM only for the summary. The `tapeback-llm-local` package brings the
server; with pip, put `llama-server` on PATH or name it in
`TAPEBACK_LLM_LOCAL_SERVER`.

```bash
TAPEBACK_LLM_PROVIDER=local
```

The first summary downloads the model, Qwen3.5-4B in 4 bits (2.7 GB), once into the
Hugging Face cache; `TAPEBACK_LLM_LOCAL_MODEL` names another GGUF instead. On a 4 GB
GPU it takes 3.1–3.5 GB, and when it does not fit, tapeback retries once with half
the context. The `.deb` reaches an NVIDIA GPU through the driver's Vulkan support; on
Arch, install `ggml-cuda` or `ggml-vulkan`; without a GPU the model runs on the CPU,
slowly. A thermally clamped card read an hour's prompt at 13–17 tokens/s, so before
the server starts tapeback waits up to ten minutes for the clamp to release
(`TAPEBACK_LLM_LOCAL_CLAMP_WAIT`), then goes ahead anyway, and one answer may take up
to 30 minutes (`TAPEBACK_LLM_LOCAL_TIMEOUT`). A local summary never falls back to a
cloud provider.

### Any OpenAI-compatible API

A provider missing from the table is reached through its OpenAI-compatible API:

```bash
TAPEBACK_LLM_PROVIDER=openai_compatible
TAPEBACK_LLM_BASE_URL=https://api.example.com/v1   # the API's address
TAPEBACK_LLM_MODEL=model-name                      # required: there is no default
TAPEBACK_LLM_API_KEY=...                           # if the API needs one
```

ollama.com's API, for one, is `https://ollama.com/v1`, with a key from
ollama.com/settings/keys and models such as `gpt-oss:120b`; anyapi.ai's is
`https://api.anyapi.ai/v1`, with models named `provider/model`. Their free models
may keep what they receive, as with OpenRouter's above.

The key comes from `TAPEBACK_LLM_API_KEY` only. This provider never falls back to the
ones above, and they never fall back to it. Masking applies as with any provider. An
address with credentials or a query in it is refused, and plain `http` to another
machine works but warns. `TAPEBACK_LLM_TIMEOUT` (600 s) bounds one answer.
`tapeback status` shows the host and port, never the rest of the address.

### PII masking

By default, recording, transcription and diarization stay on your machine.
Summarization is the usual off-machine path: a text request to an LLM provider,
unless it is [local](#local-summaries).
If that bothers you, leave summarization off (`TAPEBACK_SUMMARIZE=false`) or turn
on masking.

**Opt-in remote STT is a second outbound path.** With
`TAPEBACK_STT_BACKEND=openai`, meeting audio is uploaded to OpenAI.
PII masking cannot apply there — it only rewrites text before summarization.
Keep the default (`local`) unless you accept that trade-off.

If you opt into OpenAI without choosing a model, tapeback uses `gpt-transcribe`.
It keeps the microphone and system-audio channels separate. Each block starts at
its upload's time offset, not the time of a particular word. OpenAI does not
return word timings or speaker labels for this model, so local diarization is
skipped. For word timings and [speaker labels](#speaker-diarization), use a
[local model](#speech-models).

OpenAI [plans to retire `whisper-1` and `gpt-4o-transcribe-diarize` on February 26,
2027](https://developers.openai.com/api/docs/deprecations#upcoming-deprecations).
An explicit choice of either still uses that model while OpenAI accepts it.
Remove the model override or set `TAPEBACK_STT_MODEL=gpt-transcribe` for cloud text.
To switch to local timing and diarization instead, set `TAPEBACK_STT_BACKEND=local`
and remove the cloud model override.

```bash
TAPEBACK_MASK_PII=true
```

Emails and phone numbers are then replaced with `[EMAIL_1]` / `[PHONE_1]`
placeholders before the transcript is sent — including on the retry and on every
fallback provider — and the real values are restored in the summary saved to your
vault. The transcript on disk is never masked. The names tapeback itself writes in as
speakers, yours, the one given with `--with` and the
[known voices'](#speaker-names), are masked too, and a name you gave the recording is left out of
the title. A later `tapeback summarize` knows only the names the note holds: if the one given with
`--with` is not in it, run it with `TAPEBACK_OTHER_NAME=Anna`.

**A stop elsewhere keeps to what the start was told.** The tray and another terminal have
settings of their own, so these hold from where the recording started: `--no-summarize`,
masking, a summary or a transcription on your machine, and the address of an OpenAI-compatible
API. What either of the two masks is masked, and a stop set to something nearer, a model on your
machine or no summary, keeps the meeting nearer. The terminal and `tapeback status` say what was
held. Keys are not kept with a recording: which company writes the summary is up to the stop, and
if your own API needs a key, run `tapeback summarize` where it is set.

A note may name the command that makes it again. That one is run in the vault, where this terminal's
variables and this folder's `.env` do not count. If masking, its words, or a model or an API of your
own are set here alone, the command has `--no-summarize`, and `tapeback summarize`, run here, writes
the summary.

**Add the names yourself.** The transcript has what people say, and what people say
aloud in meetings is names, not email addresses — so on a typical transcript the
two built-in rules match nothing at all. The part that carries is your own list:

```bash
TAPEBACK_MASK_TERMS=Ivan Petrov,Ivan,Acme Corp,Project Gemini
```

Matching is case-insensitive and word-bounded (`Ann` is not masked inside `Anna`),
and the longest term wins, so listing both `Ivan Petrov` and `Ivan` is fine.
Terms that collide with a transcript label (`You`, `Other`, `Speaker 1`) are
refused with a warning — masking those would break speaker attribution and protect
nothing.

**Matching is literal.** A term is masked in exactly the forms you list. In an
inflected language every form needs its own entry (`Ivan, Ivana, Ivanu`) — tapeback
does not guess them, because guessing would silently rewrite unrelated words.
`TAPEBACK_MASK_PII=true` is a floor, not a guarantee that the provider sees nothing
personal.

**Check it before you trust it.** `--show-masked` prints what would be sent to the
provider: the transcript and, with a custom template, its instructions in a
separate block. It needs no API key and sends nothing. It reports an error if the
custom file can't be read.

```bash
tapeback summarize notes.md --show-masked
# stderr: Masked: EMAIL 1, TERM 4
# stdout: the transcript, followed by custom instructions if selected
```

The tally counts distinct values, not occurrences. The payload goes to stdout and
the tally to stderr, so `--show-masked > sent.txt` gives you something to diff.

## CLI reference

```
tapeback start [NAME] [--with N]   Start recording (Ctrl+C to stop)
tapeback stop                      Stop recording from another terminal
tapeback tray                      System tray icon
tapeback process <FILE> [--name N] Transcribe an existing audio file; --with N as above
tapeback process <DIRECTORY>       Make the note of a recording that got none
tapeback summarize <FILE>          Add or replace the LLM summary; see --template and --template-file.
                                   One you have changed, a task ticked in it, stays below the new one
tapeback status                    Show recording status, recordings without a note, settings and which keys are set
tapeback setup                     Pick the speech model, turn diarization and the summary on or off
tapeback voices learn <NOTE> [L=N] Learn the voices of the people a note names
tapeback voices list               The people tapeback knows by voice
tapeback voices forget <NAME>      Delete a person's voice profile
```

```bash
tapeback start "weekly standup"    # the note is weekly-standup.md
tapeback start --no-live           # one-shot override: skip live transcription even if TAPEBACK_LIVE=true
tapeback start --no-diarize        # skip local speaker identification
tapeback start --diarize-mic       # tell room speakers apart after recording
tapeback start --with Anna         # name the other person of a one-on-one call
tapeback start --no-summarize      # skip LLM summary
tapeback process meeting.mp3 --name "weekly-standup"
tapeback process meeting.wav --diarize-mic   # for a stereo recording
tapeback process call.wav --with Anna        # the same
tapeback process meeting.wav --model large-v3-turbo   # another speech model, for this run alone
tapeback summarize notes.md --provider anthropic --model claude-opus-5-5
tapeback summarize notes.md --provider local   # a model on this machine, no key
tapeback summarize notes.md --show-masked   # preview what would be sent, send nothing
tapeback setup                     # in a terminal, asks; then says where each setting comes from
tapeback setup --no-diarize --summarize     # writes ~/.config/tapeback/.env, other lines kept
tapeback setup --model parakeet-ultra       # the speech model, downloaded at once
tapeback voices learn meetings/2026-11-26_20-00-00.md "Speaker 2=Anna" "Speaker 3=Boris"
```

## Output format

The note holds one transcript. The mic is **You**; the other side is **Speaker 1**, **Speaker 2** and so on when diarized, **Other** when not, or [a name](#speaker-names).

`stt_model` says which [speech model](#speech-models) made the note, and `summary_hash` lets tapeback tell its own summary from one you have changed, which it does not replace. Older notes have neither: there a summary in tapeback's form is replaced. Words Whisper is uncertain of (probability < 0.35) are shown in *italics*; the other models do not say how sure they are.

```markdown
---
date: 2026-03-23
time: "14:30"
duration: "01:23:45"
language: en
stt_model: large-v3-turbo
audio: "[[attachments/audio/2026-03-23_14-30-00.wav]]"
tags:
  - meeting
  - transcript
summary_hash: "1f3a9c2e"
---

## Summary

Brief overview of the meeting.

### Action Items

- [ ] **You:** Send the report by Friday
- [ ] **Speaker 1:** Review the PR

### Key Decisions

- Use PostgreSQL instead of MongoDB

---
# Meeting 2026-03-23 14:30

**Duration:** 1h 23m 45s | **Language:** en

---

[00:00:01] **You:** Hello, let's start with the *backend* changes.

[00:01:23] **Speaker 1:** Sure, I have the slides ready.

[00:02:45] **Speaker 1:** Can we move on to the frontend?
```

<a name="configuration"></a>
<details>
<summary><h2>Configuration reference</h2></summary>

All settings via environment variables (prefix `TAPEBACK_`) or
`~/.config/tapeback/.env` file. A `.env` in the directory you run tapeback from is
read too and wins over the user file; the environment wins over both. `tapeback setup`
says which of them the speech model and its two switches come from. Keys tapeback does not know are ignored
without a warning, so a misspelled `TAPEBACK_` name silently does nothing. A path
setting may start with `~`, your home directory.

### Core

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_VAULT_PATH` | `~/tapeback` | Path to output directory (Obsidian vault) |
| `TAPEBACK_MEETINGS_DIR` | `meetings` | Subdirectory for meeting notes |
| `TAPEBACK_ATTACHMENTS_DIR` | `attachments/audio` | Subdirectory for audio files |
| `TAPEBACK_YOUR_NAME` | `You` | Your label in notes and summaries ([speaker names](#speaker-names)) |
| `TAPEBACK_OTHER_NAME` | *(empty)* | The other person of a one-on-one call, for a script that starts tapeback; by hand, use `--with` |

### Transcription

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_STT_BACKEND` | `local` | `local` (a [speech model](#speech-models) on this machine) or a remote backend id. Today: `openai` (OpenAI Audio Transcriptions API). Remote STT requires `tapeback[stt]` (or `tapeback[llm]`, which also installs the openai SDK) and `TAPEBACK_STT_API_KEY` (falls back to `OPENAI_API_KEY`, or `TAPEBACK_LLM_API_KEY` with `TAPEBACK_LLM_PROVIDER=openai`); meeting audio then leaves the machine |
| `TAPEBACK_STT_MODEL` | *(by the language)* | Model for the active STT backend. **Local**: `gigaam-v4`, `parakeet-ultra`, one of Whisper's sizes (`large-v3-turbo`, `large-v3`, `medium`, `small`, `base`, `tiny`…), or a Whisper of your own in CTranslate2's format: a folder with a `model.bin`, or a Hugging Face repository such as `Systran/faster-whisper-large-v3`. Without it `TAPEBACK_LANGUAGE` decides: `gigaam-v4` for `auto`, `ru` and `en`, `parakeet-ultra` for the languages it knows, `large-v3-turbo` for the rest ([which one to take](#speech-models)). **OpenAI** default `gpt-transcribe` (text and upload offsets, no diarization; target up to 600 s per upload, capped at 1500 s). Explicit legacy choices until OpenAI retires them: `whisper-1` (phrase timings and local diarization) and `gpt-4o-transcribe-diarize` (remote speaker labels, which may change between chunks). Deprecated local-only alias: `TAPEBACK_WHISPER_MODEL` |
| `TAPEBACK_STT_API_KEY` | *(empty)* | API key for remote STT. Falls back to `OPENAI_API_KEY` then the LLM OpenAI key |
| `TAPEBACK_STT_CONCURRENCY` | `4` | Max parallel uploads when a long recording is sliced (not used for the diarize model, which uploads slices sequentially) |
| `TAPEBACK_STT_TIMEOUT` | `900` | Read/write timeout (seconds) for each remote STT HTTP request. Connect timeout is fixed at 10s. Needs to be long enough for diarize slices (~10 min of audio often needs several minutes of server time). App-level retries are separate from the OpenAI SDK (SDK retries are disabled). |
| `TAPEBACK_STT_MAX_RETRIES` | `5` | App-level retries per chunk after a timeout, connection error, or HTTP 408/429/5xx/529 |
| `TAPEBACK_STT_RETRY_BASE_DELAY` | `5` | Exponential backoff base between remote STT retries (capped at 60s) |
| `TAPEBACK_STT_HEARTBEAT_SECONDS` | `15` | While an upload is in flight, emit a status line this often so a long API wait does not look hung |
| `TAPEBACK_STT_FFMPEG_TIMEOUT` | `120` | Wall-clock timeout for ffmpeg encode/slice used to prepare remote uploads |
| `TAPEBACK_LANGUAGE` | `auto` | The language of your calls: a code such as `ru`, `en` or `de`, or `auto`. It picks the model when `TAPEBACK_STT_MODEL` is not set; a model that was set and does not know the language is refused. With `auto`, GigaAM tells Russian from English, Whisper finds the language itself, and with Parakeet the note says `unknown` |
| `TAPEBACK_DEVICE` | `cuda` | `cuda`, `gpu`, `vulkan` and `auto` all mean the graphics card when it can be used: GigaAM, Parakeet and the diarizer reach it through Vulkan, Whisper through CUDA. `cpu` leaves it alone. Local backend only |
| `TAPEBACK_GPU_TELEMETRY` | `true` | Sample GPU clocks/temperature during transcription and diarization and print a one-line summary per stage. Observation only — tapeback never changes clock or power caps. No-op without `nvidia-smi` or on `cpu` |
| `TAPEBACK_RESUME_CACHE` | `true` | Reuse a channel already transcribed from the same audio with the same output-affecting settings, so an interrupted run does not redo finished work. Changing the model, glossary, language or any decoding setting invalidates it |
| `TAPEBACK_RESUME_CACHE_DIR` | *(XDG)* | Where reusable channel results go. Default `~/.local/share/tapeback/resume` |
| `TAPEBACK_ISOLATE_TRANSCRIPTION` | `true` | Whisper: run it in a child process (the other models always do). A CUDA out-of-memory permanently leaks VRAM inside the process it happens in — a child can simply exit and the kernel reclaims it. Costs one process start and model load per run; set `false` to transcribe in-process |
| `TAPEBACK_MIN_FREE_VRAM_MIB` | `1200` | Whisper: transcribe on the CPU rather than attempting a CUDA load below this much free VRAM. The smallest measured configuration needs ~1115 MiB. The others have floors of their own: GigaAM 400 MiB, Parakeet 1000, diarization 300, and 1500 with pyannote |
| `TAPEBACK_THERMAL_CLAMP_CHECK` | `true` | Look for a GPU thermal clamp before each transcription stage and before diarization, and let a local summary wait for it to release (`TAPEBACK_LLM_LOCAL_CLAMP_WAIT`). One `nvidia-smi` query, retaken per stage — which is what lets a run return to the GPU once the card recovers. See "Transcription is suddenly very slow" below |
| `TAPEBACK_THERMAL_CLAMP_WAIT` | `0` | Seconds to wait for the clamp to release before giving up on the GPU for this stage. Default is not to wait: the clamp clears on *system* idle and the shortest release measured was 451 s, so any tolerable wait rarely succeeds while the CPU would already be transcribing. Raise it only if the machine will genuinely be idle |
| `TAPEBACK_THERMAL_CLAMP_CPU_FALLBACK` | `true` | Transcribe and diarize on CPU when the clamp has not released. A clamped GPU measured ~8× slower than the CPU for transcription, so falling back is the fast path, not a degradation |
| `TAPEBACK_STAGE_PAUSE_SECONDS` | `0` | Idle gap after each transcription stage, to shed heat instead of driving the chassis into a clamp. Try `60` on a laptop that clamps during long recordings |
| `TAPEBACK_RUN_LOG` | `true` | Write one JSON record per run (settings used, every status line, outcome) so a failed or interrupted run can be diagnosed afterwards. Never contains credentials |
| `TAPEBACK_RUN_LOG_DIR` | *(XDG)* | Where run records go. Default `~/.local/share/tapeback/runs` (honours `XDG_DATA_HOME`). Oldest records are pruned past 200 |
| `TAPEBACK_PAUSE_THRESHOLD` | `1.0` | Seconds of silence after which the same person's next words start a new line of the note. With GigaAM and Parakeet it is at least 2, with Whisper at least 1; Whisper's phrases from the microphone are cut at such pauses too |
| `TAPEBACK_GATE_MIC_SILENCE` | `true` | Silence the microphone before transcription where the other side is much louder, so that it is not heard through your loudspeakers. For Whisper also where the microphone is quiet: it makes words up over silence. Dual-channel pipeline only |

How Whisper decodes. GigaAM and Parakeet take none of these, and the output says so when one is set:

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_COMPUTE_TYPE` | `auto` | `auto`, `int8_float16`, `float16`, `int8`, or `float32`. `auto` → `int8_float16` on CUDA, `int8` on CPU. **`int8_float16` is both faster and smaller than `float16`** — measured on a GTX 1650 Ti with large-v3-turbo: 14.16× vs 3.90× real time, 1115 MiB vs 2139 MiB, with no quality cost. ctranslate2 falls back on its own if your GPU lacks the type |
| `TAPEBACK_BEAM_SIZE` | `4` | Whisper beam search width (lower = faster, slightly less accurate) |
| `TAPEBACK_TEMPERATURE` | `[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]` | Temperature fallback ladder. The high steps break Whisper out of hallucination loops on noisy audio — don't shorten unless your input is clean (shortening can cause repeat loops: slower *and* worse) |
| `TAPEBACK_BATCH_SIZE` | `0` | Batched inference (faster-whisper `BatchedInferencePipeline`) — processes VAD segments in parallel, several× faster on GPU. `0` = off; try `8`. On small GPUs (≤4 GB) it may OOM even at `4` — use `2`, pair with `TAPEBACK_COMPUTE_TYPE=int8`, or keep `0`. OOM falls back to CPU automatically. **Batching silently ignores `no_speech_threshold`, `condition_on_previous_text` and all but the first `temperature` value** — tapeback warns which ones when you enable it |
| `TAPEBACK_CHUNK_LENGTH` | `30` | Seconds of audio consumed per decode window. **Do not lower this to fight hallucinations.** Whisper's encoder is fixed at 30 s and every window is zero-padded back to it, so a smaller value does not make a pass cheaper — it only needs more of them. Measured on a 145 s file: `2` → 390.6 s, `7` → 116.8 s, `30` → 41.4 s |
| `TAPEBACK_NO_SPEECH_THRESHOLD` | `0.4` | Whisper silence-rejection threshold (lower = more aggressive; suppresses training-data hallucinations on pauses) |
| `TAPEBACK_LANGUAGE_DETECTION_SEGMENTS` | `1` | Segments probed before deciding the language; raise (e.g. `4`) if a channel that starts silent gets the wrong language |
| `TAPEBACK_MULTILINGUAL` | `false` | Per-segment language detection for mixed-language recordings (code-switching). Less stable than a fixed `TAPEBACK_LANGUAGE` |
| `TAPEBACK_HALLUCINATION_SILENCE_THRESHOLD` | *(off)* | Seconds; skip silent gaps when a hallucination is detected. ⚠ Triggers per-segment re-processing — can be **much slower** on pause-heavy channels (e.g. the mic). Leave off unless it measurably helps your audio |
| `TAPEBACK_HOTWORDS` | *(project glossary)* | Comma-separated terms decoding is biased towards — see [`src/tapeback/glossary.py`](src/tapeback/glossary.py). Whisper mangles English terms embedded in Russian speech ("tapeback" → "ты пупа ты бэк"); with the glossary it comes back as "tapeback". Replace with your own domain vocabulary; empty disables the bias. **Keep it under ~223 tokens (~670 characters)** — faster-whisper silently truncates beyond that, so extra terms stop working with no warning |
| `TAPEBACK_VAD_FILTER` | `true` | Silero voice-activity detection before decoding. Load-bearing: it is a large part of why Whisper stopped hallucinating on silence. Turning it off is not a speed optimisation |
| `TAPEBACK_CONDITION_ON_PREVIOUS_TEXT` | `false` | Feed the previous window's output back as a prompt. Whisper's own default is `true`; off here because it makes repeat loops much stickier |

### Live transcription

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_LIVE` | `false` | Enable live transcription during recording (opt-in; competes with the post-recording pipeline for GPU memory on small cards) |
| `TAPEBACK_LIVE_INTERVAL` | `60` | Seconds between transcription cycles |
| `TAPEBACK_LIVE_OVERLAP` | `2.0` | Seconds of overlap between chunks |
| `TAPEBACK_LIVE_MIN_CHUNK` | `5.0` | Minimum new audio (seconds) to trigger transcription |

### Audio

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_MONITOR_SOURCE` | `auto` | PulseAudio monitor source name |
| `TAPEBACK_MONITOR_SILENCE_CHECK_SECONDS` | `20` | Seconds of digital silence on the monitor after which `tapeback start` looks for an app playing to another output, and names it with the command that moves it ([the other side is missing](#the-other-side-is-missing-from-the-note)). `0` = off |
| `TAPEBACK_MONITOR_SILENCE_WARN_SECONDS` | `120` | Seconds of digital silence after which `tapeback start` warns even with no such app. `0` = off |
| `TAPEBACK_MIC_SOURCE` | `auto` | PulseAudio mic source name |
| `TAPEBACK_SAMPLE_RATE` | `48000` | Recording sample rate |
| `TAPEBACK_SESSIONS_DIR` | *(XDG)* | Where recordings in progress live, about 1.6 GB per hour until processed. Default `~/.local/state/tapeback/sessions`. Must be private to you (mode `0700`); tapeback refuses one other users can reach. A session that failed to process stays here, so it can be recovered |
| `TAPEBACK_TIMEZONE` | *(system)* | Time zone for naming a recording, and so for the note's file name, date and time. An IANA name such as `Europe/Madrid`, or `UTC`. Unset: the machine's own zone |

### Speaker diarization

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_DIARIZE` | `true` | Enable local speaker diarization |
| `TAPEBACK_DIARIZE_MIC` | `false` | Also separate [room speakers](#room-speakers) on the mic |
| `TAPEBACK_DIARIZE_ENGINE` | `nemotron` | `nemotron` comes with tapeback and tells up to eight people on one side apart; `pyannote` is for [more](#more-than-eight-people-on-one-side), with its own package and token |
| `TAPEBACK_HF_TOKEN` | *(empty)* | pyannote only: the Hugging Face token ([setup](#more-than-eight-people-on-one-side)) |
| `TAPEBACK_MAX_SPEAKERS` | *(auto)* | pyannote only: the most speakers it may find |
| `TAPEBACK_CLUSTERING_THRESHOLD` | *(pyannote default)* | pyannote only: its speaker-clustering threshold. Lower splits speakers more readily, higher merges them |

### LLM summarization

| Variable | Default | Description |
|---|---|---|
| `TAPEBACK_SUMMARIZE` | `true` | Enable LLM summarization |
| `TAPEBACK_SUMMARY_TEMPLATE` | `default` | Default [summary template](#summary-templates) for automatic and manual summaries |
| `TAPEBACK_SUMMARY_TEMPLATE_FILE` | *(empty)* | Path to the text instructions when the summary template is `custom` |
| `TAPEBACK_MASK_PII` | `false` | Mask emails and phone numbers before sending ([details](#pii-masking)) |
| `TAPEBACK_MASK_TERMS` | *(empty)* | Comma-separated names/terms to mask too (needs `MASK_PII`) |
| `TAPEBACK_LLM_PROVIDER` | `anthropic` | Primary provider ([list](#llm-summarization)), `local` for [a model on this machine](#local-summaries), or `openai_compatible` for [any OpenAI-compatible API](#any-openai-compatible-api) |
| `TAPEBACK_LLM_API_KEY` | *(empty)* | API key (or use provider-specific env var) |
| `TAPEBACK_LLM_MODEL` | *(provider default)* | Override model name; required for `openai_compatible`; `local` takes `TAPEBACK_LLM_LOCAL_MODEL` |
| `TAPEBACK_LLM_BASE_URL` | *(empty)* | `openai_compatible` only: the API's address |
| `TAPEBACK_LLM_TIMEOUT` | `600` | Seconds to wait for one answer from a cloud provider or an OpenAI-compatible API |
| `TAPEBACK_LLM_LOCAL_SERVER` | `llama-server` | `local` only: the server to start, a name on PATH or a path |
| `TAPEBACK_LLM_LOCAL_MODEL` | *(Qwen3.5-4B, pinned)* | `local` only: a GGUF file instead of the default model |
| `TAPEBACK_LLM_LOCAL_CONTEXT` | `16384` | `local` only: the context in tokens. An hour of Russian conversation is about 12k; a longer one needs more, and more VRAM |
| `TAPEBACK_LLM_LOCAL_CLAMP_WAIT` | `600` | `local` only: seconds to wait for a GPU thermal clamp to release before the server starts |
| `TAPEBACK_LLM_LOCAL_TIMEOUT` | `1800` | `local` only: seconds to wait for one answer |

</details>

## Troubleshooting

### Reading the processing output

Processing reports what it is doing, how long each stage took, and where each model
actually ran. Nine minutes of a call on a 4 GB laptop GPU:

```
Stage 'load channels' took 0.2s
Splitting channels...
Stage 'split' took 28.5s
Stage 'gate mic' took 0.4s
Transcribing (this may take a few minutes)...
Stage 'load model' took 0.0s
Speech model: GigaAM v4, for Russian and English
Transcription: GigaAM v4 on vulkan
  transcribe monitor: 47% (4:18 / 9:04)
Stage 'transcribe monitor' took 17.2s
Transcription: GigaAM v4 on vulkan
  transcribe mic: 92% (8:20 / 9:04)
Stage 'transcribe mic' took 11.5s
GPU: sm 1548 MHz avg / 300 min, max 58°C, 1158 MiB peak, throttled 33% of 6 samples
Diarizing speakers...
Diarization: Nemotron-3-Diarization on vulkan
GPU: sm 1148 MHz avg / 360 min, max 58°C, 823 MiB peak, throttled 0% of 2 samples
Voice profiles: SPEAKER_00 0.95 known, SPEAKER_01 0.90 known
Stage 'diarize' took 6.7s
Summarizing...
Summary added.
Stage 'summarize' took 34.4s
```

The monitor channel is transcribed first, so that the language Whisper finds in it can be reused
for the microphone, which is mostly silence while you are listening and guesses badly on its own.

Lines worth watching:

- **`Speech model: …`** — which [model](#speech-models) transcribes, and the languages it knows.
- **`Transcription: <model> on <device>`** and **`Diarization: <model> on <device>`** — where
  each runs: `vulkan` is the graphics card, and `cpu` follows a clamp, too little VRAM or a card
  Vulkan does not find, with the reason beside it.
- **`Whisper: <model> on <device>/<compute type>`** — the same for Whisper. If it says
  `cpu/int8` when you expect `cuda`, look just above it for the reason: a thermal clamp, too
  little free VRAM, or the CUDA 13 library problem below. With batching enabled the line also
  shows `batch_size=N`.
- **`transcribe monitor: NN%`** — progress through the audio, printed every 10 seconds.
  If the percentage stops advancing with Whisper, it is stuck in a repeat loop on that channel
  rather than working.
- **`GPU thermally clamped, waiting for it to release`** — a local summary waiting up to
  `TAPEBACK_LLM_LOCAL_CLAMP_WAIT` for a cool card before its server starts.
- **`GPU: sm … throttled NN%`** — a high throttled share together with a low minimum
  clock means the card was held back by heat or its power limit, not by the model. This
  line is a report of what already happened; the *decision* is made before each stage, and
  a card found clamped is skipped in favour of the CPU. Disable the reporting with
  `TAPEBACK_GPU_TELEMETRY=false`.

### A local summary fails

- **`llama-server not found`**: install `tapeback-llm-local`, put llama.cpp's server on
  PATH, or name it in `TAPEBACK_LLM_LOCAL_SERVER`.
- **`does not fit in VRAM`**: tapeback retried once with half the context and says how
  much VRAM was free. Usually another program holds the card.
- **`exited ... while loading`** or **`did not load the model`**: the server's own log is
  `~/.local/state/tapeback/llama-server/log`, overwritten at every start.
- **`Request timed out`**: a clamped card reads a long prompt slowly. Raise
  `TAPEBACK_LLM_LOCAL_TIMEOUT`, or summarize later, on a cool card:
  `tapeback summarize <note> --provider local`.

### A run failed or you interrupted it — what happened?

Every run writes a JSON record to `~/.local/share/tapeback/runs/`:

```bash
ls -t ~/.local/share/tapeback/runs/ | head
jq '{outcome, error, config: .config.chunk_length}' ~/.local/share/tapeback/runs/<file>.json
```

It holds the settings the run actually used, every status line it printed, and how it
ended (`completed` / `aborted` / `failed`, with the error for the last one). Useful when
a transcript looks wrong and you need to know which configuration produced it, or when a
run died and the terminal is long gone. Credentials are never recorded — the stored
settings are an explicit allow-list. Disable with `TAPEBACK_RUN_LOG=false`.

**Ctrl+C again, while the note is being made, ends the work now, with what is ready.** If some words
have been heard, the note has them, and names the command that hears the rest; the speakers and the
summary are not waited for. Before the first word there is no note, and the recording is kept. A
second press within two seconds is the same press as the first.

A recording that got no note stays in `~/.local/state/tapeback/sessions/<name>/`, and the line
about it ends with the command that makes one:

```bash
tapeback process ~/.local/state/tapeback/sessions/<name>
```

If the terminal is gone, `tapeback status` names the command too; the next `tapeback start` says that
there is one. Run it in any terminal. The recording keeps what its start was told, `--with`,
`--no-summarize` and masking among them, so nothing has to be repeated. A language, a speech model or a
vault set for the start's terminal or folder alone holds too, unless this one sets another; your settings
file is read anew, so what you have mended there counts. The directory goes once the note is there, unless
there is something in it that tapeback has not put there.

One that lies anywhere else, moved by you or sent by somebody, is left as it is. Of what its start was
told only the names and what was refused or masked hold there: the vault, the programs, the models' files
and the address of an API are yours. Where its summary was to stay nearer than yours would go, none is made.
Inside such a folder the command is refused while there is a `.env` in it, which would count as yours.

A recording of the same name meanwhile records into `<name>_1/` beside it. Next to the sound lie
`monitor.log` and `mic.log`: what each `parecord` said while it recorded, a missing or busy device for
one. A restarted recorder logs to `mic.1.log`, `mic.2.log`…
If FFmpeg fails to merge the channels, the terminal and run record include its first
error line when available, rather than just the exit code.

### A recorder stopped or got no sound

Each channel is recorded by its own `parecord`. One that exits mid-meeting (the sound
server restarted, the process was killed) is restarted after 1 s, then 2, 4… up to 30 s
while restarts keep failing, and the terminal says so:

```
Warning: the microphone recorder stopped at 10:12:05 (Stream error: Connection terminated). Restarting it.
The microphone is being recorded again from 10:12:08.
```

The sound server can also give a running recorder nothing at all, not even silence. After
10 s of that the terminal says so and names what may help. The recorder goes on running:
another one would hear no more.

```
Warning: the microphone is not being recorded: no sound has come to its recorder since 10:12:05.
  Restarting the sound server may help: systemctl --user restart pulseaudio
  (every app loses sound for a moment; the recording goes on by itself)
The microphone is being recorded again from 10:12:41.
```

A restarted recorder writes a new file next to the first (`mic.1.wav`). The note places
what every recorder heard where it was said, fills the stretch nothing recorded with
silence, and says so above the transcript:

```
> [!warning] The microphone was not recorded from 00:12:05 to 00:12:08: its recorder stopped and was restarted.
> [!warning] The microphone was not recorded from 00:12:05 to 00:12:41: no sound reached its recorder.
```

Only a stop ends a recording: Ctrl+C, `tapeback stop` or the tray. When both recorders
stop at once, both are restarted. The tray shows `the microphone is not being recorded`
in its tooltip; a tray that finds a recording another process started leaves its
recorders to that process, and quitting it does not end a recording whose process runs.

### Transcription is suddenly very slow, and the GPU is not even hot

On laptops where the CPU and GPU share one heatsink, the embedded controller responds to
a hot *system* by starving the GPU. Measured on a GTX 1650 Ti Mobile during a long batch:

```
enforced.power.limit  5 W        (factory default: 50 W)
clocks.sm             300 MHz    (maximum: 2100 MHz)
GPU temperature       74 °C      (its own target is 87 °C — the GPU is fine)
CPU package           93 °C      (this is what the controller is reacting to)
```

The GPU is not overheating; it is being cut to a tenth of its power budget to protect a
shared cooler. Three things follow.

**It clears on system idle, not on the GPU cooling down.** Measured: ~450 s of idle after
moderate heating, still latched after 900 s once the chassis was saturated, and still
latched an hour later with the GPU down to 72 °C while a browser kept the CPU busy. If
you are using the machine, it will not release — so waiting for it is not a strategy, and
`TAPEBACK_THERMAL_CLAMP_WAIT` defaults to 0. A local summary is the exception: it is the
last stage, and a clamped card read an hour's prompt ten times slower, so it waits up to
`TAPEBACK_LLM_LOCAL_CLAMP_WAIT` (600 s) before the server starts.

**The CPU is faster in this state** — 2.39× real time against 0.31× on the clamped GPU, with
Whisper.
Diarization on the CPU takes about a twentieth of the recording's length. tapeback checks before each stage, diarization included, and moves to
the CPU, saying so. Disable with `TAPEBACK_THERMAL_CLAMP_CPU_FALLBACK=false`.

**A run that fell back is not stuck there.** The check is retaken for every stage (each
transcription channel runs in a worker process of its own), so a clamp that clears
between channels puts the next one back on the GPU.

You can tell a clamped card from a merely busy one without any load: a healthy GPU
reports only `GpuIdle` when idle, a clamped one still reports a thermal reason.

```bash
nvidia-smi --query-gpu=clocks_event_reasons.active,enforced.power.limit --format=csv,noheader
# 0x0000000000000001, 50.00 W   -> healthy
# 0x0000000000000024,  5.00 W   -> clamped
```

To avoid it rather than react to it, set `TAPEBACK_STAGE_PAUSE_SECONDS=60` so long
recordings shed heat between channels. The larger lever is the CPU, not the GPU — these
machines often ship with a sustained CPU power limit well above the chip's class, and
capping it (or disabling turbo) keeps the whole system out of the clamp. That needs root,
so tapeback does not do it for you.

### Whisper falls back to the CPU on CUDA 13 systems

If the log shows `Warning: CUDA runtime error, falling back to CPU: Library libcublas.so.12 is not found`,
your system has CUDA 13 (e.g. recent Arch) but faster-whisper's ctranslate2 backend is
built against CUDA 12 and can't find `libcublas.so.12` / `libcudnn.so.9`. GigaAM, Parakeet and
diarization still use the GPU, through Vulkan, but Whisper drops to the slow CPU.

Install the CUDA 12 runtime libraries — tapeback preloads them automatically:

```bash
# Arch (AUR) — recommended:
yay -S tapeback-cuda

# Ubuntu/Debian (.deb): install the matching tapeback-cuda_*.deb

# pip / uv install (your own environment):
uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12

# AUR/.deb done manually (bundled venv): for Arch use /opt/tapeback/bin/pip,
# for .deb use /opt/tapeback/venv/bin/pip
sudo /opt/tapeback/bin/pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

They install alongside the CUDA 13 libraries without conflict. No `LD_LIBRARY_PATH`
needed: when `TAPEBACK_DEVICE=cuda` (the default), tapeback finds and preloads them
on startup. If they're not installed, Whisper falls back to the CPU with the message above.

### The other side is missing from the note

tapeback records one output: the default one, or the monitor `TAPEBACK_MONITOR_SOURCE`
names. A meeting app set to play to another output, such as HDMI or a headset, is not
recorded: the monitor stays digitally silent, and the note holds only your side.

`tapeback start` watches for this while it records. Once the monitor has been silent for
20 seconds, it looks for an app playing elsewhere and names it, with the command that
moves it:

```
Warning: the monitor has recorded silence for 20 s, and the other side is not being recorded: tapeback records alsa_output.pci-0000_00_1f.3.analog-stereo, but
  ZOOM VoiceEngine plays to alsa_output.pci-0000_01_00.1.hdmi-stereo. To record it, move it: pactl move-sink-input 57 alsa_output.pci-0000_00_1f.3.analog-stereo
  (or pick that output in the app's audio settings)
```

With no such app it warns after two minutes of silence, since the monitor is silent
before a call starts too. Both waits are in [Audio](#audio). A recording whose system
audio was silent throughout says so at the top of its note, and is not diarized. A
recording started from the tray is not watched yet.

If the other side was recorded quietly, tapeback checks for speech in the finished
stereo recording before throwing those words away. Very quiet speech can still be
missed. Raise the meeting app's output volume if it keeps happening.

### The note is nonsense, or in the wrong language

First see `stt_model:` in the note.

- **`gigaam-v4`** knows Russian and English. For a call in another language set it once,
  `TAPEBACK_LANGUAGE=de`, and make the note again as [Speech models](#speech-models) says.
- **`parakeet-ultra`** knows 25 European languages. For any other take Whisper.

With **Whisper** the note's `language:` can be wrong (e.g. `ja` for an English meeting), or the
**You** channel full of repeats (`Do you hear me? Do you hear me?…`) or foreign script: the mic
channel started with silence while you were listening, and Whisper guessed the language from
that silence and hallucinated. Fixes, in order of reliability:

- **Pin the language** if you know it: `TAPEBACK_LANGUAGE=ru`, with
  `TAPEBACK_STT_MODEL=large-v3-turbo` to stay with Whisper. English terms inside another
  language still transcribe fine.
- **Probe more speech** before deciding: `TAPEBACK_LANGUAGE_DETECTION_SEGMENTS=4`.
- **Mixed-language meetings** (real code-switching): `TAPEBACK_MULTILINGUAL=true`.
- **Suppress silence hallucinations**: `TAPEBACK_HALLUCINATION_SILENCE_THRESHOLD=2.0`.

## Uninstall

```bash
# Arch Linux: tapeback and every package that depends on it
yay -Rc tapeback

# Ubuntu / Debian: the base last, after the extras; a name you never installed is skipped
sudo dpkg -r tapeback-tray tapeback-diarize tapeback-llm-local tapeback-llm tapeback-cuda tapeback

# pip / uv
uv tool uninstall tapeback

# Remove cached ML models: the speech models, the diarizer's and the local summary model (up to 6 GB)
# Skip if you use HuggingFace for other projects
rm -rf ~/.cache/huggingface/
```

`apt remove tapeback` alone would leave the extras installed: apt does not remove
packages installed from files along with the package they depend on.

tapeback's own files stay: settings in `~/.config/tapeback`; run records, voice profiles and the
words of the last hundred calls or so, by which a second run is quick, in `~/.local/share/tapeback`;
and in `~/.local/state/tapeback` the recordings not yet processed.

## Roadmap

- **Multi-language meetings**: detect and handle language switches mid-meeting
- **Windows support**: WASAPI loopback capture

## Support

If you find tapeback useful, consider a small donation:

| USDT (TRC-20) | ADA (Cardano) |
|:-:|:-:|
| <img src="docs/qr-usdt.png" width="180"> | <img src="docs/qr-ada.png" width="180"> |
| `TAECw9FebnoSN2n3H2Fk9Bv5aA8fwpCuBB` | `addr1q9tqg2g8wxpxawsrvea84lms3ampuda0ygzawuxq77sxwr48mxj2vq2rzd4nsmhpdhy6lftp30tz78tetzr29mtvkqmsskrmp7` |

## Links

- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [Deploy](DEPLOY.md)
- [CI/CD](.github/workflows/)

## License

Apache-2.0. See [LICENSE](LICENSE).
