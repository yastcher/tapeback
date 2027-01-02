# ADR-010 — By default only the summary request leaves the machine

**Status:** accepted 2026-08-07, extended 2026-09-16 (`settings.py`: `stt_backend`,
`summarize`, `llm_provider`; `_llm.py`: `provider_chain`) and 2026-12-31 (`_told.py`).

**Context.** Recording, Whisper and pyannote run locally. A cloud summary sends the
transcript out; remote STT (2026-09) uploads the meeting's audio.

**Decision.**
- Local transcription and diarization are the default; remote STT
  (`TAPEBACK_STT_BACKEND=openai`) is opt-in, and README says the audio leaves the
  machine and masking cannot apply to it.
- A cloud summary falls back to the next cloud provider whose key is set, which can
  hand the same transcript to a second company; README says so.
- `TAPEBACK_SUMMARIZE=false` and `TAPEBACK_LLM_PROVIDER=local` keep everything local.
- The choice is made where the recording starts (2026-12-31). The tray and another terminal
  have settings of their own, so the session keeps what the start was told: no summary,
  masking, and everything set about who hears the speech, in which language, and who writes the
  summary, but a key.
  Each of the two is taken whole from the start or from the stop, whichever is nearer: this
  machine, an address on it, an address the person named, a company. Of two addresses as near
  as each other it is the start's. In one and the same place the model answers that was set for the
  start's terminal or folder alone, unless the stop's sets another (2027-01-02). The person's own
  file is read anew: it may have been mended since. Which company is up to the stop too, since the
  keys are its own; a key goes only where the stop's settings would send it (`tests/test_told.py`,
  `tests/regressions/test_where_a_meeting_goes_is_told_at_the_start.py`).
- The command a note gives to make it again is run in the vault, where nothing of the start is known
  (2027-01-02). It makes no summary when one is masked, or kept from a company, by what this terminal
  or this folder's `.env` alone sets: what the user's own file sets holds there as well.
- Of a recording in a folder that is not tapeback's own only what refuses holds, and who was named
  (2027-01-02). Somebody may have sent it, and its `session.json` would name the llama-server to run
  here, the file or the Hub repository of a model, an address and a vault. So the settings taken
  from it are a list of names, each checked as the settings are, and everything else is this
  terminal's. A summary that was to stay nearer than the settings here would send it is not made.
  Inside such a folder the command is refused while it has a `.env`
  (`tests/regressions/test_a_folder_from_elsewhere_names_nothing_here.py`).
- A key may stand in an address too (2027-01-01). Its login and query are struck out of what the
  session keeps, and a summary by an address with either is refused wherever the recording is
  stopped. One in the path is kept, since without it the address is another.

**Why.** A meeting is personal data; sending it anywhere is the user's choice, made
once, knowingly. The fallback exists because a summary that silently fails is worse
for most users than a second provider, and masking (ADR-009) covers that path. A start set to
a company may have chosen nothing, since that is the default: there the stop's choice counts.

**Now (2026-12-28).** A library can have an outbound path of its own: pyannote.audio 4 posts the
length of every recording to otel.pyannote.ai, and tapeback up to 0.12.0 let it. `_pyannote.py`
turns that off before the import, unless the person has set `PYANNOTE_METRICS_ENABLED` themselves
(`tests/regressions/test_pyannote_sends_no_statistics.py`). GigaAM, Parakeet, Whisper and
Nemotron, once their models are downloaded, ask for no host at all: `connect` and `getaddrinfo`
were counted through a whole `tapeback process`, child processes included.

**Consequences.** Each new outbound path asks for a rerun of the security review
(BACKLOG §10). Providers that never join the chain: ADR-011.
