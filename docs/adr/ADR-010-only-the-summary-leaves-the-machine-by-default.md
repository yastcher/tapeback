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
  masking, and everything set about who hears the speech and who writes the summary, but a key.
  Each of the two is taken whole from the start or from the stop, whichever is nearer: this
  machine, an address on it, an address the person named, a company. Of two addresses as near
  as each other it is the start's. In one and the same place the stop's model answers, and which
  company is up to the stop too, since the keys are its own; a key goes only where the stop's
  settings would send it (`tests/test_told.py`,
  `tests/regressions/test_where_a_meeting_goes_is_told_at_the_start.py`).
- A key may stand in an address too (2027-01-01). Its login and query are struck out of what the
  session keeps, and a summary by an address with either is refused wherever the recording is
  stopped. One in the path is kept, since without it the address is another.

**Why.** A meeting is personal data; sending it anywhere is the user's choice, made
once, knowingly. The fallback exists because a summary that silently fails is worse
for most users than a second provider, and masking (ADR-009) covers that path. A start set to
a company may have chosen nothing, since that is the default: there the stop's choice counts.

**Consequences.** Each new outbound path asks for a rerun of the security review
(BACKLOG §10). Providers that never join the chain: ADR-011.
