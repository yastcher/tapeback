# Move OpenAI file transcription off the retiring models

Status: the maintainer chose cloud text (2026-12-21). No realtime work or alignment.

## Outcome

An opted-in OpenAI user who left the model blank gets a transcript after the provider
retires the old models. On stereo files, the note still separates the two channels.
It does not claim exact word positions or tell people on the same channel apart.
Local transcription and diarization are unchanged.

## Before the change

- OpenAI STT was opt-in but defaulted to `whisper-1` (`settings.py:37-40,277-301`).
  OpenAI [retires it and `gpt-4o-transcribe-diarize` on 2027-02-26][retirement].
- The code already supports `gpt-transcribe` on `/v1/audio/transcriptions`
  (`_stt_openai.py:340-372`). One response covers an upload, not a timed word or speaker
  turn (`_stt_openai_fmt.py:83-90`). The upstream [file guide][file] documents text and
  languages, not precise timing. `gpt-live-transcribe` needs a Realtime session and
  does not restore word timings or speakers.
- The helper mapped an empty detected-language list to `unknown`. That display value
  could be sent as a language hint to the mic or later uploads. It is not a language
  code accepted by the API.

## Decisions

- Change only the blank default when `TAPEBACK_STT_BACKEND=openai` is selected. The
  always-local default and the local-only `TAPEBACK_WHISPER_MODEL` alias stay as-is.
  Keep [ADR-010](../adr/ADR-010-only-the-summary-leaves-the-machine-by-default.md).
- Explicit legacy model IDs remain pinned. Warn once per processing run and give the
  date. If OpenAI says the model is unavailable, show how to choose file text or
  local timing/diarization. Do not retry with a different model or provider.
- Keep the upload start as its offset, not a word position; short stereo meetings can
  start both channel blocks at zero. Do not fabricate timing, speaker turns or use
  pyannote on the cloud text. Use local Whisper and pyannote when timing and speaker
  labels are required.
- Preserve the existing cache keys and entries. Old and new model results are
  distinct. Cache reuse needs the same prepared input and settings; this change
  does not make fresh CLI preprocessing share its cache.

## Acceptance

- Given the opt-in backend and no model override, a real CLI + FFmpeg + SDK run
  posts multipart to a loopback file transcription endpoint with `gpt-transcribe`.
  The resulting note holds both channels and no invented speaker labels.
- Given a known detected language, forward that hint as `languages[]`; given no
  detection, omit it both from the mic request and from subsequent file uploads.
- Given an explicitly pinned old model, issue the warning and use only that model.
  A model-unavailable reply gives migration guidance, logs no provider response body,
  and keeps the original recording. A different API error is not relabeled.
- Given cached legacy output, switching the model does not reuse it. Repeat the
  same prepared input under the new model and reuse its result.
- Run the gate and package checks. Use generated audio and loopback replies; the
  tests do not verify live API access or recognition quality.

[retirement]: https://developers.openai.com/api/docs/deprecations#upcoming-deprecations
[file]: https://developers.openai.com/api/docs/guides/speech-to-text
