# Tell the room's speakers apart

Status: scope agreed for issue [#31](https://github.com/yastcher/tapeback/issues/31).

## What changes

- Problem: a hybrid or in-person meeting puts everyone near the microphone under one name.
- Known: the maintainer chose a separate, off-by-default microphone pass on Dec 19.
  Room speakers must not share the remote speaker labels.
- Default: enable it once with `--diarize-mic` on `start` or `process`, or set
  `TAPEBACK_DIARIZE_MIC=true` (also used by the tray). The recording carries the choice
  to `tapeback stop` in another terminal. Overall diarization off also turns this pass off.
- Scope: a stereo WAV in Tapeback channel order (left microphone, right system audio),
  after recording. Mono, live notes, remote speaker naming and voice profile scope are
  unchanged. A room label is not an identity, and is not a label `voices learn` can use.

Before this change, at 8a318c9e, `pipeline.py:225–315` filters the microphone transcript and applies pyannote only to the
system channel. `recorder.py:297–307` keeps the recording's state until a stop claims it.
The optional pass uses the same post-transcription device and memory rules as the first;
see ADR-004 and ADR-020. It adds no request that sends audio off the machine.

## Acceptance

```gherkin
Scenario: Mark the two sides of a hybrid meeting separately
  Given a stereo file with two people on the mic, one remote turn, and monitor bleed on the mic
  When I process it with --diarize-mic
  Then the time-ordered note has Room 1, the remote speaker, and Room 2
  And the remote phrase appears once, not also on the mic
  And mic speech without a matching turn remains under Room, not You

Scenario: A pass is only run where it can help
  Given a stereo recording and a configured diarization model
  When the setting is off or --no-diarize overrides it
  Then the old labels remain and there is no additional pass
  When the setting is on and one side is silent or has no usable mic transcription
  Then the other side can be diarized without it

Scenario: The person who stops the meeting gets the room labels
  Given I recorded with --diarize-mic
  When a second terminal without that setting runs tapeback stop
  Then the note still distinguishes the room speakers
```

Use synthetic WAVs and fake only the recording and model boundaries. Exercise the same
CLI and Markdown path, ordinary and forced-off modes, mono, missing setup and existing
voice profiles. Test selection and release of one pyannote stage before the next. A real
call is needed to measure accuracy and time on a small GPU, not to prove these contracts.
