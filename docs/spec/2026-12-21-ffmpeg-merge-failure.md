# Explain a failed FFmpeg merge

Issue [#12](https://github.com/yastcher/tapeback/issues/12). At 6a3eeb67,
`src/tapeback/audio.py:45` captures stderr but exposes only the subprocess exit code.
A numeric code is not a diagnosis. This fix does not change where audio is recorded,
merged or kept after an error.

```gherkin
Scenario: A merge fails after recording stops
  Given two recorded channels and a failure reported by FFmpeg
  When I stop the recording
  Then the terminal and run record include the FFmpeg cause, if present
  And the terminal points to the original recordings
  And neither output includes the full FFmpeg command or verbose metadata

Scenario: The merge gives no reason that can be reported
  Given FFmpeg exits with code 134 and no error text
  When the merge fails
  Then the message reports the merge and code without guessing a cause
```

Use synthetic audio and a fake executable to exercise the recording and CLI path.
The recovery contract remains [ADR-022](../adr/ADR-022-a-recording-session-lasts-until-it-is-processed.md).
