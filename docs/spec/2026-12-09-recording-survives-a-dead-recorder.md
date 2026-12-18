# A recording survives a dead recorder

**Status:** done 2026-12-17, by Order; closed BACKLOG §12 and the stop race of §10. Open: the texts, and a processing failure as one line (below).

## What the person gets

- A recorder that dies mid-meeting is noticed at once: the terminal names the channel, the time and the reason, and the recording goes on. Check: a flow test where one fake recorder dies; the note covers the whole meeting.
- The note says where a channel has a gap and why. Check: the same flow test asserts the callout line.
- Ctrl+C and `tapeback stop` give a note every time, with no gap callout. Check: a flow test whose Ctrl+C also ends both recorders, as a real terminal does.
- `tapeback status` and the tray never end a recording. Check: a regression test.
- A stop from another terminal or the tray, even during a restart, gives one note and leaves no recorder running. Check: a regression test with a stop racing the watch.

## Understanding the task

- **The problem.** One dead recorder ends the recording silently: no note, no message, the other `parecord` keeps recording, and a later `tapeback stop` finds no session.
- **What is clear.** The cause is in the session's lifecycle: `is_recording()` removes `session.json` when either recorder is dead. The fix starts with a failing flow test through `fake_parecord`.
- **What is ambiguous.** How a restarted channel lines up with the other one; who watches the recorders in the tray; what happens when both die; how the live note follows a restarted channel.
- **What would go wrong if coded at once.** Fixing only `start` and leaving `status`, `stop` and the tray to remove or race the session; trimming the merged file to the dead channel's length; showing a gap on every Ctrl+C.

## How it works today

- `is_recording()` removes `session.json` when either pid is dead (`src/tapeback/recorder.py:434-438`); `get_session_info()` calls it, so `tapeback status` (`src/tapeback/cli.py:302`) and the tray (`src/tapeback/tray.py:99`, `216`) can end a session too.
- `tapeback start` polls `is_recording()` every second and, once it is false, returns without processing (`cli.py:118-130`). The surviving recorder's pid was only in the removed file.
- `stop()` signals both recorders, waits up to 5 s, then removes `session.json` without `missing_ok` (`recorder.py:401-422`). A probe on 2026-12-09 had `stop()` fail with `FileNotFoundError` in 4 of 40 runs, because the polling `start` had removed the file first: no note.
- Recorders are spawned with `posix_spawnp` into the terminal's process group (`recorder.py:277-300`); a real Ctrl+C ends `parecord` about 1.6 ms after SIGINT (measured, 5 runs), racing the check after the loop. Seen in use on 2026-12-14: an 18-minute recording stopped with Ctrl+C printed nothing and made no note, while both WAVs were complete with closed headers.
- A recording stopped within its first second fails with a traceback from `start` (`RuntimeError: No audio recorded in monitor.wav. Check your audio devices.`): the monitor's recorder had written no data yet, and `start` does not catch the error (`cli.py:136-151`). Seen on 2026-12-14.
- `parecord` runs with its default buffer (`recorder.py:370-385`). Measured on a null sink: the file grows in steps of about 2 s and a `kill -9` loses up to one step; with `--latency-msec=100` it grows steadily.
- A killed `parecord` leaves a WAV header with a data size of 0 (measured); `merge_channels` reads durations from the header through `wave` (`src/tapeback/audio.py:34-40`) and refuses a channel under 1 s (`audio.py:19-31`).
- `merge_channels` trims both channels to the shorter one (`audio.py:56-87`).
- A source that disappears does not end `parecord`: its stream moves to the default source (BACKLOG §20). A recorder dies when it is killed or the sound server restarts, and a server restart ends both.
- The live note and the monitor-silence watch read each channel by a fixed path (`src/tapeback/live.py:141-142`, `cli.py:116`); live timestamps count the bytes of one file (`live.py:348-349`).
- The tray runs no periodic work (`tray.py:91-131`) and adopts a session it finds at startup (`tray.py:99-100`).
- The mic gate compares the two channels window by window (`src/tapeback/channel.py:100-114`): a restarted channel must line up within one window, or the user's words are cut at every change of turn.
- `recorder.py` has 447 lines, `cli.py` 457, `pipeline.py` 463; the limit is 500.

## Decisions

- **A dead recorder is brought back up, aligned by the other channel's timestamp.** Owner, 09.12.
- **When both die, both are brought back up by the same rule; only a stop ends a recording.** Owner, 09.12, replacing the earlier "both dead, the recording ends": a sound server restart ends both at once, and that is the common real case.
- **The fix is implemented once, in the main session, red tests first.** Owner, 17.12, replacing the 09.12 plan of two subagent runs to compare models.
- **Gherkin scenarios are a separate task;** acceptance here is a flow test that names ADR-022. Owner, 09.12.
- Defaults (agent, 09.12):
  - Only a stop ends a session: `stop()` claims it under a lock (`stopping` holds its pid; a dead claimant's claim is void), signals only processes recording into the session's files, and removes `session.json` only if it is still the claimed one; `session.json` is written atomically, mode 0600.
  - Only the process that started the session watches and restarts (its pid is in `session.json`); a tray that adopts a session only shows it.
  - A restarted recorder writes a new take with its own log (`mic.1.wav`, `mic.1.log`). An attempt whose recorder dies at once is a take like any other: its death is a gap, and the wait before the next attempt doubles.
  - Only deaths the watch sees while recording are gaps; recorders found dead at stop are not (every Ctrl+C ends them).
  - Restart attempts wait 1, 2, 4 … 30 s, until stop.
  - Both recorders run with `--latency-msec=100`: alignment needs a short buffer, and a kill then loses about 0.1 s.
  - Alignment: a take that was recording at the stop ends where every other such take ends, since stop ends them together; a take the watch saw die (marked `ended` in `session.json`) and every earlier take start where the clock saw them start. Measured before the brief; the target is one gate window.
  - When both died, the restarted pair ends together and is placed by the wall clock of the restart; a take never starts before the previous one of its channel ends.
  - Merging pads gaps with silence instead of trimming; a take's length comes from its data bytes, not its header; "no audio" only when both channels hold less than 1 s.
  - A failure while processing a recording is one line from `start` that says where the audio stays, not a traceback; a recording shorter than a second says so instead of blaming the devices.
  - The monitor-silence check ignores padded gaps.
  - The live note and the monitor-silence watch follow a channel's current take.
  - The watch lives in a new module, `src/tapeback/_recorder_watch.py`: `recorder.py` and `cli.py` are near the limit.
  - The tray's tooltip names a channel that is restarting; a live warning in the tray stays in the BACKLOG.
- Rejected:
  - Restarting into the same file: it truncates the first take and its log.
  - Reading the surviving file's size at the restart: it lags by one buffer step.
  - Taking recorders found dead at stop as a gap: every Ctrl+C would show one.

## Design

- **Data.** `SessionData` gains the owner's pid, the session's clock, each channel's device and, per channel, a list of takes: path, pid, start (seconds after the session's clock); the log sits next to the path. The current pid of a channel is its last take's.
- **Watch.** `_recorder_watch.py` checks the recorders once per second and returns events: a channel died (time, last log line), a channel is recording again, both are dead. `tapeback start` calls it in its loop; the tray in a periodic task. It restarts only for the owner and only outside a stop.
- **Stop.** Claims the session (lock, then a marker the watch respects), signals and reaps every live take, removes `session.json` last.
- **Merge.** Builds each channel from its takes, places them on the session's timeline, pads the gaps with silence, and merges the two channels without trimming.
- **Note.** `TranscriptMeta` gains the gaps; the formatter adds one callout per gap next to `partial` and `monitor_silent` (`src/tapeback/formatter.py:240-252`).
- **Texts, for approval:**
  - `Warning: the microphone recorder stopped at 10:12:05 (<last line of mic.log>). Restarting it.`
  - `The microphone is being recorded again from 10:12:08.`
  - `Warning: the microphone recorder could not be restarted (<the error>). Retrying.` — a restart that fails to start, retried after the doubled wait.
  - In the note, in the transcript's own time: `> [!warning] The microphone was not recorded from 00:12:05 to 00:12:08: its recorder stopped and was restarted.`
  - In the note, for a channel whose recorder could not be restarted until the stop: `> [!warning] The microphone was not recorded from 00:40:00 to 01:00:00: its recorder stopped and could not be restarted.` Restarts that recorded nothing make one gap, and a gap of no length none.
  - Tray tooltip: `Recording (<name>) — restarting the microphone recorder`.
  - `The recording is shorter than a second: nothing to transcribe. Its audio stays in <session directory>.` From `start` and from `stop` alike, exit code 1.
  - For the monitor channel, "the system audio", as the note's silence callout already says: `the system audio recorder`, `The system audio is being recorded again`, `The system audio was not recorded`.

## Checks and tests

- Flow, first: `fake_parecord` learns to die (a device and a delay given by the test); `tapeback start` with one recorder dying gives a note with the callout and both channels' lines after the gap, the restarted channel's lines in their place.
- Flow: a Ctrl+C that also ends both recorders gives a note without a callout.
- Flow: both recorders die; both are restarted, and the note has a callout for each.
- Regressions: `tapeback status` and the tray's status leave the session alone; a stop racing the watch gives one note and no live recorder; a tray that adopts a session does not restart its recorders; a recording under a second says so from `start` and from `stop`.
- Units: merging takes with padding; the length of a killed recorder's WAV.
- Rewritten, since they pin the old behaviour: `tests/regressions/test_stop_reaps_recorders.py:103-116`, `tests/regressions/test_start_peer_stop.py`, the start tests in `tests/test_cli.py` that mock `is_recording`.
- Measurement: one signal played into a null sink, recorded by two recorders, one killed and restarted; the alignment error of each rule, by cross-correlation.

## Alignment measured (2026-12-17)

`tmp/probes/align/align.py`: 45 s of a recorded call played into a null sink, recorder A throughout, B killed with SIGKILL after 10 s and restarted 3 s later, A and the restarted B stopped together; 5 runs with the default buffer, 5 with `--latency-msec=100`; true positions by cross-correlation.

- End alignment (the last take ends where the other channel ends): error 0.000 s in all 10 runs, with either buffer.
- Wall clock (a take starts at its spawn time): error −0.32 s with the default buffer, +1.40 s with 100 ms; two recorders spawned 0.4 s apart began on the same sample, so spawn times do not mark where audio starts.
- So the last take is placed by its end. A take that died again sits on the clock with an error up to ~1.4 s; that case is rare and is called out in the note.
- `--latency-msec=100` is no longer needed for alignment; it still cuts what a kill loses (a restarted default-buffer recorder kept 8.2 s of 10 s, the 100 ms one 10.0 s). Kept as a default for that reason.

## Order

1. This spec and ADR-022, "A recording session lasts until it is processed".
2. The alignment measurement; numbers into this spec.
3. Red tests.
4. The fix, in commits: session lifecycle and lock; watch and restart; merge and note; live readers.
5. CHANGELOG, README's recording section, BACKLOG §12 and §10 closed.

## Open

- The owner's word on the texts above (`the system audio`, the transcript's own time in the note, exit code 1 for a recording under a second).
- Not done: "a failure while processing a recording is one line from `start`" (Decisions). Only the under-a-second case is; any other failure still ends `start` with its traceback, which `tests/test_recording_flow.py::test_failed_processing_keeps_the_recording_for_recovery` pins. Needs the owner's call.
- Rejected with Q1 (owner, 09.12): ending the recording when both recorders die, and a variant with no restarts at all — after a sound server restart neither would record the rest of the meeting.
