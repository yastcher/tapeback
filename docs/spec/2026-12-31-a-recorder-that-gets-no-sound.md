# A recorder that gets no sound

**Status:** done 2027-01-01.

Seen on 2026-12-28: the sound server gave neither recorder a byte. Both processes lived, both
files kept the 44 bytes of their header, `tapeback start` said nothing for 108 s, and the stop
called it a recording shorter than a second. `_recorder_watch.py` asked only whether a recorder
lives; `_monitor_watch.py` counts silence in the bytes that come, so with none it never warns.
Holds [ADR-022](../adr/ADR-022-a-recording-session-lasts-until-it-is-processed.md).

```gherkin
Scenario: No sound comes to a recorder
  Given a recording whose microphone recorder runs and gets nothing from the sound server
  When it has got nothing for 10 seconds
  Then the terminal says once that the microphone is not being recorded, and since when
  And it names the command that restarts the sound server running here, once for both sides
  And the recorder goes on running

Scenario: The sound comes back
  Given the microphone recorder got nothing for the first 14 seconds of a call
  When sound comes to it
  Then the terminal says since when the microphone is recorded again
  And the words said then stand in the note at the time they were said
  And the note says when the microphone was not recorded, and that no sound reached its recorder

Scenario: A sound server that hung gives its recorders what it has kept for them
  Then nothing is lost and nothing moves, and the note tells of no gap

Scenario: The sound server is restarted as the terminal says
  Then the recorders end with it and are restarted, and the recording goes on by itself

Scenario: The sound breaks off in the middle of a call for less than 10 seconds
  Then nothing is said in the terminal
  And what was said before and after the break stands at its own time
  And the note names a break of three seconds or more

Scenario: A device that is slow to wake
  Given the microphone gives its first sound after 8 seconds
  Then nothing is said in the terminal, and its words stand at the time they were said
  And the note says so only when it took three seconds or more

Scenario: Both recorders get nothing at first
  Then the note starts where the recording did, not where the sound did

Scenario: One side loses its sound before the stop, as a headset switched off after a call
  Then its words stay where they were
  And the note says from when to the stop it was not recorded

Scenario: Both sides lose their sound until the stop
  Then the note says so of both, up to the stop, though the audio ends where the sound did

Scenario: One side gets nothing until the stop
  Then the note says that side was not recorded, for the whole call
  And it does not blame the output the meeting app played to

Scenario: Neither side gets anything until the stop
  Then the last line says less than a second of sound was recorded, however long the call was

Scenario: The machine sleeps during a recording
  Then the sleep is no silence in it

Scenario: The terminal is closed on a call, or the power goes, and the stop comes the next day
  Then what was said stands at its own time, as if the stop had come at once
  And a side that was lost is told of up to the end of the recording, not to the stop
  And only what was not on the disk yet when the power went is missing
```

## Measured (2026-12-31, 2027-01-01)

`parecord` as `_session.spawn_take` starts it, recording a null sink's monitor: PulseAudio 17 on
a server of its own, PipeWire 1.0.5 (WirePlumber 0.4) and 1.4.2 (WirePlumber 0.5) in containers.

- **Nothing plays to the recorded output:** digital silence comes all the same, first after 2.0 s
  on PulseAudio and 0.1–0.8 s on PipeWire, then every 0.1 s; the longest pause was 1.0 s. So no
  bytes at all never means that nobody talks.
- **The output is suspended** (`pactl suspend-sink NAME 1`, PulseAudio): nothing comes, a new
  recorder beside the first writes its 44 bytes, neither says a word. Both go on 0.1 s after the
  output is let go, and what was said meanwhile is nowhere. PipeWire does not stop the stream on
  that command.
- **The server's main thread hangs for 15 s while its capture goes on:** the recorder then gets
  all of it at once, 26 s of a 26 s call. With another recorder started in its place after 10 s,
  12 s of them were lost.
- **The server is frozen:** a recorder started then ends by itself after 30 s, "Connection
  failure: Timeout", and `pactl` does not say which server it is. That is a dead recorder, and not
  what happened on 2026-12-28.
- **PipeWire's session manager is gone:** nothing comes to an old or a new recorder. When it is
  back, both go on by themselves on 1.4.2, and neither does on 1.0.5, nor does a fresh one.
- **The recorded output is removed and added back:** all three servers move the stream to another
  source, and sound goes on (BACKLOG §20).
- **The server is restarted as the terminal says:** `tapeback start` on a private PulseAudio
  recorded both sides again 3–4 s later. On PipeWire without its session manager the old recorders
  ended with "Connection terminated", and new ones heard, on both versions.
- **One tone played to both sides at once,** in the merged audio of a real `tapeback start` on
  PulseAudio, with the output's device awake before the recording, the microphone's, both or none.
  In 0.12.0, which laid both sides from the start: up to 1.32, 1.10, 0.10 and 0.20 s apart. Laid by
  when their sound came: up to 0.09, 0.06, 0.00 and 0.02 s. On PipeWire, either version: up to
  0.05 s.

So nothing here made a new recorder hear what the old one did not. What the server lacked on
2026-12-28 is not known; the commands that record worked again minutes later.

## Decisions

- **When sound was heard is written down as it comes,** in `session.json` beside the take: the watch
  looks at the size of each recorder's file once a second. Neither the recorder's start nor the
  length of its file says it: a file is as short when its sound came late, broke off in the middle or
  ended before the stop, and each of these was once taken for another.
- **Late is not lost.** A break is noted when a file is a second behind the clock at two looks in
  a row, and dropped when what seemed lost comes after all. One that was not there would put silence
  into a good recording: `tests/test_heard.py` tries hundreds of random ones.
- **A recorder that runs is never replaced.** Another one heard no more in any case above, and what
  the server still holds for the first is lost with it.
- **Seconds are counted by a clock that stands still while the machine sleeps** (`time.monotonic`),
  or a night's sleep would be a night of silence in the recording.
- **The stop says until when each recorder ran,** so that the note can tell of what was not recorded
  up to the stop. One it finds dead wrote to its file as it ended, with the Ctrl+C or the day before.
  When that was is counted three ways, and each can be wrong alone: back from the stop, which misses
  what the machine has slept since, or its restart; on from the start by the machine's clock, which
  counts its sleep during the recording and was perhaps set by hand; and by the sound in the file,
  which may have ended first. The middle one of the three is taken.
- **Ten seconds without a byte.** A device needs a second or two to wake up, a Bluetooth one more.
  A poll that comes late counts for one second: a machine that froze gave the recorders no time.
- **A side is "being recorded again" once sound has come to it,** after a death too: until now the
  terminal said so as soon as the process had started.
- **The terminal names one thing that helps, restarting the sound server,** with the command for the
  one that runs here, asked at the start, and says its price: it was enough in every case above.
  Waking the suspended output alone would be gentler, but helps in that case only, and tapeback does
  not do it itself: a device may be suspended on purpose.

## Left as it is

- A break shorter than a second leaves no trace, and what was said after it stands as much earlier.
- A sound card whose clock is slower than the machine's gets a second of silence each time it has
  fallen a second behind, once in some hours. One whose clock is faster has its whole side laid
  earlier, by up to two seconds after 3–5 hours; until now it was the end that stood as much later.
- In the live draft, words said after a break inside one chunk stand as much earlier as it lasted.
- When `tapeback start` was killed and its recorders run on, nobody notes when sound comes.
