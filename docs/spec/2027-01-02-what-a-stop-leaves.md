# What a stop leaves

**Status:** done 2027-01-02. `tests/test_ctrl_c.py` holds a line for each step, `tests/test_kept_recording.py`
the recording without a note; the same probes as below now leave what the scenarios say.

A call is over and Ctrl+C has ended the recording. For the next five to fifteen minutes tapeback
makes the note, and the person may press Ctrl+C again: by accident, because nothing seems to happen,
or because the machine is needed for something else. Whatever they do, and whatever fails, they are
left with a note, or with the recording and one command that makes its note.
Holds [ADR-022](../adr/ADR-022-a-recording-session-lasts-until-it-is-processed.md).

## Before

Measured on 2027-01-02 with the whole command in a terminal of its own, a real recorder's stand-in and
one more Ctrl+C at each step after the stop:

- **Twice in a row, 0.1 to 1.2 s apart:** no note at any gap. The last line is "Aborted during
  processing. Audio files kept in …", the exit code 0.
- **While the recorders end and the channels are merged:** two mono files, which no command takes.
- **While the sound is prepared (three to five minutes of silence on an hour and a half), the model
  loads, between the two sides and right after the last word:** no note, and nothing says that
  `tapeback process` would make it.
- **A second into the transcription, before a word is heard:** an empty note, and the recording's
  directory is gone.
- **While the speakers are told apart:** a note without them, as meant; two presses 10 ms apart lose it.
- **After a Ctrl+C in the transcription:** the speakers are still told apart and the part of the
  transcript goes to the LLM.
- **While the summary is written:** the note is there, the line says "Aborted", and 1.6 GB an hour stay
  on the disk for good.
- **A merge that failed, the tray's Quit, a closed terminal:** the two mono files, without what the
  recording was told at its start.

```gherkin
Scenario: Ctrl+C is pressed twice in a row, or held for a moment
  Given a recording in progress
  When Ctrl+C stops it and comes again within two seconds
  Then it is one press, and the note is made

Scenario: Ctrl+C again, and not a word is heard yet
  Given a recording stopped with Ctrl+C
  When Ctrl+C is pressed later than that, while the sound is merged or prepared, the model is
    downloaded or loaded, or listens to the beginning
  Then the command ends at once, and not as a success
  And there is no note, and nothing of this run is in the vault
  And the last line says that the recording is kept, with the command that makes its note

Scenario: Ctrl+C again, and some words are heard
  When Ctrl+C is pressed while the rest is transcribed
  Then the note has the words heard by then, says so, and names the command that hears them all
  And nobody waits for the speakers, and nothing is sent for a summary

Scenario: Ctrl+C while the speakers are told apart
  Then the note has every word, says that the speakers are not told apart, and names the command
  And nothing is sent for a summary

Scenario: Ctrl+C while the summary is written
  Then the note stays as it was, and the last line names the command that writes the summary

Scenario: A recording that got no note gets one
  Given a recording that was stopped without a note: by Ctrl+C, a failure, a setting that was
    refused, a closed terminal, a kill, a power cut after the stop, or the tray's Quit
  When `tapeback process` is given its directory, in any terminal
  Then the note is the one the stop would have made: under its name, with who was named, without what
    was refused, masked as it was told, and with what was not recorded
  And the recording is in the vault once, and its directory is gone

Scenario: What a stop failed on was in my settings file
  Given the vault was mistyped there, or the language was not the call's
  When I mend it and run the command
  Then the note is in the vault the file names now, heard by the model for that language

Scenario: A directory an older tapeback left
  Given a directory with `mic.wav` and `monitor.wav`, and nothing said about the recording
  Then its note is made, under the directory's name

Scenario: A directory that somebody has sent
  Given its `session.json` names a program for the summary, a model's file, an address and a vault
  When `tapeback process` is given it
  Then none of them is used, and the note is in my vault
  And what was refused there is refused here: no summary is sent farther than it was to go
  And the directory is as it was
  And inside such a directory the command is refused while there is a `.env` in it, whatever that says

Scenario: The recording still runs, or its note is being made
  When `tapeback process` is given its directory
  Then it is refused in a line, and nothing in the directory is touched

Scenario: Nobody saw the line
  Given a recording without a note
  Then `tapeback status` names it, its size and its command
  And `tapeback start`, and a `tapeback stop` with nothing to stop, say that there is one

Scenario: The live note is on at the stop
  Then the note is begun at once: nobody waits for the end of the draft, and its model ends

Scenario: The recording is stopped in another terminal
  Given the first terminal transcribes a minute of the live note
  Then its model ends with the recording, and says nothing in a terminal that has its prompt back

Scenario: A long recording is uploaded in pieces
  When Ctrl+C is pressed
  Then no other piece is sent, the command ends within seconds, and the note has the words of the
    pieces that came back

Scenario: The command that a note gives is run in another folder
  Given masking, its words, or a model or an API of my own set in one folder's .env alone
  When a note made there says how to make it again, and I run that in the vault
  Then nothing is sent for a summary, and the note says where one is to be made

Scenario: The terminal is closed while a note is made, or tapeback is killed
  Then the model ends with it, and what lay in the temporary folder is gone
```

## Decisions

- **What is known of a recording lies with its sound.** The stop writes `session.json` into the
  recording's directory before it removes the one in the state directory: the name, when it began,
  the takes and when each was heard, what the start was told. `tapeback process <directory>` is then
  the second half of `tapeback stop`, the same code. So every line that ends without a note names one
  command, with no options to repeat, and it holds in any terminal: masking and where the meeting may
  go have no option to name them by. The speech model with its language, the model that writes the
  summary and the vault are the start's as well where they were set for its terminal or folder alone,
  unless the command's sets others. The user's own file is read anew: a vault mistyped there is what a
  stop fails on.
- **The command inside a note makes no summary where it would be sent farther.** It is run in the vault,
  and the recording is there, with nothing of what its start was told. What the user's own file sets
  holds there too; what one terminal or one folder's `.env` sets does not, so that command has
  `--no-summarize`, and `tapeback summarize` is for the summary.
- **Not one session that waits for its note:** the next `tapeback start` would be refused until the
  last call is processed.
- **Not a command with the merged file and all its options,** which the branch had for a week: it
  leaves the failed merge, the closed terminal and the tray without one, loses what was not recorded,
  and the directory stays after the note.
- **The directory goes as soon as the note is written,** before the summary, which needs the note alone.
  Only tapeback's own: any folder with `mic.wav` and `monitor.wav` in it can be processed, one of the
  vault's or of somebody's papers too, and there nothing is written and nothing deleted. Nor is anything
  run or read that its `session.json` names: somebody may have sent it (ADR-010). And of tapeback's own
  only the files it makes go: `TAPEBACK_SESSIONS_DIR` may be where somebody keeps more.
- **The sound is copied to the vault with the note, not before the transcription.** A run that ends
  without a note leaves nothing there; it used to leave a copy each time (`call_1.wav`). The folders of
  the vault are made first, so a vault that cannot be written is found at once.
- **Ctrl+C after the stop means "finish now", not "skip this step".** With words there is a note of them,
  and no speakers or summary are waited for; without a word there is none, since an empty one says
  nothing; with the note written there is nothing to lose. Who wanted to skip the speakers alone runs
  `tapeback summarize`.
- **Presses within two seconds of one that was answered are the same press.** Counted from that one, not
  from the last: a key that is held, or a person who presses again and again to get out, must get
  through. Taking a real press for an accident costs two seconds; the other way round, a note.
- **ffmpeg and the models do not get the terminal's Ctrl+C.** It reached them past tapeback, so the press
  that was to be one with the last killed the merge. They run in a session of their own, and tapeback
  ends them. ffmpeg cannot be told to ignore it: it ends with code 255 all the same. The recorders stay
  in the terminal's group: closed in the middle of a call, it must take the microphone's along.
- **A closed terminal and a kill end a run as Ctrl+C before the first word does,** since nobody else
  would end the processes that no longer hear of it.
- **The end of the live draft is not waited for.** The note comes next and has those words.
- **Directories of older versions are processed, and not listed:** whether their note was made by hand
  from `stereo.wav` nobody knows.

- **A request on its way to OpenAI is left behind, not ended.** Closing the client from another thread does
  not wake the one that waits for the answer (tried on 2027-01-02: it ended with the answer, 7 s later), and
  a thread pool is waited for by the end of the process. So the pieces go in threads nobody waits for.

## Left as it is

- A Ctrl+C in the first microseconds of a recording (BACKLOG §21).
- An older directory whose recorder was restarted is refused: it does not say when each take began.
