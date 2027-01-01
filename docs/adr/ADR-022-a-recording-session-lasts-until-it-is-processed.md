# ADR-022 — A recording session lasts until it is processed

**Status:** accepted 2026-12-17 (`docs/spec/2026-12-09-recording-survives-a-dead-recorder.md`); extended 2026-12-31 to when sound is heard and to a recorder that gets none (`docs/spec/2026-12-31-a-recorder-that-gets-no-sound.md`).

**Context.** A recorder that died, or a Ctrl+C that ended both recorders a moment before the check, made `is_recording()` remove `session.json`; `tapeback start` then returned without a note, and the surviving recorder kept running (BACKLOG §12, seen in use on 2026-12-14). `tapeback status` and the tray could end a session the same way, and two stops raced over the file (BACKLOG §10).

**Decision.**
- Only a stop ends a session: `stop()` claims it under a lock, stops its recorders and removes `session.json`; nothing that reads the session changes it, and its audio stays in the session directory until it is processed.
- One recording at a time: a start looks for another under the lock it writes its session under (2027-01-01), or two started at once would both record, and a stop would end one.
- Ctrl+C pressed again gives up what the note can do without, the end of the live draft or the speakers, and not the note (2027-01-01). The draft is waited for before the session is claimed: should the terminal be closed on it, a later stop still makes the note.
- A stop signals only a process that records into the session's own file, since a session outlives its recorders, a reboot included; a claim left by a stop that has died is void.
- A recorder that dies during a recording is restarted into a new take of its channel, and so are both when both die; only a stop ends a recording. Only the process that started the session restarts.
- Sound stands where it was heard (2026-12-31): the watch notes in the session when it came to each recorder, and when it came again after a break, and the merge lays every take by that. Until then the takes recording at the stop were laid to end together, which took a side whose sound had ended early for one whose sound came late. Gaps are padded with silence and named in the note up to the stop, including the tail of a channel whose recorder could not be restarted.
- Recorders found dead at stop are not a gap: a Ctrl+C ends them itself.
- A recorder that runs and gets nothing from the sound server is told of, not replaced (2026-12-31): another one heard no more in any case measured, and what the server still holds for the first would be lost with it.
- Every session gets a directory of its own (2026-12-31), numbered when an earlier one of that name is still kept, since what is in it may be all there is of that call. The note keeps the name it was given.

**Consequences.** `session.json` changes while a recording runs and is written atomically; a channel can be several files; merging pads instead of trimming. Proven by the flow tests that name this ADR (`tests/regressions/`, a recorder that dies mid-recording, and one that gets no sound).
