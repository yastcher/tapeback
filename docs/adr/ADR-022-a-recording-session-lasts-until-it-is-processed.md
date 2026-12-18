# ADR-022 — A recording session lasts until it is processed

**Status:** accepted 2026-12-17; implementation pending (`docs/spec/2026-12-09-recording-survives-a-dead-recorder.md`).

**Context.** A recorder that died, or a Ctrl+C that ended both recorders a moment before the check, made `is_recording()` remove `session.json`; `tapeback start` then returned without a note, and the surviving recorder kept running (BACKLOG §12, seen in use on 2026-12-14). `tapeback status` and the tray could end a session the same way, and two stops raced over the file (BACKLOG §10).

**Decision.**
- Only a stop ends a session: `stop()` claims it under a lock, stops its recorders and removes `session.json`; nothing that reads the session changes it, and its audio stays in the session directory until it is processed.
- A stop signals only a process that records into the session's own file, since a session outlives its recorders, a reboot included; a claim left by a stop that has died is void.
- A recorder that dies during a recording is restarted into a new take of its channel, and so are both when both die; only a stop ends a recording. Only the process that started the session restarts.
- A take that was recording at the stop ends where every other such take ends, since a stop ends them together (measured exact, 2026-12-17); a take the watch saw die starts where the clock saw it start. Gaps are padded with silence and named in the note, including the tail of a channel whose recorder could not be restarted.
- Recorders found dead at stop are not a gap: a Ctrl+C ends them itself.

**Consequences.** `session.json` changes while a recording runs and is written atomically; a channel can be several files; merging pads instead of trimming. Proven by the flow test that names this ADR (`tests/regressions/`, a recorder that dies mid-recording).
