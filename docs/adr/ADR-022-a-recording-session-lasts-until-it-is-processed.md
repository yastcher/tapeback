# ADR-022 — A recording session lasts until it is processed

**Status:** accepted 2026-12-17; implementation pending (`docs/spec/2026-12-09-recording-survives-a-dead-recorder.md`).

**Context.** A recorder that died, or a Ctrl+C that ended both recorders a moment before the check, made `is_recording()` remove `session.json`; `tapeback start` then returned without a note, and the surviving recorder kept running (BACKLOG §12, seen in use on 2026-12-14). `tapeback status` and the tray could end a session the same way, and two stops raced over the file (BACKLOG §10).

**Decision.**
- A session exists until it is processed: only `stop()` removes `session.json`, after it has claimed the session under a lock; nothing that reads the session removes it.
- A recorder that dies during a recording is restarted into a new segment of its channel, and so are both when both die; only a stop ends a recording. Only the process that started the session restarts.
- A restarted channel's last segment is placed so that it ends where the other channel ends (measured exact, 2026-12-17); gaps are padded with silence and named in the note.
- Recorders found dead at stop are not a gap: a Ctrl+C ends them itself.

**Consequences.** `session.json` changes while a recording runs and is written atomically; a channel can be several files; merging pads instead of trimming. Proven by the flow test that names this ADR (`tests/regressions/`, a recorder that dies mid-recording).
