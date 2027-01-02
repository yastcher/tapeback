# ADR-026 — A summary is replaced only as tapeback wrote it

**Status:** accepted 2027-01-02 (`formatter.py`: `summary_of`, `remember_summary`; `summarizer.py`:
`inject_summary_into_markdown`; `_learning.py`: `rename_speakers`).

**Context.** A note is the person's as soon as it is there. They tick a task, add one of their own,
put the brief right, or have a "## Summary" from a template. `tapeback summarize` writes a summary
anew, and `tapeback voices learn` prints that very command after a person is renamed. Up to 0.12.0
it replaced everything above the transcript. Then it went by the form of what stood there, and
still deleted whatever was written in the same form: a task added as the others are, a decision, a
better word in the brief.

**Decision.**
- The note's front matter keeps a hash of the summary, `summary_hash`, over its words alone: an
  editor moves empty lines and spaces about. Only a summary with that hash is replaced. Any other
  stays below the new one.
- The hash is made anew when tapeback itself changes the summary, by putting a name into it.
- What tapeback did not write is the person's: a "## Summary" in a note without a hash stays as it
  is, and of names only a "Speaker 1" in it is put right. When no summary has the hash, tapeback's is
  the one with a part in its form, a list of tasks or of decisions.
- A note of an older version has no hash, and no `stt_model` either. There a summary is told by its
  form, as before.
- The transcript begins at its title, whatever that says and whatever is written under it: the last
  heading over the line with the length, or that line itself.

**Why.**
- The form cannot tell who wrote a line, and the words can. A hash in the note holds on another
  machine, after a move and in a synced vault; a list of hashes beside the voice profiles would not.
- A summary kept twice can be seen and deleted. One deleted without a word cannot be seen.

**Consequences.** In a note of an older version a task or a decision added in tapeback's own form is
still replaced with the rest. One more property in every note with a summary. The algorithm of the hash is part
of the format: another one would take every summary written before it for a changed one. Held by
`tests/test_own_words.py` and `tests/test_summarizer.py`.
