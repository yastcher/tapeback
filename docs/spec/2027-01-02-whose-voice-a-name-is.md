# Whose voice a name typed for a speaker is

Status: done 2027-01-02. Decision: [ADR-021](../adr/ADR-021-known-voices-are-named-from-local-voice-profiles.md).

## The problem

`tapeback voices learn NOTE "Speaker 1=Anna"` put the names into the note and then looked for the
voices by the new names. The labels of a note tell its speakers apart, and the names typed for them may
not, so what it needed was gone:

- A known person renamed, `"Anna=Anya"`, left one voice in two profiles. Neither is clearly the closer
  one, and later notes named nobody. So did a mistyped name put right.
- Another Anna beside the one known, `"Speaker 1=Anna"`: her voice was refused, but the note said Anna for
  both, and nothing could tell them apart any more.
- Two names swapped, `"Boris=Anna" "Anna=Boris"`, were replaced one after the other: both lines said
  Boris.
- The front matter was rewritten too: a call named after the person lost the link to its recording.

## What changes

- The voice of each label is found in the note as it stands. Then every label gets its name at once.
- On the lines of the transcript only who speaks is renamed, and not what they say. In the summary the
  label goes wherever it stands whole. In what somebody wrote beside the summary only a "Speaker 1"
  is taken from the note: a name there is their own word, and may be right where the label was wrong.
  The front matter, the title and the command that runs the recording again name the recording, and
  stay.
- A name is not put into the note when another voice there goes by it already, and the two are nothing
  alike (under 0.5). Neither of two such labels typed one name gets it. The voice heard most in a
  label's lines is enough to tell, also when something keeps it from being learned, but not one that is
  heard longer in another's: a quick "yes" between her sentences has mostly her voice in its line.
- A profile is changed by what the person could see. They saw "Anna" and typed Anya: when the voice is
  hers (0.8 to one of her samples), her samples go to Anya, but for those not likely of this voice
  (under 0.6). Those may be of somebody else, as is a stray sample that once gave a stranger her name:
  it goes, and hers stay. Two people were up to 0.56 alike, and with a lower bound a slip and its
  correction left the voices of both under one name.
- They saw "Speaker 1" and typed Boris, and the voice is the one known as Anna: nothing is learned, and
  tapeback says whom it knows by that voice. A mixed-up number would hand Anna's voice to Boris in
  every later note. The note says Boris all the same: a mistake there is in one place, and can be seen.
- Two people can stand under one name, in a note made without diarization. The voice heard longer was
  learned as Anna's, and might be her colleague's. A voice heard in her lines longer than in any other,
  and loudest in none, is somebody else's, unless it is likely hers (0.6). When such voices have a
  twentieth of the speech in her lines, the share that keeps `--with` from naming anybody, nothing is
  learned.
- Somebody in her lines who has none of their own keeps hers from being learned, when they have a
  twentieth of the speech there or more. It may be a radio; or the whole side stands under her name, and
  nothing in the note says which of the two she is. In eighteen recorded calls one had such a voice, with
  0.2% of the speech.
- What was learned from this very recording goes to the name in the note now, whoever had it: a name
  mistyped or two mixed up are put right by the same command. The sample is told by the recording and
  the voice. But a recording may have two notes, by two speech models, which count its speakers
  differently. Whoever types a name for "Speaker 1" sees nobody's name there: it takes no one's sample,
  and an unlike voice known by the name from this recording refuses it, as one from any other does.
- A recording may be deleted, and the next one take its name. The note says how long its own was: a
  recording longer or shorter by two seconds is refused. A sample of the earlier one is told by its
  voice, which is not heard in this one.
- A name is one however it was typed in: an accent as a letter of its own, a space that does not break.
- Only the names asked for take samples from others: the pairs typed, or, when there are none, every
  name in the note. From a person known by the user's own name, or by a room label, any name takes
  them: nobody else goes by these in a note. Such a person is a Speaker N there, and the output says
  how to give them another name.

## Who gets what

The voice is compared with the profiles after what this command moves between them has moved.

- `"Speaker 1=Anna"`, nobody is like the voice: Anna is learned.
- `"Speaker 1=Anna"`, like the Anna known, or not unlike her: she gains a sample.
- `"Speaker 1=Anna"`, nothing like the Anna known: not learned. The note says Anna, unless the Anna known
  speaks there too.
- `"Speaker 1=Boris"`, the voice known as Anna: not learned. The note says Boris.
- `"Anna=Anya"`, the voice known as Anna: Anya takes her samples that are like it, and gains this one.
- `"Anna=Anya"`, not surely the voice known as Anna: Anya is learned, and Anna keeps her samples. Was it
  one person, a later note says Anna, and the same command there moves them.
- `"Anna=Anya"`, and Anya is known by another voice: not learned, nothing moves.
- `"anna=Anna"`: one person, and the profile takes the letters typed.

## Acceptance

```gherkin
Scenario: A known person goes by another name
  Given the profiles know Ann, and the note names her by her voice
  When I run tapeback voices learn NOTE "Ann=Ann Smith"
  Then her samples are Ann Smith's, with one of this call, and nobody is known as Ann
  And the next note says Ann Smith

Scenario: A stranger is called Ann
  Given a sample in Ann's profile is not hers, and the note calls Boris Ann by it
  When I run tapeback voices learn NOTE "Ann=Boris"
  Then that sample is Boris's, and Ann keeps her own

Scenario: Two names are mixed up
  Given I named Ann Boris and Boris Ann, and both voices were learned
  When I run tapeback voices learn NOTE "Ann=Boris" "Boris=Ann"
  Then each line of the note and each voice has the right name

Scenario: A name is mistyped
  Given I named Speaker 1 Bori, and the voice was learned
  When I run tapeback voices learn NOTE "Bori=Boris", or write Boris into the note and learn it again
  Then Boris has the voice, and nobody is known as Bori

Scenario: A number is mixed up
  Given the profiles know Ann, and Speaker 2 of an older note is she
  When I run tapeback voices learn NOTE "Speaker 2=Boris"
  Then no voice is learned, and tapeback says it is the one known as Ann, and how to go on
  And the note says Boris

Scenario: A recording has two notes
  Given Speaker 1 is Ann in one of them, and Boris in the other, and I have named her in the first
  When I run tapeback voices learn on the second with "Speaker 1=Ann"
  Then no voice is learned, and Ann keeps hers

Scenario: The recording of a note is gone
  Given I have deleted it, and the next one has taken its name
  When I run tapeback voices learn with the older note
  Then it is refused: that is another recording

Scenario: Somebody is heard in her lines who has none of their own
  Given the other side was written down as one person, or a radio plays beside her
  When I run tapeback voices learn NOTE "Speaker 1=Ann"
  Then the note says Ann, and no voice is learned
  And the output names the command that tells the speakers apart, or sends me to another call

Scenario: Another Ann is in the call
  Given the note names Ann by her voice, and Speaker 1 is somebody else
  When I run tapeback voices learn NOTE "Speaker 1=Ann"
  Then Speaker 1 stays in the note, and tapeback says that another voice there goes by Ann

Scenario: A person is known by my own name
  Given the profiles know an Ann, and I have set TAPEBACK_YOUR_NAME=Ann since
  When I process a call with her
  Then my side is Ann, she is Speaker 2, and tapeback says how to give her another name
  When I run tapeback voices learn NOTE "Speaker 2=Ann Smith"
  Then her samples are Ann Smith's, and the next note says so

Scenario: Two people under one name
  Given I processed a call with --with Ann and without diarization, and her colleague said more there
  When I run tapeback voices learn NOTE
  Then no voice is learned, and tapeback says how to make a note that tells them apart

Scenario: The call is named after the person
  Given the recording is called Ann, and so is somebody in it
  When I run tapeback voices learn NOTE "Ann=Ann Smith"
  Then the lines say Ann Smith
  And the link to the recording, the command that runs it again and what was said are as they were

Scenario: I have written something beside the summary
  Given the note has Ann and Boris mixed up, and a line of mine above it, "Ann owes me a call"
  When I run tapeback voices learn NOTE "Ann=Boris" "Boris=Ann"
  Then the lines and the summary have the right names, and my own line is as I wrote it

Scenario: There is a summary
  When I rename a person in a note that has one
  Then the name is put into the summary too, and "Other" where a task is theirs
  And tapeback says how to write it anew: it knows the name only in the form it was typed in
```

On 18 recorded calls the rule of two people refuses none of the 13 names in their notes. With the whole
other side put under one name it takes the 14 calls with one person there, and refuses three of the four
with two; in the fourth the second person says a word.

Tests: `tests/test_voices_renamed.py` and `tests/test_voices_doubts.py`; the bounds,
`tests/test_voice_lessons.py` and `tests/test_voice_learning.py`; the names in the note,
`tests/test_names_in_a_note.py`; what happens to the note and the profiles meanwhile,
`tests/test_voices_meanwhile.py`; what a person has written into the note, `tests/test_own_words.py`.
