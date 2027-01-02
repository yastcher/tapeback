# Name the other side of a one-on-one call

Status: scope agreed with the maintainer on Dec 26. Decision: [ADR-021](../adr/ADR-021-known-voices-are-named-from-local-voice-profiles.md).

## What changes

- Problem: a person whose voice tapeback does not know yet, or hears over a new service,
  is "Speaker 1", and the name has to be put into the note by hand. The note is what a
  summary and any long-term memory are made from.
- `tapeback start --with NAME` and `tapeback process FILE --with NAME` say who is on the
  other side. `TAPEBACK_OTHER_NAME` is the same for a script that starts tapeback.
- The name goes to a voice, as the voice profiles' names do, before any text does. Which words a
  model hears there, how long they take and what the note leaves out have no say in it: the note
  says the same with the name and without it.
- It goes to the only voice on the other side: one beside which everyone else there has less than
  a twentieth of the speech, the share under which a voice is a fragment and no speaker (ADR-020).
  Everyone else is whoever is not that voice for sure: a cluster of pyannote's that the merge
  joined to it by a lesser likeness than one person's, or dropped, counts as a stranger. On
  recorded one-on-one calls such clusters had 4.4% at most, pieces of the same person's speech; on
  calls with two people there the second had a tenth or more. In a call of a minute or two a few
  seconds over a bad line can be a twentieth: nobody is named then either.
- Whoever says less than that goes unnoticed, a known voice too, and their words stand under the
  name.
- Beside a second voice nobody is named: a declared one-on-one call can still be joined, whose the
  name is cannot be told, and a wrong one passes for a right one in the note and in whatever is
  made from it. They stay "Speaker N", and tapeback says which command names them in the note.
- Without diarization the whole other side takes the name in place of "Other", however many people
  are there. So the option needs no model and no voice profile.
- The name is in the note, or tapeback says why it is not. The finished note is asked, so a name
  cannot get lost in silence on its way there; the reason comes from where the name was withheld.
- A voice the profiles know keeps its own name: a voice reached 0.8 only for its owner,
  while a name given in advance can be wrong.
- The profiles can also know the name given, and the voice there be nothing like theirs: under 0.5
  to every sample. Nobody is named then: somebody else answered, or it is another Anna. The same
  person over a service no sample came from had 0.58 or more, and takes the name. Other voices had
  0.56 at most, and mostly 0.2 to 0.3: between 0.5 and that the name given is believed.
- Nor is anybody named when the voice is likely somebody else's they know: 0.6 or more to them, and
  no nearer to the one known by the name given. It is what a known person sounds like over a new
  service, too far from their samples to be named by them. A stranger comes this near to one of
  ten people known in 0.4% of calls, and is named by hand then.
- `tapeback voices learn` does not add a voice to a person it is nothing like, by the same 0.5: the
  command tapeback prints with the refusal would otherwise put two people into one profile, and
  both would go by its name in every later note. The note takes the name typed all the same, unless
  the one known speaks there too, and tapeback says how to go on: another name, or `voices forget`
  when the voice known is the wrong one. What else becomes of a name typed:
  [whose voice it is](2027-01-02-whose-voice-a-name-is.md). A name in other letters is the same person, so a note that has both Ann and ann is refused
  before it is diarized: which of two voices would be hers nobody can tell.
- The speakers a cloud model labels itself keep its labels, and speech it gave none stays
  "Other". The labels start anew in every upload, about ten minutes of a call, so whose they are
  cannot be told: nobody is named, rather than the wrong person. The live draft, an upload a
  minute, calls that side "Other".
- The recording carries the names of both sides to a `tapeback stop` in another terminal, that
  nobody was named too: the settings there may name other people.

Defaults chosen here: one name (a call of several people needs voices, not a list); no
voice is learned from it (`tapeback voices learn NOTE` does that, and now needs no rename);
status lines, a refusal and the run record never hold the name.

## Acceptance

```gherkin
Scenario: A one-on-one call is named in advance
  Given nobody's voice is known
  When I record with --with Ann and stop with Ctrl+C or from another terminal
  Then the other side of the note is Ann
  And neither the output nor the run record says Ann

Scenario: What is written has no say in who is named
  Given one voice on the other side
  When a model hears other words there, gives them other times or adds a phrase the note leaves out
  Then the note made with --with Ann is the one made without it, with Ann for Speaker 1

Scenario: Someone else joins the call
  Given two voices on the other side, the second with a twentieth of the speech there or more
  When I process the recording with --with Ann
  Then nobody is Ann: they are Speaker 1 and Speaker 2, as without the option
  And tapeback says the name was not used, and how to name them

Scenario: Strangers who say little, or sound a little like her
  Given clusters there that are not surely the voice heard most
  When together they have a twentieth of the speech there or more
  Then nobody is Ann, however the diarizer's scraps were joined
  And tapeback says that some of the speech may be somebody else's

Scenario: Another terminal has names of its own
  Given TAPEBACK_YOUR_NAME or TAPEBACK_OTHER_NAME is set there
  When I stop there a recording started here
  Then each side of the note goes by what it was called here, named or not

Scenario: A cloud model labels the speakers
  Given it gives the beginning of the call no speaker, and labels the rest
  When I process the recording with --with Ann
  Then the beginning is Other, and the voices keep the labels it gave
  And tapeback says the name was not used

Scenario: The voice says otherwise
  Given the voice profiles know the only voice there as Boris
  When I process the recording with --with Ann
  Then the note says Boris, Ann is nowhere in it, and tapeback says the name was not used

Scenario: Somebody else answered
  Given the voice profiles know Ann, and the only voice there is nothing like hers
  When I process the recording with --with Ann
  Then nobody is Ann, and tapeback says the voice is not the one known by that name

Scenario: A known person answers over a new service
  Given the voice profiles know Boris, and the only voice there is likely his, but not surely
  When I process the recording with --with Ann
  Then nobody is Ann, and tapeback says the voice is more like one known by another name

Scenario: Two people of one name
  Given the voice profiles know an Ann who is not in the call, and Speaker 2 is nothing like her
  When I run tapeback voices learn NOTE "Speaker 2=Ann"
  Then the note says Ann, her profile keeps the voice it had, and tapeback says how to go on

Scenario: One name written two ways
  Given nobody is known, and Speaker 1 and Speaker 2 of the note are two people
  When I run tapeback voices learn NOTE "Speaker 1=Ann" "Speaker 2=ann"
  Then the command refuses before it diarizes, and the note and the profiles stay as they were

Scenario: The words of a known voice do not reach the note
  Given the voice profiles know Ann, and she only hums there, or says a word inside a phrase of
  somebody else's
  When I process the recording with --with Ann
  Then tapeback says no line of the note is hers

Scenario: A name the note cannot hold
  When I give --with one of tapeback's own labels, my own name, two names, a full name without
  quotes, or bytes that are not UTF-8
  Then the command refuses before anything is recorded

Scenario: The name is forgotten
  When I type --with --no-summarize
  Then the command refuses, and nothing is recorded or sent

Scenario: A file without two channels
  When I process a mono file with --with Ann, or with TAPEBACK_OTHER_NAME=Ann
  Then the command refuses before transcribing: it cannot tell the sides apart
```

Tests: `tests/test_other_name.py`, `tests/test_speaker_merge.py`; what the voices known say of the
name, `tests/test_voice_profiles.py`, `tests/test_voices_cli.py`; the name in a summary request,
`tests/test_names_in_summary.py`; a cloud model's labels,
`tests/regressions/test_openai_stt_migration.py`; the live draft, `tests/test_live.py`.

## Later

Beside a voice the profiles know by another name the unknown one could take the name: whose else
would it be. Nobody is named there now.

A second source for the same name: the call window's title, where the meeting app puts the
contact's name and the desktop shows titles to other programs. Needs a check on a live
call first.
