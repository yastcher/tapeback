# ADR-025 — What came over from the other channel is told by its sound

**Status:** accepted 2026-12-28, for the loudspeakers alone since 2027-01-02
(`src/tapeback/_crosstalk.py`, `pipeline.py`).

**Context.** The other side comes out of the loudspeakers into the microphone. tapeback went by
loudness: a stretch of the microphone under half the level of the other side was left out. In
Whisper's long segments a loud "yes" drowned; GigaAM's are a sentence each (ADR-024), and the "yes"
took the user's sentence along: of 24 words left out on four recorded calls 23 were the user's own.
To a model a copy is not quiet, since loudness is levelled before it (ADR-006).

**Decision.**
- A copy is the other channel's sound, later. Up to 200 phrases of the call each name the delay at
  which the two channels are most alike, and what most of those around a phrase name is taken. Two
  devices count their samples by clocks of their own: the delay is followed through the call at the
  pace that most of it agrees on, up to 200 parts in a million.
- A phrase is looked at when a word of it stands in the other channel too, at that delay. The way
  the sound took is measured on the phrase and a second around it, and a word goes when the other
  channel's sound, come that way, makes up 0.3 of its own; a word heard as another, when it makes up
  half. When half of a phrase goes, the rest of the words it shares go along, those with
  a tenth of their sound from the other channel: a "yes" with none of it is the user's own. One word
  of a longer phrase is chance.
- Words go, not phrases: an answer given in the same breath stays.
- A word of theirs is one word in the microphone: of two that may be it, the one with more of its
  sound. So the user's "yes" right after theirs stays.
- The microphone is later than the call, up to a second: the loudspeakers, and the words go from the
  microphone.
- The microphone is earlier: the user's own voice came back from somebody's loudspeakers, or
  somebody beside the user is in the call as well, or the file has its sides apart. Loudspeakers play
  all that the other side says: with 92% of it in the microphone, by time, and no more of the
  microphone in the call, up to 0.2 s early it is a device that woke up late, and the words go from
  the microphone. Otherwise nothing goes, from neither side.
- What does not tell leaves everything as it is: words said twice can be seen, lost ones cannot.
- Loudness decides nothing. A leak may be louder than the call, and an answer as quiet as an echo.
- It holds for every speech model whose words have times, with diarization and without. Whisper
  makes words up over silence, so its words are judged by their level first, as before.
- The mic gate, which silences the microphone where the other side is much louder, stays in front
  of it. For GigaAM and Parakeet its bar is 0.13 of the other side's level instead of 0.3, and it
  no longer silences what is merely quiet: these models hear speech alone and make nothing up.
- The output says how many words were left out.

**Why.**
- Words cannot tell. People repeat each other: "Nice to meet you" and "Nice to meet you too", a
  number read back, "yes, yes, yes". The first version of this rule went by the same words, and by
  which channel had them louder. On 18 recorded calls it took two sentences, and both were the
  user's, said along with the other side; with loudspeakers as loud as the call it left two thirds
  or more of the other side's words under the user.
- The sound can. On those 18 calls, all in a headset, it takes nothing from 90 thousand words, and
  nothing at 176 delays made wrong on purpose: the user's own words that stand on the other side too
  held a fifth of its sound at most.
- A word of the user's with none of theirs under it, in one phrase with copies, held 0.06 of their
  sound at most, of 219 words at three loudnesses. So a tenth is enough to go along.
- With a loudspeaker in a room mixed into 12 pieces of calls, 0.4 to 1.5 m away and 0.3 to 2 times
  as loud as the call, up to 6 of the 144–293 words of the other side stay under the user, and up to
  2 of the user's own are lost. So it is with the microphone up to 0.15 s early, and after an hour
  with clocks 100 parts in a million apart.
- The share tells loudspeakers: 97 to 100% of what the other side said, by time, stood in the
  microphone beside them, and 54 to 65% in calls with an echo.
- The gate cost the user their own words. With the lower bar there were 28 more of 2181 on four
  calls. With a microphone four times quieter there were 153 in three minutes instead of 38: the
  rest had lain under the level of silence.
- Nothing tells an echo from somebody beside the user for a whole call at once. The delay, how much
  of each side stands in the other, loudness, and the voice of all that both have were tried, and
  each put somebody's words under another name when two people were at the microphone or in one room.

**Consequences.**
- The user's words that come back from somebody's loudspeakers stand in the note twice, under them
  and under a speaker of the other side, and so do the words of a colleague in the same room.
  Before this decision it was so as well. What was tried and measured is in BACKLOG §42; a label with
  hardly a word of its own is left out by ADR-023's rule.
- A copy the model misheard from beginning to end stays: 4 to 11 words in two and a half minutes of
  loudspeakers, some of them the user's own.
- A cloud model's text without word times is not compared.
- In a stereo file whose two microphones both hear everybody, all of it stands on the second
  channel, where diarization tells people apart, and nobody is "You".
- In an older recording whose microphone stands more than 0.2 s early, what came out of the
  loudspeakers stays.
- The live note compares nothing: it shows each channel as it was heard.

Scenarios: `docs/spec/2026-12-27-speech-models.md`, held by `tests/test_crosstalk.py` and
`tests/test_crosstalk_bounds.py`.
