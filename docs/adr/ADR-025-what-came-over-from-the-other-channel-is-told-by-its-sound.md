# ADR-025 — What came over from the other channel is told by its sound

**Status:** accepted 2026-12-28, which side spoke decided anew 2027-01-02
(`src/tapeback/_crosstalk.py`, `pipeline.py`).

**Context.** The other side comes out of the loudspeakers into the microphone, and the user's voice
comes back from somebody's loudspeakers there. tapeback went by loudness: a stretch of the
microphone under half the level of the other side was left out. In Whisper's long segments a loud
"yes" drowned; GigaAM's are a sentence each (ADR-024), and the "yes" took the user's sentence along:
of 24 words left out on four recorded calls 23 were the user's own. On the other side nothing was
compared but the diarizer's labels (ADR-023). To a model a copy is not quiet, since loudness is
levelled before it (ADR-006).

**Decision.**
- A copy is the other channel's sound, later. Up to 200 phrases of the call each name the delay at
  which the two channels are most alike, and what most of those around a phrase name is taken. Two
  devices count their samples by clocks of their own: the delay is followed through the call at the
  pace that most of it agrees on, up to 200 parts in a million.
- A phrase is looked at when a word of it stands in the other channel too, at that delay. The way
  the sound took is measured on the phrase and a second around it, and a word goes when the other
  channel's sound, come that way, makes up 0.3 of its own; a word heard as another, when it makes up
  half. When half of a phrase goes, the rest of the words it shares go along. One word of a longer
  phrase is chance.
- Words go, not phrases: an answer given in the same breath stays.
- The microphone is later than the call, up to a second: the loudspeakers, and the words go from the
  microphone.
- The microphone is earlier: the file has its sides apart, or the user's own voice came back. The
  delay cannot tell the two. What tells them is how much of each side stands in the other, by time.
  Loudspeakers play all that the other side says; the network brings back what the user says. With
  92% of the other side in the microphone, and no more of the microphone in the call, it is the
  loudspeakers: up to 0.2 s early the words go from the microphone, and farther than that, where the
  sides of a new recording do not stand, from neither side. With less, from 0.2 to 2.5 s, it is an
  echo, and the words go from the other side.
- What does not tell leaves everything as it is: words said twice can be seen, lost ones cannot.
- The second side is compared with what is left of the first, so nothing goes from both.
- Loudness decides nothing. A leak may be louder than the call, and an answer as quiet as an echo.
- It holds for every speech model whose words have times, with diarization and without. Whisper
  makes words up over silence, so its words are judged by their level first, as before.
- The mic gate, which silences the microphone where the other side is much louder, stays in front
  of it. For GigaAM and Parakeet its bar is 0.13 of the other side's level instead of 0.3, and it
  no longer silences what is merely quiet: these models hear speech alone and make nothing up.
- The output says how many words were left out of which side.
- What is left of an echo under a diarizer's label is told by ADR-023's rule, by words a second.

**Why.**
- Words cannot tell. People repeat each other: "Nice to meet you" and "Nice to meet you too", a
  number read back, "yes, yes, yes". The first version of this rule went by the same words, and by
  which channel had them louder. On 18 recorded calls it took two sentences, and both were the
  user's, said along with the other side; with loudspeakers as loud as the call it left two thirds
  or more of the other side's words under the user.
- The sound can. On those 18 calls, all in a headset, it takes nothing from 90 thousand words, and
  nothing at 176 delays made wrong on purpose: the user's own words that stand on the other side too
  held a fifth of its sound at most.
- With a loudspeaker in a room mixed into 12 pieces of calls, 0.4 to 1.5 m away and 0.3 to 2 times
  as loud as the call, up to 2 of the 144–293 words of the other side stay under the user, and up to
  2 of the user's own are lost. Of an echo through a codec twice, 4 to 30 times quieter than the
  voice, a tenth to a fifth stays, and nothing is lost.
- A delay told who spoke until 2027-01-02, and took an early microphone for the user's echo. With
  the microphone 0.15 to 2.5 s early and loudspeakers, 785 to 1535 of 2904 words of the other side
  went out of twelve pieces of calls; with a microphone whose clock is 50 parts in a million off,
  6201 of 34848 in an hour. Now none do in either, 6 of 2347 copies stay with the microphone up to
  0.15 s early, and after an hour with clocks 100 parts apart as many as with one clock.
- The share tells: 97 to 100% of what the other side said, by time, stood in the microphone beside
  loudspeakers, and 54 to 65% in calls with an echo.
- The gate cost the user their own words. With the lower bar there were 28 more of 2181 on four
  calls. With a microphone four times quieter there were 153 in three minutes instead of 38: the
  rest had lain under the level of silence.

**Consequences.**
- A copy the model misheard from beginning to end stays: 4 to 11 words in two and a half minutes of
  loudspeakers, some of them the user's own.
- An echo that a program there has half suppressed is another sound. The one real echo at hand left
  no word in the text that was the user's, and what it did leave goes with its label (ADR-023).
- A cloud model's text without word times is not compared.
- In a stereo file whose two microphones both hear everybody, all of it stands on the second
  channel, where diarization tells people apart, and nobody is "You".
- An echo stays when the user says nearly all there is to hear, or when it comes back sooner than
  0.2 s. So does a copy in an older recording whose microphone stands more than 0.2 s early.
- The live note compares nothing: it shows each channel as it was heard.

Scenarios: `docs/spec/2026-12-27-speech-models.md`, held by `tests/test_crosstalk.py`.
