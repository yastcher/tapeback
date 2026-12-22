# Keep quiet system audio in stereo transcripts

BACKLOG section 15: the monitor was treated like an acoustic microphone. Its raw RMS
floor of 200 dropped real words already decoded from normalized audio
(`channel.py:41-80`, `pipeline.py:225-268`). The same level over whole seconds could
also report a recording of quiet speech as missing.

Use the existing cutoff unchanged for the microphone and for ordinary system audio.
At a raw RMS of at least 100 (about -50 dBFS), a previously dropped monitor word or
untimed segment also needs overlap with a padded speech interval from the bundled
local Silero detector. The second check uses FFmpeg's existing normalized monitor
file. It does not change transcription inputs or make a new remote call. Check only
the windows a rescue needs. If the detector is unavailable, keep the existing floor,
warn once and finish the note. A word that passes the usual per-word cutoff is
also evidence against a missing monitor even when the enclosing second is quiet.
Do not widen the new check to the live or mono paths.

The floor is grounded in the earlier measurement: most of the lost words were above
-50 dBFS. In an offline run on the tracked synthetic `tests/smoke/speech.wav`,
Whisper tiny decoded all three monitor words even at 4% amplitude (raw word RMS:
121, 172, 122) and main dropped all of them. The three words at 3% measured 91, 129,
82; the fix should retain the supported middle word, not promise the whole line.
The independent detector found speech in both, and none in digital silence, seeded
noise or a continuous 240 Hz hum. This is a check on the diagnosed failure, not a
claim about all voices or all noises.

- Given a stereo recording of quiet speech the backend recognizes, when processing
  it, then the supported quiet words reach the note and it does not say the other
  side was not recorded; speaker diarization is still available on supported backends.
- Given silence or quiet non-speech noise the backend labels as a word, when its raw
  level and speech interval are checked, then the new rule does not retain the guess.
- Given a real word kept from a longer speech segment, when it has been shortened by
  the filter, then the formatter still knows the duration of the original segment.
  The mic's existing crosstalk rule and reporting for truly missing audio stay intact.
