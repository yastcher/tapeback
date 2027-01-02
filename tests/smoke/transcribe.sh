#!/usr/bin/env bash
# Transcribe and diarize two short recordings with the INSTALLED tapeback, the way it runs
# after `tapeback start`: the speech model nobody chose and Whisper, each in its process, the
# diarizer's engine and voice model, the note.
#
#     tests/smoke/transcribe.sh
#
# Run by the packaging stands once the package is installed. `tapeback --version` and
# `tapeback status` import tapeback but never decode audio or load a model, and the
# 0.9.9 stands passed over a PyAV release that broke exactly that. The stands resolve
# dependencies the way users get them, not from uv.lock, so this is where such a
# release shows up first.
#
# speech.wav, made with espeak-ng 1.52 at 16 kHz: the mic (left) says "Good afternoon.
# Let us review the budget.", then the monitor (right) "Good morning everyone.". Both
# are phrases tiny hears with confidence. A doubtful one sends Whisper into sampling
# at higher temperatures, and the line changes from run to run: "Hello world." came
# out as "Hello, where else?" in one container and "Thedogware, LLMv3," in the next.
#
# two-people.flac, made with flite 2.2, is a woman (slt) and then a man (rms) in one
# channel. Each speaks for about seven seconds, since a shorter speech gets no voice and
# would leave the voice model out. Two espeak voices would not do: the engine hears one
# synthesizer, one person. The phrases asked for below are ones even tiny is sure of; "The report
# is ready" came out of it as "three part is ready" in the Arch container.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
vault="$(mktemp -d)"

# `process FILE NOTE [OPTION...]`, on the CPU: the stands have no GPU.
process() {
  local file="$1" note="$2"
  shift 2
  TAPEBACK_VAULT_PATH="$vault" TAPEBACK_DEVICE=cpu \
    tapeback process "$here/$file" --name "$note" --no-summarize "$@" 2>&1 |
    tee "$vault/$note.log"
  cat "$vault/meetings/$note.md"
  # Without the voice model the note is the same, and only the output says so.
  if grep "^Warning: speakers are not" "$vault/$note.log"; then
    echo "smoke: a model of the diarizer's did not run" >&2
    exit 1
  fi
}

# `says NOTE SPEAKER WORDS`: the note has a line of that speaker with those words. Words rather
# than the exact line: tiny hears "Go after noon, let us review the budget.", and the stands
# follow dependency releases. None is a word Whisper invents over silence.
says() {
  grep -qiE "\*\*$2:\*\* .*$3" "$vault/meetings/$1.md" ||
    { echo "smoke: no line of $2 with '$3' in $1" >&2; exit 1; }
}

# One phrase per channel, under the speaker that channel belongs to: both transcriptions
# ran and reached the note. The Whisper is the smallest: the question is whether the installed
# stack runs at all, not how well it hears.
process speech.wav default
process speech.wav whisper --model tiny
for note in default whisper; do
  says "$note" You budget
  says "$note" "Speaker 1" "good morning"
done
grep -H "^stt_model:" "$vault"/meetings/*.md
grep -qx "stt_model: gigaam-v4" "$vault/meetings/default.md"
echo "smoke: both channels transcribed, with the default model and with Whisper"

process two-people.flac two-people
says two-people "Speaker 1" "go through the numbers"
says two-people "Speaker 2" "plan for next week"
echo "smoke: two people told apart"
