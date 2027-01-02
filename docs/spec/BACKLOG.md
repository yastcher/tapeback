# Backlog

Items that need design work rather than a patch. Each says what is known, what is not,
and why it is not simply done.

---

## Why runs used to stall with no way out

Every stall we chased had the same shape: **a resource was quietly taken away, and the
tool kept trying anyway.** Not one of them raised an error. Recording them together
because the shape, not the specific cause, is what generalises.

| what was removed | how it showed | how it was detectable | escape |
|---|---|---|---|
| GPU power budget (50 W → 5 W, clocks 300 MHz) | 25x slower; a 15-minute job ran 2h17m | `clocks_event_reasons` thermal bits set **at idle**, where a healthy card reports only `GpuIdle` | idle ~451 s; after chassis saturation >900 s |
| GPU entirely (CUDA OOM leaked the allocation) | next stage found 95 MiB free and silently used CPU | `memory.free` collapsed and never recovered | process exit only |
| GPU silently (CPU fallback) | ~10x slower, output identical | nothing — the warning scrolled past | — |
| RAM (channel arrays + other apps) | swap thrash; CPU I/O-bound, everything crawls | `si`/`so` in vmstat, available MB | free memory |
| GPU throughput (encoder doing 15x redundant work) | RTF 0.37x, looked like "the model is slow" | nothing observable — it was a config semantics bug | — |

### What the shape implies

1. **Measure the resource, not just the outcome.** "Transcription is slow" is
   indistinguishable between a clamped card, a CPU fallback, and a bad setting. Clocks,
   power limit, free VRAM and free RAM tell them apart; elapsed time does not.
2. **Have a floor, and change strategy at it rather than persisting.** A clamped GPU is
   ~8x slower than the CPU, so waiting it out was strictly the wrong move. The general
   rule: when the resource drops below the point where the alternative wins, take the
   alternative.
3. **Make degradation loud.** Every one of these was survivable; what made them
   expensive was that a degraded run looked exactly like a healthy one.

### What is already implemented

Clamp detection with CPU fallback, pre-flight VRAM floor, process isolation, per-stage
GPU telemetry, positive device reporting, progress percentage, run records, bounded
channel memory. See CHANGELOG 0.9.8; the decisions are ADR-003 to ADR-005 in `docs/adr/`.

---

## 1. Progress-rate watchdog

**Why.** Every guard so far is a *pre-flight* check: it looks once, before the work.
Nothing notices a collapse that happens mid-run — the clamp can latch after transcription
has started, and the current design will ride it to the end of the channel.

**The idea.** We now emit progress (`transcribe monitor: 40% (2:31 / 6:18)`), so a live
real-time factor is available for free. Establish a baseline from the first minute, and
if the rate falls below some fraction of it for a sustained window, act: report loudly,
and optionally restart the channel on CPU (cheap now that the worker is a separate
process and partial results survive).

**Why it is not done.** Choosing the thresholds needs data we do not have. A rate drop is
not always pathological — a dense passage genuinely decodes slower than silence, and the
temperature ladder makes per-window cost vary by up to 6x legitimately. Acting on noise
would abandon a healthy GPU for a slower CPU. Wants: a distribution of per-minute RTF
across a set of real recordings, then a threshold with a false-positive rate one can
state.

**Attractive because** it is the one guard that generalises past NVIDIA — it needs no
vendor telemetry at all, only our own progress numbers.

---

## 2. Resource guards beyond this laptop

Everything implemented reads `nvidia-smi`. Where that is absent the code degrades to "no
answer, do not block", which is right but blind.

- **Other NVIDIA machines.** Desktops rarely see an EC clamp, but power limits, driver
  throttling and shared-GPU contention all produce the same shape. The existing
  bit-mask logic should carry over; unverified on any card but a GTX 1650 Ti Mobile.
- **AMD / Intel GPUs.** `rocm-smi` / `intel_gpu_top` expose comparable counters. The
  `_gpu.py` seam is one function (`query_nvidia_smi`) plus a parser, so a second backend
  is small — but untestable without the hardware.
- **Apple Silicon.** No CUDA path at all; faster-whisper runs CPU-only. The thermal
  story is different and probably needs nothing.
- **Containers and cloud.** `nvidia-smi` may report the *host* while a cgroup limits us
  to less. Free-RAM checks read the host too, so `min_free_vram_mib` and any future RAM
  guard would be measuring the wrong number. Reading `/sys/fs/cgroup/memory.max` when
  present is the fix.

**Why it is not done.** None of it is verifiable here. Shipping a code path for hardware
one cannot test is how the `int8_float16`-on-CPU crash got in — the fallback existed but
had never actually run.

---

## 3. `loudnorm` is our own worst thermal contributor

**Measured 2026-08-06**, same 16-minute recording, each variant after a cooldown:

| filter | time | CPU package start → peak |
|---|---|---|
| `loudnorm` (current) | **39 s** | 85 → **94 °C** |
| `dynaudnorm` | **1 s** | 86 → 86 °C |
| `speechnorm` | 1 s | 93 → 93 °C |
| none (resample only) | 3 s | 92 → 93 °C |

So the whole cost of the `split` stage is `loudnorm`, and it is also the entirety of
tapeback's own contribution to chassis heat — 9 °C on top of whatever the desktop is
already doing, immediately before the GPU is asked to work.

**Thread limiting was tried and does nothing.**

| variant | time | peak | ffmpeg CPU |
|---|---|---|---|
| baseline | 37.0 s | 94 °C | 96 % |
| `-filter_threads 1` | 36.0 s | 95 °C | 99 % |
| `-threads 1 -filter_threads 1` | 38.0 s | 94 °C | 99 % |

ffmpeg uses ~96-99 % — one core — even though the graph asks for two `loudnorm` chains;
it interleaves them on a single thread rather than running them in parallel. There is no
load to spread, so "spread it thinner" is not an available move. Only doing *less work*
is.

### The A/B was run — quality is equivalent except on one axis

Three recordings, both channels, 6 minutes sampled from across each (3x2-minute slices),
rendered through the production filter chain and transcribed with everything else fixed
(large-v3-turbo, int8, CPU, glossary on).

| set | hallu | rep-w | rep-p | low-conf % | punct/1k | terms | chars |
|---|---|---|---|---|---|---|---|
| mon / loudnorm | 1 | 1 | 1 | 1.3 | 248 | 4/19 | 4061 |
| mon / dynaudnorm | 1 | 1 | 1 | 1.3 | 254 | 4/19 | 4143 |
| mic / loudnorm | 0 | 1 | **3** | **11.5** | **140** | 10/19 | 4208 |
| mic / dynaudnorm | 0 | 1 | **0** | **10.1** | **92** | 9/19 | 4362 |

**Monitor channel: identical.** Every metric matches; the punctuation difference
(248 vs 254) is noise.

**Mic channel — the quiet one normalisation exists for:** `dynaudnorm` is *better* on
recognition confidence (10.1 % vs 11.5 % low-confidence words) and on phrase loops
(0 vs 3), level on hallucinations, and one term behind out of nineteen — noise at this
sample size.

**The one real difference is punctuation on the quiet channel: 92 against 140 per 1000
words.** That is the same axis on which `large-v3` beat turbo in stage 3a, and the axis
the metric suite was originally blind to — it was found by reading, not measuring. A
third less punctuation is probably not noise.

### The default stays: ADR-006

**Worth doing instead:** make it a setting (`TAPEBACK_NORMALISATION=loudnorm |
dynaudnorm | none`) keeping `loudnorm` as the default, so a hot or weak machine can take
the cheap path deliberately without changing anyone else's output.

### Caveats on the measurement

- **Timings from that run are void.** The machine was thrashing swap throughout —
  load 10–18, 33–38 % iowait, the worker sometimes at 0.4 % CPU. Transcript *text* is
  deterministic with respect to the audio, so the quality columns stand; RTF does not.
- Small sample: 3 recordings x 6 minutes per side.
- **Silence gating was not reproduced.** In production the mic channel is zeroed where
  the user is only listening, before transcription; these clips were ungated, so Whisper
  saw more silence than it really would. The gate measures the *pre*-normalisation
  signal (`SILENCE_RMS_THRESHOLD` on raw channels), so it is unaffected by the filter
  choice either way — but the real quiet-channel behaviour is gentler than this test.

---

## 4. Mid-channel resume

Resuming part-way through a channel needs `clip_timestamps`, which faster-whisper
documents as ignoring `vad_filter`. VAD is half of why the silence hallucinations went
away, so that trade is bad as stated.

**The way round it** is to run the VAD ourselves (`faster_whisper.vad.get_speech_timestamps`),
drop the chunks already transcribed, and pass the remainder as `clip_timestamps` — same
VAD output, just filtered. Plausible, but the timestamp restoration path differs when
clip timestamps are supplied and would need verifying against a known-good transcript.

Worth doing only if long single-channel runs stay common. With the current speed a
channel is minutes, so the payoff is smaller than it was.

---

## 5. Personal glossary

`TAPEBACK_HOTWORDS` replaces the shipped list wholesale. Two things are missing:

- **Adding** to the default rather than replacing it (`TAPEBACK_HOTWORDS_EXTRA`), so a
  user keeps upstream improvements while adding their own vocabulary.
- **Harvesting candidates** from accumulated transcripts — proper nouns and acronyms by
  frequency, terms appearing in several spellings. Done by hand once; the method worked
  (it found `RabbitMQ`/`RebitMQ`, `LayoutLMv3` as "Layout MV3", `Qwen` as "QVN") and
  belongs in a script beside `bench_transcribe.py`.

**Constraint that makes this fiddly:** faster-whisper silently truncates hotwords past
`max_length // 2 - 1` = 223 tokens. A merged default-plus-personal list can exceed that
without warning, so whatever is built has to measure and refuse rather than truncate.

---

## 6. Diarization: quality, and models to choose from

Found by the 0.9.9 pre-release QA; full numbers in `2026-10-06-diarization.md`. In
short: pyannote reports the real speakers plus a small third cluster; the spectral
merge of real speakers is too weak a signal to rely on; diarization ran at roughly the
recording's length because it met the thermal clamp with no check, no telemetry and
warnings that bypassed the run record. 0.9.9 fixed only the bridging defect; the clamp
check, the telemetry and the warnings came on 2026-10-16. The rest belongs with
pluggable diarization models, chosen from a bench table. Now (2026-11-23): pyannote's
voice embeddings replaced the spectral merge (ADR-020); the bench and the pluggable
models remain. Now (2026-12-26): Nemotron is the default and pyannote an option (ADR-023).
The meetings with a known speaker for every word are what to measure the next engine on; a
bench script that builds them from public recordings remains.

Measured on 2026-10-16 with a recording of about an hour, before that check: the clamp
latched three minutes into the first channel's transcription and held for the next
90 minutes, idle CPU-only stages included. Diarization ran clamped for 3522 s, 1.20x
the recording. A check made before a stage cannot see a clamp that latches during it.

---

## 7. Found 2026-10-15, not fixed yet

- **The tray dies on Python 3.15.** `dbus_next/service.py:9` imports
  `typing.no_type_check_decorator`, which CPython 3.15 removed (gh-133601). dbus-next's
  last release is 0.2.3 (2021); `dbus-fast` is the maintained fork. All 43 pytest
  warnings are this one deprecation, so `filterwarnings = ["error"]` would need exactly
  one filter until the move. Python 3.15 in CI: not yet (decided 2026-10-15).
- **Packaging resolves dependencies at build time and lets extras rewrite the base.**
  The AUR and `.deb` venvs are not built from `uv.lock`, the extras' scriptlets pip into
  the pacman-owned `/opt/tapeback`, and the AUR venv borrows undeclared system
  packages through `--system-site-packages`. Redesign undecided: build from the lock,
  or create the venv in `post_install`.
- **A note can open with Speaker 2.** Labels are numbered as diarization assigns them
  (`diarizer.py:384`), before the formatter leaves out hums and guesses under a second,
  so one that carried a new voice first takes "Speaker 1" with it. Numbering by first
  appearance in the note would fix it.
- The setup and local-LLM work and the defects it turned up: `2026-10-15-setup-and-local-llm.md`.

## 8. Found 2026-10-16: the new default LLM models

- **They all reason by default, and nothing measures it.** anthropic thinks
  adaptively, gemini 3 cannot turn thinking off, groq's `openai/gpt-oss-120b` always
  reasons, `deepseek-flash` thinks by default, openai's `reasoning_effort` defaults to
  medium: slower and costlier than the old defaults. On anthropic the thinking shares
  `max_tokens=4096` (`_llm.py:275`), so a long meeting can cut the JSON off, and the
  parse retry (`summarizer.py:161`) resends the whole transcript under the same cap.
  No test or QA step summarizes through a live vendor (the e2e suite passes
  `--no-summarize`): one `tapeback summarize` per provider on a long note is the check.
- **qwen's address is moving.** Alibaba tells Singapore users to move from
  `dashscope-intl.aliyuncs.com` to
  `https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`. The
  workspace id is the user's, so it cannot be a constant in `const.py`. No retirement
  date for the old host is given.
- **The data policy of OpenRouter's free models is unknown.** Their model data has
  no policy fields, and a free model may keep or train on prompts
  (`poolside/laguna-s-2.1` says it trains on inputs). The README warns; the default's
  own policy is not checked. The free tier allows 50 requests a day.

## 9. Found 2026-10-16: the local LLM

- **`-ngl 99` switches llama.cpp's `--fit` off.** With an explicit layer count, fit
  only warns, and a model that does not fit fails to load instead of leaving layers on
  the CPU; `auto` keeps a 1 GiB margin, which on a 4 GB card may move layers off the
  GPU. A row for the bench, not a guess.
- **JSON from the local model is not enforced.** llama-server enforces
  `response_format` only with a non-empty schema; `json_object` alone is ignored for
  this model's template. Measured earlier outside this repo, Qwen3.5-4B with thinking
  off answered valid JSON 10 times in 10 under a `json_schema` grammar, and without
  bounds on arrays and strings a 4B model looped to its token limit. The JSON retry it
  would spare reprocesses the whole transcript: its system prompt differs, so nothing
  is reused. The bench's "valid JSON on the first try" column decides.
- **The local request sets no `max_tokens` and no temperature, and ignores
  `finish_reason`.** The server's default temperature is 0.8, and a truncated answer
  reads as "not JSON" and costs a second full pass. For the bench.
- **Halving the context frees little for the default model.** Qwen3.5-4B is hybrid:
  measured earlier, it took 3090 MiB at a 12288-token context, and 24576 ran on the
  same card, while 8192 tokens do not hold an hour of Russian. An out-of-memory more
  likely means another program holds the card, so the message reports free VRAM; the
  halving stays for other models a user names.
- **The summary's clamp wait may be held up by tapeback's own CUDA context.** On a
  shorter meeting the clamp cleared by itself between transcription and
  diarization, when no process held a CUDA context. After diarization the main
  process kept torch's 106 MiB context, and the clamp held through the whole 600 s
  wait (64-72 °C, 300 MHz) and the summary after it. One run, so a correlation; if it
  holds, diarization in a worker process of its own, as transcription runs, would let
  the card idle before the summary.
- **A local summary on the CPU was ruled out on the test machine**: the model needs
  2.7 GB of RAM where about 2.3 GB are free. A summary deferred to a cooler moment
  (`summary: pending`, `tapeback summarize --pending`) stays open, if the wait for
  the clamp (spec, defect 7) proves too long in practice.
- **Vulkan against CUDA on a GTX 1650 Ti is not measured on the same input.** Each
  build was run once, on different prompts (spec, "The convenient package"). The
  `.deb` carries the Vulkan build for its reach (Ubuntu 22.04+, 30 MB).
- **The pinned GGUF's Hugging Face scan reads "safe" with the code PAIT-GGUF-100**,
  whose meaning is not public. Its chat template differs from Qwen's in two places: the
  tool-call arguments and the thinking default.
- **`tests/fixtures.py` is over the 500-line limit** (`wc -l tests/fixtures.py`). AGENTS.md keeps every
  fixture there, so a split needs a decision on the layout first.
- **The diarize, tray and cuda companions never run on a stand.** They are built, and
  released as `.deb`s, but only `tapeback-llm-local` (with `tapeback-llm`) is installed
  and run.

## 10. Found 2026-10-17

- **The security review was not rerun for three new outbound paths.** The 2026-08-07
  review (`done/2026-08-07-security-review.md`) asks for a rerun whenever a call that
  leaves the machine is added. Since then remote STT uploads audio, `openai_compatible`
  sends the transcript to an address the user gives, and `local` downloads its model
  from Hugging Face.

## 11. Found 2026-10-28: two of the three remote STT models shut down on 2027-02-26

- The [file migration](2026-12-21-openai-transcription-default.md) defaults to
  `gpt-transcribe` for users who opt into OpenAI. Explicit `whisper-1` and
  `gpt-4o-transcribe-diarize` remain pinned and warn about the 2027-02-26 shutdown.
- Still open: word alignment or speaker labels for cloud text. `gpt-transcribe`
  returns neither, and adding Realtime would not restore them. Use local
  Whisper and diarization for now.
- Found 2026-12-27, not planned: `gpt-4o-transcribe-diarize` letters its speakers anew in every
  upload, and `_stt_openai_chunks` joins them by letter, so ten minutes into a call "Speaker 1"
  can be somebody else. Voice samples in the request (`known_speaker_references`) would match
  them, for the two months the model has left.
- Found 2026-12-27, not planned: `whisper-1` gives the times of words beside its phrases, and
  tapeback does not read them: `_segments_from_verbose` looks for them inside the phrases, where
  the API does not put them. They would tell apart two people who share a phrase, but they
  [stray from the phrases](https://community.openai.com/t/707497) by up to a second and a half,
  into a pause or another's turn. Read that way, made-up calls lost short answers and swapped
  lines that the phrases alone keep.
- Found 2026-12-27, not planned: on the microphone a phrase without times of words is judged
  between the middles of its pauses (`filter_mic_segments`), so half of the other side's
  question counts against a short answer after it, and the answer is dropped as an echo. Cut at
  the edges of the pauses, it is kept: the user's phrases lost fall from 6 % to 2 % on recorded
  calls, though a little more echo stays. Only the two models above give such phrases, and they
  have two months left.

## 12. Found 2026-10-28, while turning warnings into errors

- **The python-dotenv leak is filtered, not fixed.** Up to 1.2.4, `set_key` leaves the
  `.env` open when it cannot create its temporary file; fixed upstream in 6a49d6d8,
  unreleased. When a release carries it, raise the bound in `pyproject.toml` and drop
  its two `filterwarnings` lines.

## 13. Found 2026-10-30, while setting up mutation testing

- **The transcription worker may load torch for nothing.** `ctranslate2/__init__.py`
  imports its converters, and `ctranslate2/specs/model_spec.py` tries `import torch`:
  where the diarize extra is installed, every process that imports faster-whisper loads
  torch, several hundred MB, though transcription never uses it. Not measured in the
  worker yet: compare the worker's peak RSS with torch installed and with its import
  blocked (a `sys.meta_path` finder in `_worker.py`) before changing anything. Every
  pytest process loads torch the same way: collecting
  `tests/regressions/test_bench_measures_its_own_grid.py` loads the bench, which imports
  the transcriber.
- **A FIFO as the user's settings file becomes a plain file holding all it served.**
  Needs a decision. pydantic-settings reads a FIFO env file, but `_user_env` asks
  `Path.is_file()`, which is false for one: `tapeback setup` reports the values it
  serves as defaults, and its first write (`set_key`, then `os.replace`) leaves a
  regular file with every line the FIFO gave, `TAPEBACK_HF_TOKEN` included. Refuse a
  file that is not regular, or read it and never write it; a mutant of `write` that only
  a FIFO tells apart survives until then.
- **A pause longer than half its segment goes unfound when the monitor is silent.**
  Needs a decision. `_find_pauses` sets the silence level from the segment's median
  energy, so 0.5 s of speech, 2 s of silence and 0.5 s of speech put the median in the
  silence and nothing is split; a loud monitor during the pause still finds it.

## 14. Found 2026-11-16, in a Zoom call whose other side was not recorded

- **A recording started from the tray is not told that the other side is missing.** A
  meeting app that plays to an output other than the recorded one leaves the monitor
  digitally silent. `tapeback start` warns in the terminal (`_monitor_watch.py`: the app
  and the command that moves it, or silence alone after a longer wait), the note says so,
  and diarization is skipped; the tray runs no watch, and has only its tooltip and icon to
  say it with. Planned 2027-01-02: a desktop notification that stays until it is closed,
  since a desktop may hide a usual one during a full-screen call, and that gives way to
  "hears them again" once the sound is back. Needs a decision: whether to record the
  meeting app's own stream or every output's monitor (the latter also takes music and
  notifications). Same class as §12: one side lost, the user not told.

## 15. Found 2026-11-21, surveying diarization on real notes

- A quiet monitor lost up to two words in five before diarization in the measured
  notes. The mic's fixed cutoff also applied to the monitor. The fix and its
  limits are in [Keep quiet system audio](2026-12-21-quiet-system-audio.md).

## 16. Found 2026-11-22, reviewing the release QA

- **The mutation ratchet can pass with a survivor uncounted.** Under the memory cap
  `scripts/mutation.sh` sets, the kernel kills the scope's largest process, not
  necessarily the mutant that grew; mutmut records any worker killed by a signal as a
  segfault, which counts as killed, and a starved worker as a timeout. Nothing runs those
  mutants again alone, so a survivor among them leaves the ratchet green. The workers'
  count is a constant too, so a cap above the memory actually free protects nothing.
  Owed without a decision: after the run, `mutmut run <names>` for each timeout and
  segfault, one at a time, then export again; size `--max-children` from `free -m`.
  Measured 2026-11-24: one tree gave 8 timeouts in a run and 10 in the next; run alone,
  the two new ones were a worker that crashed under load, killed when rerun, and a loop
  that never ends.
- **No static analysis runs anywhere.** Neither the gate nor CI runs Semgrep or CodeQL,
  and nothing audits `uv.lock` for known vulnerabilities. Owed: a Semgrep step in the gate
  and CI (`p/python`, `p/github-actions`), a CodeQL workflow, and a lockfile audit
  (pip-audit over `uv.lock`, an accepted finding listed with its date). Needs a decision:
  the audit reads a vulnerability database over the network, and the gate otherwise runs
  without one.

## 17. Found 2026-11-24, diarizing a batch of recorded calls on the test laptop

- **A quiet CPU beats moving diarization to the CPU.** On the test laptop (4 GB Turing
  GPU) the embedded controller clamps the GPU on the combined heat of both chips, so a
  CPU stage running beside the GPU keeps it clamped. With the CPU capped (no turbo, 15/25 W)
  and the GPU's clock locked at 1050 MHz, the GPU stayed unclamped and diarized a
  long call in under a tenth of the time the CPU took. ADR-004 sends a
  clamped stage to the CPU; for diarization, keeping the CPU idle while the GPU works, and
  waiting out a clamp instead of fleeing it, may finish sooner. Needs a decision, from a
  measurement of both policies on the same recordings; the caps need root, so tapeback
  can only document them, not apply them.


## 18. Found 2026-11-24, naming known voices (ADR-021)

Now (2026-12-26): the first point is pyannote's alone. Nemotron keeps everyone who spoke
(ADR-023), and a mono file joins one person's labels, still without names.

- **A participant under a twentieth of the speech loses their words** (ADR-020) even
  when a profile knows the voice: the voice merge drops the fragment before naming sees
  it. Naming could run first and keep a fragment that is clearly a known person.
- **Mono recordings, a remote STT backend's own speakers and the live note get no
  names.** The mono path does no voice merge, and the live note does not diarize.

## 19. Found 2026-11-25, reprocessing a recorded call on the test laptop

Now (2026-12-26): what is said of diarization here is pyannote's, an option since ADR-023.
Nemotron loads the card for half a minute an hour and does the hour in three on the CPU.

- **The clamp latches inside diarization and holds to its end.** The check runs once, as
  a stage starts (ADR-004). The embedded controller latched about a minute into
  diarization's GPU load and releases only after minutes of idle, which pyannote's
  embedding loop never gives: it submits each batch as the previous one returns. On a
  recording of about 47 minutes the first 64 of 264 embedding batches took under a second
  each and every later one 10–12 s, so the stage took 2360 s instead of about four
  minutes. A second run of the same recording latched within half a minute, and the latch
  held while the GPU cooled from 82 to 76 °C (P8, 300 MHz SM, 405 MHz memory, reasons
  0x24).
- **A CPU stage just before it heats the machine.** Both runs moved the mic channel's
  transcription to the CPU, 300 s on three to four cores, right before diarization. The
  clamp check reads only the thermal bit (`_gpu.py`), which the driver also sets for its
  ordinary slowdown at the card's 87 °C target; the latch alone comes with P8 and the
  minimum clocks. Telemetry flagged 37% of the transcription samples, where a latch
  through the mic channel would flag over half, so the mic most likely fled the driver's
  slowdown, not the latch.
- **Moving diarization to the CPU buys nothing here.** In the run records diarization on
  the CPU took 0.9–1.3x the recording's length and on a clamped GPU 0.7–1.0x; the same
  recording took 2616 s on the CPU and 2360 s on the clamped GPU (`Diarization: … on` and
  `Stage 'diarize' took` in the run records). ADR-004's premise, a CPU faster than a
  clamped GPU, holds for Whisper only; see §17.
- **Diarization can see the latch while it runs.** Its embedding batches are uniform (32
  windows of 10 s), so the latch is a tenfold step in batch time, read in the hook
  pyannote calls after every batch, without the noise that keeps §1 from Whisper. The
  hook runs between batches, so a pause in it leaves the GPU without kernels; whether the
  controller counts a loaded CUDA context as idle is not measured.
- **The run record cannot say why a channel left the GPU.** The transcription worker
  reports its device choice to stderr (`_whisper.py`), which `_isolated.py` does not
  capture. Telemetry's "throttled" counts the power cap (0x4) with the thermal bits, so
  "throttled 100%" does not tell a latch from ordinary power limiting, and the P-state is
  not recorded.
- **To measure before choosing a policy:** time to the latch for diarization from a cool
  start and right after a CPU stage; release time while pyannote holds its CUDA context
  against a released one; then, on the same recordings, the current order against
  diarization first (it needs only the monitor channel) and against a pause in the hook
  until the latch clears.
- **Words at a change of remote speaker go to the neighbour.** With the two remote voices
  told apart (ADR-020), what remains wrong is mostly at their boundaries: the first words
  of a turn under the previous speaker, an acknowledgment under the person who was
  talking. pyannote places a switch up to a second late, and `_fold_short_runs` gives a
  run under a second to the previous speaker. Owed before changing the rule: the switches
  checked against word timestamps.
- **A reaction prints before what it answers.** A Whisper segment can span a long silence
  of its channel, 16 s in one case; the line keeps the segment's start, so a reply to the
  other side lands above that side's line. Cutting a line at a long gap between its words
  would restore the order; the threshold wants measuring, since the 1 s pause cut already
  splits some sentences.

## 20. Found 2026-12-09, removing the source a recorder records

- **A recorder whose source disappears keeps running and records another source.** On
  PulseAudio 17 a `parecord` recording a null sink's monitor by name did not exit when the
  sink was unloaded: its stream moved to the default source, the microphone
  (`pactl load-module module-null-sink`, `parecord --device=<sink>.monitor`, `pactl
  unload-module`, then `pactl list short source-outputs`). In a meeting, a headset or an
  HDMI or Bluetooth output that goes away would put the user's own voice into the monitor
  channel, and nothing in the note would say so. PipeWire 1.0.5 and 1.4.2 move the stream
  the same way (measured 2026-12-31). Owed: notice the move (the stream's source against
  the device the recorder was given) and decide whether that channel stops or warns.
- So a recorder dies when it is killed or the sound server restarts, not when a device
  goes away: a fix for a dead recorder does not cover this case.

## 21. Found 2027-01-01, reviewing the fixes for 0.12.0

- **The tray does not show a recording begun elsewhere while it runs.** It looks for one when it
  is run (`TrayApp._find_recording`), and not again: idle, it offers Start, which is refused.
  0.12.0 did the same. Owed: a decision whether it shows whatever this machine records.
- **Who records, and which stop has claimed a recording, are told by pid alone.** After a power
  cut another program may have that pid. A tray that got the pid of the one before it takes its
  recording for its own and restarts the recorders, with no click; and a claim held by a stranger's
  pid refuses every stop ("already being stopped"). 0.12.0 did the same. A Stop in the tray that
  fails after its claim holds it too: the tray shows the recording until it is quit, where 0.12.0
  went idle and could begin the next. Owed: the birth beside `owner` and `stopping`
  (`_session.born`), and a claim given back by a stop that fails.
- **A summary keeps the labels it was made from.** When the speakers are named while it is being
  made, in the editor or by `voices learn`, the transcript says Anna and the summary Speaker 1, until
  `tapeback summarize` writes it anew. Owed, if it gets in the way: rename in the summary what was
  renamed in the note since, told by the lines' times (`summarizer.put_summary`).
- **A Ctrl+C in the first microseconds of a recording is only "Aborted!".** Nothing catches it
  between the return of `Recorder.start` and the `try` of `cli.start`: the recording goes on with
  nobody at it, and `tapeback status` tells of it. In 0.12.0 that lasted up to the first look.
  Owed: a handler of SIGINT the loop asks, in place of an exception between any two lines.

## 22. Found 2026-12-26, choosing Nemotron for diarization (ADR-023)

- **The diarizer hears a room better before its loudness is levelled.** On three AMI meetings
  14–23% of the speech went to the wrong person instead of 17–24%, and all six rooms tried
  were better or the same (`2026-12-26-nemotron-diarization.md`). It is given the 16 kHz files
  made for Whisper, which `loudnorm` has been through; a file of its own costs half a second
  of ffmpeg for 16 minutes. Calls were not compared, and a quiet one may lose by it.
- **An integrated graphics card is not used.** The engine reaches one through Vulkan too, but
  none could be measured here, and the CPU does an hour in three minutes.
- **Diarization on the GPU is measured on one card**, a GTX 1650 Ti. Any other failure falls
  back to the CPU and is quoted in the output; what users report there comes here.

## 23. Found 2026-12-26: a reply under a second was dropped. Fixed 2026-12-27

What a note leaves out now, and the counts behind the rule: `2026-12-27-speech-models.md`.

## 24. Found 2026-12-26: under half of the tests cross a real boundary, and nothing measures it

Counted once by Python's audit events, test by test: a quarter of them start a process or open a
socket, a fifth more work with files, and the rest call functions alone. The aim is seven in ten
crossing one. Open: a check with a floor that only rises, as coverage has.

## 25. Found 2026-12-26, looking at mutants no test caught

- **A mono file never has the two channels its path still looks for.** `process_file` sends every
  stereo WAV the other way by the same check, so `_maybe_diarize_segments` gets no stereo source,
  and `identify_user_speaker` and what `assign_speakers` does with `user_speaker` and `stereo_wav`
  run in tests alone. They can go, with those tests, in a refactoring of their own.

## 26. Found 2026-12-26: a session folder outlives its note. Fixed 2027-01-02

The command that makes the note takes the folder and removes it: `2027-01-02-what-a-stop-leaves.md`.
Open: the folders of 0.12.0 and older. Their note may have been made by hand from `stereo.wav`, so
nothing lists them, 1.6 GB an hour each. `tapeback status` could name those whose recording lies in
the vault byte for byte.

## 27. Found 2026-12-27: the silence filter judges the other side word by word

`channel.filter_silent_segments` drops a silent word out of a segment that is loud as a whole. On the
microphone that takes out the other side heard through it, which is told by its sound as well (ADR-025).
On the other side the check can only catch what Whisper invented; on recorded calls it
dropped 0.6% of the words there, and Whisper was sure of four in five of these: it had timed them into
a pause. Whole segments of a cloud model are kept or dropped whole, and the words of GigaAM and Parakeet
are not judged so since 2026-12-28 (spec of 2026-12-27, decision 11). Open: do the same for local
Whisper, once it is measured how many invented words would come back; and spare its phrases on the
microphone the comparison by loudness (`filter_mic_segments`), by which a loud "yes" takes a short one
along.

## 28. Found 2026-12-27: a space between every two words where the language has none

Local Whisper gives Chinese, Japanese, Thai and a few more languages in pieces without a space before
them, and a stereo note joins the pieces with one (`filter_silent_segments` and `_build_sub_segments`
in `channel.py`, `_mark_low_confidence_words` in `formatter.py`). Joined as they come, the words would
be right in every language: Whisper puts a leading space where one belongs. The tests' words have none
and would have to get it. With `whisper-1` a phrase without spaces is one word to tapeback, so two
people inside it are not told apart.

## 29. To look at: the lazy imports of Python 3.15

tapeback imports its slow and its optional packages (faster-whisper, torch, pyannote, the LLM SDKs)
inside functions, so that `tapeback --help` does not load them, and each such place is excused from
ruff's PLC0415 by hand. Python 3.15 lets them stand at the top of the file: `lazy import x` loads the
module at its first use ([PEP 810](https://peps.python.org/pep-0810/)). Tried on 3.13, 3.14 and
3.15.0rc3:

- `lazy` is a syntax error before 3.15, so it waits until 3.15 is the oldest Python supported.
- `__lazy_modules__ = ["x"]` above a plain `import x` makes it lazy on 3.15 and means nothing before:
  there the package would load at every start, and a missing optional one would stop it.
- An import inside `try` is never lazy, and a missing module raises where it is first used. The
  messages naming the extra to install are an `except ImportError` around the import, and would move.

Open: what `PYTHON_LAZY_IMPORTS=all` gives with no code changed (`time tapeback --help` is half a
second now); the `.deb` brings its own Python and could have it first. Then what is left of `_lazy.py`
and of the exceptions from PLC0415. The tray has to run on 3.15 before any of it (§7).

## 30. Found 2026-12-28: the mic gate silences the user. Fixed the same day for GigaAM and Parakeet

What the gate leaves them now, and the counts: ADR-025. Whisper keeps the old bars, 0.3 of the other
side's level and the level of silence, since it makes words up over what is quiet: a quiet microphone
loses words there, and so does whoever talks over a loud call. Open: how many words Whisper invents
with the lower bars, on calls with a quiet microphone.

## 31. Found 2026-12-28: the filter of made-up subtitles knows two languages

Whisper signs silence with subtitle credits in the language it transcribes. Since the language picks
the model, it is left with those Parakeet does not know, while `_SUBTITLES_RE` in `_quality.py` has
Russian and English credits, and Amara.org's where its community is named in one of a dozen European
languages. Open: what Whisper writes there over silence with the silence detector on. Nothing is
measured: it takes a recording with long pauses, processed with `--language` for Japanese, Chinese,
Korean, Arabic, Turkish and Hindi.

## 32. Found 2026-12-28: a note by Parakeet does not know its language

Parakeet Ultra writes 25 languages and does not say which one it heard, so unless `TAPEBACK_LANGUAGE`
names it the note has `language: unknown` and the summary's prompt only its general rule, "the same
language as the transcript". A 4B local model followed the language of the prompt instead and wrote in
English (`_LANGUAGE_RULE` in `summarizer.py`). `tapeback setup` and README say to name the language.
Open: tell it by the commonest words, as `_foreign.py` tells that a text is neither Russian nor
English. FLEURS has all 25 languages to check it on. Its hums are one list for all of them as well:
"um" is "one" in Portuguese, and a line of that word alone is left out.

## 33. Found 2026-12-28: GigaAM and Parakeet leave half of some processors idle

`_transducer_worker._cores` halves the number of processors the system counts, since most cores are
counted twice. Where they are counted once (a chip without SMT, most virtual machines), half of them
stand idle, and transcription without a graphics card may take up to twice as long. Not measured. A
thread for every processor is no answer: beside other work they wait for one another (the spec of
2026-12-27, "Threads"). Open: read the real cores from `/proc/cpuinfo`, and measure on such a machine,
idle and busy.

## 34. Idea, 2026-12-28: take the loudspeakers out of the microphone before it is transcribed

Whoever has no headset is recorded together with the other side, out of the loudspeakers. Today the
mic gate silences the moments when only the other side sounds (§30), and the copies of its words that
get through are left out by their sound (ADR-025). Words said over the other side are heard badly by
the model or not at all. But the way from the loudspeakers to the microphone can be measured on the
call itself: on 18 recorded calls the delay stayed within 0.1 ms for the whole call, and a filter of
64 ms explained the copy. The other side's sound put through that filter can be subtracted from the
microphone, and the gate's bar can follow the measured leak instead of a fixed share of the level.
Open: how much of a loud leak is left after the subtraction, and whether the models hear the words
under it better; to be measured on the mixed calls the rule of ADR-025 was measured on.

## 35. Found 2026-12-28: the check of a sound source cannot say no, and delays every recording

Before a recording `detect_devices` tries `@DEFAULT_MONITOR@` and `@DEFAULT_SOURCE@` with a `parecord`
of 0.2 s each (`_probe_source` in `recorder.py`), so the first 0.4 s of a call are not recorded;
0.8 until 2027-01-02, when it was asked twice. The answer is always yes: it is read from the exit code after the process
was stopped, which is there in any case; a source that does not exist gets a yes, too. So the names
from `pactl info`, meant for a sound server that does not know those two, are never used, and a source
that is not there shows as a recorder that dies and is restarted (ADR-022). Two ways out: read whether
`parecord` is still alive before stopping it, and ask once; or drop the check with the names from
`pactl info`, since every PulseAudio and PipeWire of the last ten years knows the two. The second
begins to record 0.4 s sooner still. With the first, a computer without a microphone would not record at
all, where today it records the other side.

## 36. Found 2026-12-28: a file that was not transcribed left a copy in the vault. Fixed 2027-01-02

The sound is copied with the note: `2027-01-02-what-a-stop-leaves.md`.

## 37. Found 2026-12-31: `voices learn` renamed the note first and then looked for the voices by the new names. Fixed 2027-01-02

What becomes of each name typed: [2027-01-02-whose-voice-a-name-is.md](2027-01-02-whose-voice-a-name-is.md).

## 38. Found 2026-12-31: the note of a named recording does not say when it was

- `tapeback start standup` writes `date: standup` and `time: "00:00"` into the note, and "# Meeting
  standup 00:00" above it: `formatter._session_date_time` reads both out of the name, and a name of
  one's own has neither. A name with an underscore is worse, `client_call` gives `time: "call"`. For
  a recording the answer is in the session, `started_at`.
- Needs a decision for `tapeback process FILE --name standup`: nothing tells when a file was
  recorded for certain. Its name when it is a session's, the file's own time, or no date at all.

## 39. Found 2027-01-02: Whisper leaves out whole phrases of a recording

Twenty phrases of FLEURS, each read by another person, were put into one recording with two seconds of
silence between them. Of these Whisper large-v3-turbo, as tapeback runs it, left out eight in Hebrew,
four in English and Persian, three in Turkish, two in Japanese, and none in Russian, Arabic or Chinese.
Our settings are not the cause: with faster-whisper's own Hebrew came out the same. Given the phrases
one by one it leaves out none, and 5% of the English words are wrong instead of 25%. It decodes windows
of 30 seconds, and when it ends its text after one phrase, what is left of the window goes with it.
GigaAM and Parakeet lost nothing of the Russian and the English recording.

Not known: how often it happens on a real call, where the voices are few. In an hour and a half of
recorded Russian calls it was once. Open, two ways: cut the speech at its pauses for Whisper too, which
took twice as long on the card and is not measured on the CPU; or hear once more, alone, each stretch
of speech that came back without a word.

## 40. Found 2027-01-02: TinyASR knows most of the languages left to Whisper better

TinyASR (Telegram, December 2026, Apache-2.0) is 38 models of 30 to 38 MB for 75 languages. The errors
on the recordings of §39, in a hundred words, in a hundred characters for Japanese and Chinese:

| | TinyASR | Whisper | Whisper, phrase by phrase |
|---|---|---|---|
| Arabic | 6 | 10 | 9 |
| Persian | 6 | 37 | 23 |
| Hebrew | 28 | 62 | 38 |
| Hindi | 10 | 45 | 37 |
| Turkish | 6 | 21 | 7 |
| Indonesian | 6 | 9 | 7 |
| Vietnamese | 5 | 12 | 8 |
| Korean | 10 | 13 | 12 |
| Japanese | 9 | 14 | 4 |
| Chinese | 8 | 8 | 9 |
| Armenian | 8 | 53 | |
| Kazakh | 7 | 35 | |
| Georgian | 15 | unreadable | |
| Uzbek | 9 | unreadable | |
| Kyrgyz | 9 | not one of its languages | |

Twenty phrases a language, 290 to 580 words, so two in a hundred are no difference. An hour of speech
takes TinyASR a minute and a half on four threads of a laptop's processor, in 160 MB of memory.

Russian and English stay with GigaAM. On the read script (`2026-12-27-speech-models.md`) TinyASR made
10, 15 and 14 errors in a hundred words against 6, 9 and 6, and wrote 12 of the 29 terms in Latin
letters against 18 to 24; given the terms as its context, 17 and 18.

Waits for transcribe.cpp, our engine: its pull requests 350 and 351 add TinyASR and are not merged.
After that the languages it knows go to it, and Whisper keeps the rest. To look at then: it does not
say how sure it is of a word; the times of its words were not compared with anything; Uzbek comes in
the new alphabet (ş, ç, ö for sh, ch, oʻ); a time of day went missing in Georgian.

## 41. Found 2027-01-02: the sound of a long call is prepared for minutes without a word

After "Splitting channels..." nothing is said until both 16 kHz copies are there: an hour and a half takes
ffmpeg three to five minutes, a third of the whole run now that GigaAM transcribes, and a person who thinks
it hangs presses Ctrl+C. Nearly all of it is `loudnorm`, one side after the other on one core (§3). Two
ways, and both may be taken: an ffmpeg for each side, which would halve it, and its `-progress` read into
the lines other stages have. To measure first: whether two at once are faster on a laptop whose processor
is held back by heat.

## 42. To build: the user's echo, told from a colleague in the same room

What the user says comes back from somebody's loudspeakers, and stands in the note twice: under them, and
under a speaker of the other side who does not exist. What a colleague at the next desk says, in the call
from a laptop of her own, stands there twice too: the call has her, and the user's microphone had her
before. Both channels have the same words, the microphone first, and one of the two copies is to go: the
call's in the first case, in the second the microphone's or none. 0.12.0 left both.

Told for a whole call at once it does not work, and each way put somebody's words under another name
(2027-01-02): by the delay; by how much of each side stands in the other; by loudness, for two devices are
set as they are; by the voice of everything both have, when there is an echo and a colleague in one call, or
two people at the microphone.

Measured on ten recorded calls, with Opus and simulated rooms: a phrase of 2 to 6 s is 0.57 to 0.92 like the
rest of what its speaker says at the same microphone, and somebody else's there -0.06 to 0.43 (the 5th and
the 95th of a hundred), so the voice can be asked about each phrase by itself. Which copy is made of the
other tells an echo from somebody far from the microphone, and not from somebody beside it.

What was left to do: how much of the user's own voice has to be there to compare with when everything they
say comes back; a colleague beside a user who says nothing in the whole call; and words that stand in both
channels at once break the note into lines of a word each.

## 43. Found 2027-01-02: `voices learn` takes the user for one of the others when they have put their own name into the note

`You` replaced by hand with one's own name, and `TAPEBACK_YOUR_NAME` not set: the command looks for that
person on the other side, hears Anna in their lines, and learns neither, "their lines are the same voice
as another name's". 0.12.0 did the same. Owed: the microphone is louder in the user's own lines, and
`pipeline.voices_of_recording` has both channels; or say in the refusal to set the name.

## 44. To look at: a recording of more than six hours

Not verified. A stereo WAV of 48 kHz can say that it holds 4 GB, which is 6.2 hours, and a side of its own
12.4. What becomes of a longer one, recorded for a whole day or forgotten for a night, nobody has tried: how
ffmpeg writes its length, and how much of it `wave` then reads. Both sides are read into memory too, 2.2 GB for
each six hours.

## 45. To decide: a `.env` of the folder tapeback is run in may name a program and an address

ADR-014 reads `./.env` after the user's own file, so in a folder that somebody else has filled, a download or
a cloned repository, its `.env` can name the llama-server to run (`TAPEBACK_LLM_LOCAL_SERVER`, since 0.10.0)
and the address a summary goes to. What a folder's `session.json` names is not taken since 2027-01-02
(ADR-010); this is the same trust by another way, released and documented, so it is the maintainer's to
change. Proposed: of `./.env` take everything but the program, and say in a line where the address comes from
when it is not the user's own file (`_user_env.origin` knows).

## 46. Found 2027-01-02: a run over somebody else's folder that is killed leaves the sound in the sessions directory

`tapeback process FOLDER` with a folder that is not tapeback's own works in `sessions/tapeback_xxxxxxxx`, since
an hour takes 1.6 GB and `/tmp` may lie in memory. Killed with `-9`, or by the system for want of memory, it
leaves the merged sound and the 16 kHz copies there, readable by the user alone. Nothing lists them and no
reboot clears them. Owed: a lock on that directory while it is in use, and its removal by the next command
that finds it unlocked.

## 47. Found 2027-01-02: in a noisy microphone a copy out of the loudspeakers is hard to tell

A word goes by how much of its sound is the other side's (ADR-025), and noise is nobody's. Read speech played
into simulated rooms of 0.3 to 0.7 s, with pink noise in the microphone: with the noise 40 dB under the voice
0 to 1 of 234 words of theirs stay under the user, at 20 dB 25 to 45, at 15 dB 72 to 89, at 10 dB 135 to 173.
A headset has nothing to tell, and the gate silences what is under 0.13 of the other side's level; loudspeakers
beside a laptop with its fan on have both.

To measure first: how far under the voice the noise of real microphones lies. To try: the highs are raised
before the sounds are compared, and there the noise is the louder one, so each frequency could count by how
much of it the two channels share.
