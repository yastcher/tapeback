"""Shared constants — values used across multiple modules."""

# Speaker labels
SPEAKER_YOU = "You"
SPEAKER_OTHER = "Other"
SPEAKER_ROOM = "Room"
SPEAKER_ROOM_LABEL_FMT = "Room {}"
SPEAKER_LABEL_FMT = "Speaker {}"
# A name stands in the note as `**Name:**` and in the masker's comma-separated terms: a
# name holding one of these would break the line or the list.
SPEAKER_NAME_FORBIDDEN = frozenset("*:[],\n\r")

# Audio file names (within output/temp directories)
FILE_STEREO = "stereo.wav"
FILE_MONO_16K = "mono_16k.wav"
FILE_MIC_16K = "mic_16k.wav"
FILE_MONITOR_16K = "monitor_16k.wav"
FILE_MIC = "mic.wav"
FILE_MONITOR = "monitor.wav"
FILE_SESSION = "session.json"
# How often `tapeback start` and the tray look at the recorders while recording.
RECORDER_POLL_SECONDS = 1.0
# What the speech model lacks is mostly known at once, and then told among the first lines.
ANSWERED_AT_ONCE_SECONDS = 1.0
# Each channel as the person reads about it: a dead recorder, a gap in the note.
CHANNEL_NAMES = {"mic": "the microphone", "monitor": "the system audio"}

# Where in-progress recordings live is not a constant: it depends on settings and
# XDG_STATE_HOME, and is verified to be private before use. See recorder.session_root().

# Sample rates
SAMPLE_RATE_16K = 16000

# Remote STT upload limits (OpenAI documents a 25 MiB hard cap; stay under it).
# Bitrate chosen so ~50 minutes of mono speech fits in one upload at this margin.
STT_REMOTE_MAX_UPLOAD_BYTES = 24 * 1024 * 1024
STT_REMOTE_MP3_BITRATE_K = 64
# Leave headroom under the hard upload cap when sizing time slices from bitrate.
STT_REMOTE_UPLOAD_MARGIN = 0.95
# Truncate ffmpeg stderr in errors so logs stay readable.
STT_REMOTE_FFMPEG_ERROR_TAIL = 500
# OpenAI gpt-4o-transcribe-diarize requires chunking_strategy above this duration.
OPENAI_DIARIZE_CHUNKING_SECONDS = 30.0
# Hard API duration caps (size limit alone is not enough for these models).
OPENAI_DIARIZE_MAX_UPLOAD_SECONDS = 1400.0
OPENAI_GPT_TRANSCRIBE_MAX_UPLOAD_SECONDS = 1500.0
# Soft targets keep each upload well under the hard cap and under one read-timeout
# budget (near-max diarize slices timed out after ~30 min of SDK retries).
OPENAI_DIARIZE_TARGET_UPLOAD_SECONDS = 600.0
OPENAI_GPT_TRANSCRIBE_TARGET_UPLOAD_SECONDS = 600.0
# Connect timeout for the shared OpenAI client (read/write come from settings).
STT_REMOTE_CONNECT_TIMEOUT = 10.0
# Cap exponential backoff between remote STT upload attempts.
STT_REMOTE_RETRY_DELAY_CAP = 60.0

# Frames read per iteration when de-interleaving a stereo WAV. Large enough that the
# per-chunk overhead is irrelevant, small enough that the transient buffer (~4 MB at
# this size) does not matter next to the output arrays.
READ_CHUNK_FRAMES = 1_000_000

# Audio channel layout
STEREO_CHANNELS = 2

# FFmpeg loudnorm parameters (EBU R128)
LOUDNORM_PARAMS = "I=-16:TP=-1.5:LRA=11"

# Channel energy classification
CHANNEL_ENERGY_RATIO = 2.0
CHANNEL_EPSILON = 1e-10

# Silence detection
SILENCE_WINDOW_SEC = 0.1
SILENCE_ADAPTIVE_FACTOR = 0.4
SILENCE_MONITOR_FACTOR = 0.3
# The same for a model given speech alone, which makes nothing up where the user is quiet: no more
# than what leaks out of the loudspeakers. On recorded calls that was an eighth at most in most of
# a call, and a louder leak is told by its sound (ADR-025).
LEAK_MONITOR_FACTOR = 0.13
# RMS energy floor (raw int16 scale) below which audio counts as silence
SILENCE_RMS_THRESHOLD = 200.0

# parecord records s16le: two bytes a sample, and a sample of digital silence is two zero bytes.
BYTES_PER_SAMPLE = 2

# Upper bound on how much audio one block of the note may span, in seconds.
# Merging is driven by speaker identity and pause length, neither of which bounds the
# result: a long uninterrupted monologue merged into a single block, so a 31-minute
# recording rendered with its last timecode at [00:00:45]. The text was intact but
# unnavigable. 60s keeps a block readable while still giving a timecode a minute.
MAX_BLOCK_SECONDS = 60.0

# Pyannote
PYANNOTE_MODEL = "pyannote/speaker-diarization-3.1"
# The model that gives a speaker's voice, on the Hugging Face Hub. pyannote's pipeline runs the
# same one, so voices learned with either compare (ADR-023).
VOICE_MODEL = "Wespeaker/wespeaker-voxceleb-resnet34-LM"

# PulseAudio/PipeWire
PA_DEFAULT_MONITOR = "@DEFAULT_MONITOR@"
PA_DEFAULT_SOURCE = "@DEFAULT_SOURCE@"
PA_MONITOR_SUFFIX = ".monitor"

# Minimum segment duration for output (seconds)
MIN_SEGMENT_DURATION = 1.0

# Phrases Whisper emits from its subtitle training corpus rather than from the audio,
# typically over long pauses. Matched case-insensitively as substrings. Kept here
# because both the quality benchmark and the transcript filter must agree on the list.
HALLUCINATION_MARKERS = (
    "субтитры",
    "dimatorzok",
    "продолжение следует",
    "редактор субтитров",
    "корректор",
    "субтитлы",
    "amara.org",
    "субтитри",
    "thanks for watching",
    "thank you for watching",
    "подписывайтесь на канал",
)

# A status line of every speech model; the live note, which has a silent minute often, drops it.
NO_SPEECH = "Warning: No speech detected in audio"

# Live transcription
FILE_LIVE_SUFFIX = "_live"
WAV_HEADER_FALLBACK = 44
WAV_CHUNK_HEADER_BYTES = 4  # RIFF chunk id / size fields are 4 bytes each
RESAMPLE_FACTOR = 3  # 48000 / 16000

# The two LLM providers that are no company's cloud; _llm.py says what each is.
LLM_ENDPOINT = "openai_compatible"
LLM_LOCAL = "local"

# LLM providers (_llm.PROVIDERS): the OpenAI-compatible addresses, and the model each
# provider uses when TAPEBACK_LLM_MODEL is not set. Vendors retire models; update here.
API_BASE_GROQ = "https://api.groq.com/openai/v1"
API_BASE_GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
API_BASE_OPENROUTER = "https://openrouter.ai/api/v1"
API_BASE_DEEPSEEK = "https://api.deepseek.com"
API_BASE_QWEN = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
LLM_DEFAULT_MODEL_ANTHROPIC = "claude-sonnet-5-5"
LLM_DEFAULT_MODEL_OPENAI = "gpt-6-luna"
LLM_DEFAULT_MODEL_GROQ = "openai/gpt-oss-120b"
LLM_DEFAULT_MODEL_GEMINI = "gemini-3.8-flash"
LLM_DEFAULT_MODEL_OPENROUTER = "nvidia/nemotron-3-super-120b-a12b:free"
LLM_DEFAULT_MODEL_DEEPSEEK = "deepseek-flash"
LLM_DEFAULT_MODEL_QWEN = "qwen-plus"
