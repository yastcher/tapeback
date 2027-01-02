import ipaddress
import os
from pathlib import Path
from typing import Literal, Self
from urllib.parse import SplitResult, urlsplit
from warnings import warn
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from tapeback import const
from tapeback._errors import TapebackError
from tapeback._speaker_name import one_way, other_name_problem, speaker_name_problem
from tapeback._stt_caps import OPENAI_MODEL_GPT_TRANSCRIBE, openai_capabilities_for
from tapeback._stt_models import model_for, why_not
from tapeback.glossary import DEFAULT_HOTWORDS
from tapeback.models import DiarizeEngine

# The cloud providers _llm.PROVIDERS describes, and two that stand alone:
# "openai_compatible", an API named by TAPEBACK_LLM_BASE_URL (_llm.ENDPOINT), and
# "local", a llama-server tapeback starts itself (_llm.LOCAL). A test holds the lists
# equal.
type LLMProvider = Literal[
    "anthropic",
    "openai",
    "groq",
    "gemini",
    "openrouter",
    "deepseek",
    "qwen",
    "openai_compatible",
    "local",
]

# "local" = a model on this machine (_stt_models.py); other values are remote STT backends.
# Today the only remote backend is "openai" (Audio Transcriptions API).
# Remote STT uploads meeting audio off-machine — opt-in only.
type SttBackend = Literal["local", "openai"]

# "cuda" is the graphics card, whoever made it: the engines reach it through Vulkan (ADR-023).
type Device = Literal["cuda", "cpu"]

type SummaryTemplate = Literal["default", "standup", "customer-sync", "project-update", "custom"]

# The default only applies to users who already opted in to OpenAI file transcription.
DEFAULT_REMOTE_STT_MODEL = OPENAI_MODEL_GPT_TRANSCRIBE


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TAPEBACK_",
        env_file=(Path.home() / ".config" / "tapeback" / ".env", ".env"),
        env_file_encoding="utf-8",
        populate_by_name=True,
        # The second .env is whatever directory tapeback runs in, often another
        # project's, and the user config may hold provider keys. pydantic-settings'
        # default, "forbid", made each foreign key a validation error that printed
        # its value: secrets of an unrelated app ended up in the terminal.
        extra="ignore",
        # A rule over several settings fails with all of them as its input, and pydantic
        # quotes that: an API key came out whole.
        hide_input_in_errors=True,
    )

    # Output directory (Obsidian vault or any folder)
    vault_path: Path = Path.home() / "tapeback"

    # Subdirectories in vault
    meetings_dir: str = "meetings"
    attachments_dir: str = "attachments/audio"

    # STT backend. Default stays fully local.
    # Set TAPEBACK_STT_BACKEND=openai for the OpenAI remote backend — requires
    # tapeback[stt] (or tapeback[llm], which also installs the openai SDK) and
    # TAPEBACK_STT_API_KEY (or OPENAI_API_KEY). Meeting audio then leaves the
    # machine; see README privacy notes.
    stt_backend: SttBackend = "local"
    # Model id for the active STT backend. Empty, the language picks the local one
    # (_stt_models.model_for), and OpenAI's is gpt-transcribe: the validator resolves it.
    stt_model: str = ""
    # Deprecated: prefer TAPEBACK_STT_MODEL. Still read so old .env files work.
    whisper_model: str = ""
    # Max concurrent remote uploads when a long recording is sliced into chunks.
    stt_concurrency: int = Field(default=4, ge=1)
    # API key for remote STT (TAPEBACK_STT_API_KEY). Falls back to OPENAI_API_KEY
    # then TAPEBACK_LLM_API_KEY when llm_provider=openai.
    stt_api_key: SecretStr = SecretStr("")
    # Per-request read/write timeout for remote STT (connect stays short separately).
    # Diarize slices (~10 min audio) often need several minutes of server time; 120s
    # was killing healthy uploads and forcing retry loops.
    stt_timeout: float = Field(default=900.0, gt=0.0)
    # App-level retries per chunk after a retryable failure (timeouts, 5xx, …).
    stt_max_retries: int = Field(default=5, ge=0)
    # Exponential backoff base between remote STT retries (capped in const).
    stt_retry_base_delay: float = Field(default=5.0, gt=0.0)
    # Status heartbeat while a remote upload is in flight.
    stt_heartbeat_seconds: float = Field(default=15.0, gt=0.0)
    # Wall clock for ffmpeg encode/slice used by remote STT uploads.
    stt_ffmpeg_timeout: float = Field(default=120.0, gt=0.0)

    # Decoding / device (local backend; remote ignores most of these)
    language: str = "auto"
    device: Device = "cuda"
    compute_type: str = "auto"  # "int8"/"float16"
    beam_size: int = 4
    # Temperature fallback ladder. Decoding starts at 0.0 (deterministic, best
    # quality) and steps up only when a segment decodes poorly. The HIGH steps are
    # what break Whisper out of hallucination loops on noisy/quiet input — keep the
    # full ladder. Shortening it makes the model get STUCK in repeat loops, which is
    # both slower (it generates tokens up to the limit) and worse (repeats in text).
    temperature: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    # Batched inference (faster-whisper BatchedInferencePipeline): processes VAD
    # segments in parallel batches — several times faster on GPU. Off by default
    # (0) since it can OOM small GPUs; set e.g. TAPEBACK_BATCH_SIZE=8 to enable.
    batch_size: int = Field(default=0, ge=0)
    # Comma-separated terms to bias decoding towards (faster-whisper `hotwords`).
    # Default glossary and the reasoning behind it live in glossary.py.
    # Empty disables the bias entirely.
    hotwords: str = DEFAULT_HOTWORDS
    vad_filter: bool = True
    # Seconds of audio consumed per decode window. Whisper's encoder is FIXED at 30 s:
    # faster-whisper zero-pads every window back to 3000 mel frames before encoding
    # (transcribe.py `pad_or_trim`), so a smaller value does not make the encoder pass
    # cheaper — it only makes the run need more of them. At 2 the encoder does 15x the
    # necessary work; measured on a 145 s file, 2 -> 390.6 s and 30 -> 41.4 s.
    # Do not lower this to fight hallucinations on long pauses; that is what
    # vad_filter, no_speech_threshold and gate_mic_silence are for.
    chunk_length: int = 30
    condition_on_previous_text: bool = False
    # Lower = more aggressive silence rejection (helps suppress Whisper training-data
    # hallucinations like "Субтитры DimaTorzok" on long pauses). Default in Whisper is 0.6.
    no_speech_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    # Number of segments probed before deciding the language. faster-whisper's default
    # of 1 picks the language from the first segment, which misfires when a channel
    # starts with silence (e.g. mic while the user only listens — it can guess Japanese
    # and hallucinate). Raise it to probe more speech before committing.
    language_detection_segments: int = Field(default=1, ge=1)
    # Per-segment language detection — allows mixed languages in one recording
    # (code-switching, e.g. Russian speech with English terms). Less stable than a
    # fixed language; opt-in.
    multilingual: bool = False
    # Skip silent gaps longer than this many seconds when a hallucination is detected
    # (uses word timestamps, which are always on). None disables it.
    hallucination_silence_threshold: float | None = Field(default=None, ge=0.0)

    # Write one JSON record per processing run (config + status lines + outcome), so a
    # run that failed or was interrupted can be diagnosed afterwards. Never contains
    # credentials — the recorded fields are an explicit allow-list in _runlog.py.
    run_log: bool = True
    # None → XDG data dir (~/.local/share/tapeback/runs).
    run_log_dir: Path | None = None

    # Sample GPU clocks/temperature during transcription and diarization and report a
    # one-line summary per stage. Observation only — tapeback never changes clock or
    # power caps (that needs root). No-op when nvidia-smi is unavailable.
    gpu_telemetry: bool = True

    # Reuse a channel that was already transcribed with the same audio and the same
    # output-affecting settings, so an interrupted run does not redo finished work.
    # Granularity is a whole channel — see _resume.py for why not finer.
    resume_cache: bool = True
    # None → XDG data dir (~/.local/share/tapeback/resume).
    resume_cache_dir: Path | None = None

    # Run transcription in a child process. A CUDA out-of-memory leaks its allocation
    # for the life of the process it happened in, and nothing reachable from Python
    # releases it — but a process that exits gives the memory back. Costs one process
    # start and the model load per run; set false to transcribe in-process.
    isolate_transcription: bool = True

    # Refuse to load a model on CUDA below this much free VRAM, and use the CPU instead.
    # A CUDA out-of-memory during load leaks the allocation on ctranslate2's C++ side
    # for the life of the process (see _device._enough_vram), so the only reliable
    # cure is not to trigger it. The smallest configuration measured needs ~1115 MiB.
    min_free_vram_mib: int = Field(default=1200, ge=0)

    # Look for a GPU thermal clamp before each transcription stage and before
    # diarization, and let a local summary wait for it. On laptops that share one
    # heatsink between CPU and GPU, the controller can cut the GPU's power budget
    # (measured: 50 W -> 5 W, clocks pinned to 300 MHz) and hold it there while the CPU
    # stays hot. The check is one nvidia-smi query and is retaken per stage, so a clamp
    # that clears between channels returns the run to the GPU by itself.
    thermal_clamp_check: bool = True
    # Seconds to wait for the clamp to release before giving up on the GPU for this
    # stage. Default 0 — do not wait. The clamp clears on system idle, and the shortest
    # release measured was 451 s, so any wait short enough to be tolerable essentially
    # never succeeds while meanwhile the CPU would already be transcribing at ~2.39x
    # real time against a clamped GPU's ~0.31x. Raise it only if the machine will
    # genuinely be idle.
    thermal_clamp_wait: float = Field(default=0.0, ge=0.0)
    # When the clamp has not released by then, transcribe on CPU instead of on a card
    # limited to a tenth of its power. Measured on the same clip: CPU 2.39x real time,
    # clamped GPU 0.31x — the CPU is ~8x faster, so waiting it out is the worse option.
    thermal_clamp_cpu_fallback: bool = True
    # Idle gap after each transcription stage, to shed heat instead of driving the
    # chassis into the clamp in the first place. Off by default: it costs wall-clock on
    # a machine that cools adequately.
    stage_pause_seconds: float = Field(default=0.0, ge=0.0)

    # Audio
    monitor_source: str = "auto"
    mic_source: str = "auto"
    sample_rate: int = 48000
    # How long the monitor may record digital silence before `tapeback start` looks for
    # an app playing to another output, and warns with the command that moves it there;
    # 0 turns the check off. See _monitor_watch.
    monitor_silence_check_seconds: float = Field(default=20.0, ge=0.0)
    # How long before a warning even with no such app: before a call starts the monitor
    # is silent too, so this waits longer. 0 turns it off.
    monitor_silence_warn_seconds: float = Field(default=120.0, ge=0.0)
    # Where recordings in progress live. None → XDG state dir
    # (~/.local/state/tapeback/sessions). Must be private to this user — see
    # recorder.session_root().
    sessions_dir: Path | None = None
    # Time zone for naming a recording, and so for the note's file name, date and time.
    # None → the machine's own zone. An IANA name: Europe/Madrid, UTC, ...
    timezone: str | None = None

    # Diarization
    diarize: bool = True
    diarize_mic: bool = False
    # "nemotron" comes with tapeback, needs no account and tells up to eight people on a side
    # apart; "pyannote" is for more, with its own package and token (ADR-023).
    diarize_engine: DiarizeEngine = "nemotron"
    # pyannote only: a Hugging Face token whose account accepted the model's terms.
    # SecretStr prevents leakage in repr/str/model_dump.
    hf_token: SecretStr = SecretStr("")
    # pyannote only: the most speakers it may find, and its clustering threshold.
    max_speakers: int | None = None
    clustering_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    # The mic side's label in notes and summaries: the user's own name in place of "You".
    your_name: str = const.SPEAKER_YOU
    # The other person of a one-on-one call, in place of "Speaker 1" or "Other"; `--with`
    # gives it for one recording (ADR-021).
    other_name: str = ""

    # Post-processing
    pause_threshold: float = Field(default=1.0, ge=0.0)  # split on word gaps >= this
    # Silence the mic channel where the user is listening (mic quiet or monitor
    # dominant) before transcription, so Whisper doesn't hallucinate loops on the
    # pauses (slow + garbage). Dual-channel (stereo) pipeline only.
    gate_mic_silence: bool = True

    # Live transcription — opt-in. Off by default because mid-recording GPU
    # contention with the post-recording pipeline causes long stalls on small
    # cards (4 GiB).  Enable with TAPEBACK_LIVE=true when VRAM is plentiful.
    live: bool = False
    live_interval: int = Field(default=60, gt=0)  # seconds between transcription cycles
    live_overlap: float = Field(default=2.0, ge=0.0)  # seconds of overlap between chunks
    live_min_chunk: float = Field(default=5.0, gt=0.0)  # min new audio to trigger transcription

    # Summarization
    summarize: bool = True
    summary_template: SummaryTemplate = "default"
    summary_template_file: str = ""
    # Replace emails and phone numbers with placeholders in the transcript before it is
    # sent to an LLM provider, and restore the real values in the summary written to the
    # vault. Off by default. Only has any effect while summarization runs — masking does
    # not apply to remote STT (audio leaves the machine as-is when a remote backend is on).
    # See _mask.py.
    mask_pii: bool = False
    # Comma-separated literal terms to mask alongside emails and phone numbers — names,
    # company and project names, which is the PII people actually speak aloud. Matching
    # is case-insensitive and word-bounded, and LITERAL: a term is masked only in the
    # exact forms listed, so an inflected language needs each form spelled out. Ignored
    # unless mask_pii is on.
    mask_terms: str = ""
    llm_provider: LLMProvider = "anthropic"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    # openai_compatible only: the API's OpenAI-compatible address, such as
    # https://api.example.com/v1.
    llm_base_url: str = ""
    # Seconds to wait for one answer. 600 is the SDKs' own default, so calls that set
    # nothing keep it.
    llm_timeout: float = Field(default=600.0, gt=0.0)
    # local only: the llama-server to start, a name on PATH or a path, and the GGUF it
    # loads. An empty model is the pinned default, downloaded on first use.
    llm_local_server: str = "llama-server"
    llm_local_model: str = ""
    # local only: the context in tokens. An hour of Russian conversation is about 12k;
    # an out-of-memory while the model loads halves it once.
    llm_local_context: int = Field(default=16384, gt=0)
    # local only: seconds to wait, before the server starts, for a GPU thermal clamp to
    # release. The summary is the last stage, so waiting costs only time: a clamped card
    # processed an hour's prompt at 13-17 tok/s, and the clamp releases after about six
    # minutes of idle.
    llm_local_clamp_wait: float = Field(default=600.0, ge=0.0)
    # local only: seconds to wait for one answer. An hour's prompt is about 12k tokens,
    # some 15 minutes on a clamped card; TAPEBACK_LLM_TIMEOUT stays the cloud's.
    llm_local_timeout: float = Field(default=1800.0, gt=0.0)

    @model_validator(mode="after")
    def _resolve_stt_settings(self) -> Self:
        """Resolve stt_model defaults; accept deprecated TAPEBACK_WHISPER_MODEL."""
        model = self.stt_model.strip() if self.stt_model else ""
        if not model and self.whisper_model:
            warn(
                "TAPEBACK_WHISPER_MODEL is deprecated; use TAPEBACK_STT_MODEL instead.",
                FutureWarning,
                stacklevel=2,
            )
            # Legacy alias is local-only; remote backends ignore it and use their default.
            if self.stt_backend == "local":
                model = self.whisper_model.strip()
        if not model:
            model = (
                DEFAULT_REMOTE_STT_MODEL
                if self.stt_backend == "openai"
                else model_for(self.language)
            )
        if model.startswith("~"):  # a folder with a Whisper of one's own, see _expand_home
            model = str(Path(model).expanduser())

        object.__setattr__(self, "stt_model", model)
        object.__setattr__(self, "whisper_model", model)
        if self.stt_backend == "openai":
            openai_capabilities_for(model)
        elif problem := why_not(model, self.language):
            raise ValueError(problem)
        return self

    @field_validator("language")
    @classmethod
    def _tidy_language(cls, value: str) -> str:
        """Whisper knows its codes in lower case alone, and an empty variable is an unset one."""
        return value.strip().lower() or "auto"

    @field_validator("device", mode="before")
    @classmethod
    def _tidy_device(cls, value: object) -> object:
        """The card by whatever name: the output says "on vulkan", and Whisper alone took "auto"."""
        word = value.strip().lower() if isinstance(value, str) else value
        return "cuda" if word in ("gpu", "vulkan", "auto", "") else word

    @field_validator("vault_path", "run_log_dir", "resume_cache_dir", "sessions_dir")
    @classmethod
    def _expand_home(cls, value: Path | None) -> Path | None:
        """`~` is the home directory, as in a shell: README's quick start writes the vault
        that way, and neither a .env file nor pydantic expands it."""
        return value.expanduser() if value is not None else None

    @field_validator("your_name", "other_name")
    @classmethod
    def _write_one_way(cls, value: str) -> str:
        return one_way(value)

    @field_validator("your_name")
    @classmethod
    def _validate_your_name(cls, value: str) -> str:
        problem = speaker_name_problem(value)
        if problem:
            raise ValueError(f"{value!r} cannot stand for you in a note: {problem}")
        return value

    @model_validator(mode="after")
    def _validate_other_name(self) -> Self:
        problem = other_name_problem(self.other_name, self.your_name) if self.other_name else None
        if problem:
            raise ValueError(f"TAPEBACK_OTHER_NAME cannot name the other side: {problem}")
        return self

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str | None) -> str | None:
        """Refuse an unknown zone when settings load, not at the first recording.
        Empty means unset, as an empty variable in a .env file usually does."""
        if not value:
            return None
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"unknown time zone {value!r}; use an IANA name such as Europe/Madrid or UTC"
            ) from exc
        return value

    @model_validator(mode="after")
    def _validate_live_chunking(self) -> Self:
        """Live chunks must be shorter than the interval or the loop drops audio."""
        if self.live and self.live_min_chunk > self.live_interval:
            raise ValueError(
                f"live_min_chunk ({self.live_min_chunk}s) must be <= "
                f"live_interval ({self.live_interval}s); otherwise cycles starve."
            )
        return self

    def speech_key(self) -> str:
        """The key a recording is uploaded with: its own, else OPENAI_API_KEY, else the LLM's
        when that is OpenAI's; "" when there is none."""
        keys = [self.stt_api_key.get_secret_value(), os.environ.get("OPENAI_API_KEY", "")]
        if self.llm_provider == "openai":
            keys.append(self.llm_api_key.get_secret_value())
        return next(filter(None, keys), "")

    @property
    def llm_address(self) -> SplitResult | None:
        """TAPEBACK_LLM_BASE_URL in its parts; None when it is no http(s) address. What urlsplit
        says of one it cannot read quotes it, and a password may be in it."""
        try:
            address = urlsplit(self.llm_base_url.strip())
            is_one = address.scheme in ("http", "https") and address.hostname and address.port != 0
        except ValueError:
            return None
        return address if is_one else None

    @property
    def llm_endpoint_is_here(self) -> bool:
        """Whether TAPEBACK_LLM_BASE_URL is an address of this machine."""
        host = self.llm_address.hostname if self.llm_address else None
        try:
            return host == "localhost" or ipaddress.ip_address(host or "").is_loopback
        except ValueError:
            return False


class SettingsRefused(TapebackError):
    """What is wrong with the user's settings, a line each, for them to read."""


def env_name(field: str) -> str:
    return f"{Settings.model_config['env_prefix']}{field.upper()}"


def get_settings(stt_model: str | None = None) -> Settings:
    """Load settings from env vars and .env files; a model given here comes before theirs.
    Raises SettingsRefused."""
    try:
        return Settings(stt_model=stt_model) if stt_model else Settings()
    except ValidationError as exc:
        raise SettingsRefused("\n".join(map(_refusal, exc.errors()))) from None
    except SettingsError:
        # Only a list is read as JSON first, and this is the one there is.
        why = "TAPEBACK_TEMPERATURE: Input should be a list in brackets, as [0.0, 0.2]"
        raise SettingsRefused(why) from None


def _refusal(error: ErrorDetails) -> str:
    """A rule over several settings names them itself; one setting's error has its field."""
    field = "".join(f"{env_name(str(name))}: " for name in error["loc"][:1])
    return field + error["msg"].removeprefix("Value error, ")
