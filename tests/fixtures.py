import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from anthropic.types import TextBlock, ThinkingBlock
from click.testing import CliRunner
from huggingface_hub import constants as hub
from pydantic import SecretStr

from tapeback import _gpu
from tapeback import cli as cli_module
from tapeback._llm import PROVIDERS
from tapeback.recorder import Recorder
from tapeback.settings import Settings
from tests import fake_engine
from tests import fake_parecord as fake_parecord_module
from tests.fake_parecord import process_state
from tests.simulated_call import Said, Seconds, SimulatedCall

REPO_ROOT = Path(__file__).resolve().parents[1]
# The project's .env, which isolate_settings_sources cuts off for every test: the e2e
# suite reads its HF token there.
PROJECT_ENV = REPO_ROOT / ".env"


# A marker, not a skipif, so a run can leave these tests out with `-m "not pyannote"`;
# tests/conftest.py skips them where pyannote is absent. It chooses pyannote as well.
requires_pyannote = pytest.mark.pyannote

requires_dbus_next = pytest.mark.skipif(
    importlib.util.find_spec("dbus_next") is None,
    reason="dbus-next not installed (install tapeback[tray])",
)

# --- pytest fixtures ---


@pytest.fixture(autouse=True)
def isolate_user_dirs(monkeypatch, tmp_path_factory):
    """Keep everything the suite writes out of the developer's home.

    Session state and recordings default to XDG_STATE_HOME, run records and the resume
    cache to XDG_DATA_HOME, all resolved at call time. Without this every test run wrote
    into the real ~/.local/state and ~/.local/share/tapeback — and run records and the
    resume cache are bounded (200 entries each), so the suite's entries evicted the
    developer's real ones. XDG variables rather than TAPEBACK_* paths:
    isolate_settings_sources removes every TAPEBACK_ variable.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("data")))


@pytest.fixture(autouse=True)
def isolate_gpu(monkeypatch, tmp_path_factory):
    """No test reads the developer's GPU: nvidia-smi is out of reach, as on CI.

    Transcriber tests read the real card's free VRAM and failed whenever something
    else held it, tapeback itself included. A test that needs a GPU state fakes the
    query or the reading.
    """
    monkeypatch.setattr(_gpu, "NVIDIA_SMI", str(tmp_path_factory.mktemp("gpu") / "nvidia-smi"))


@pytest.fixture(autouse=True)
def isolate_models(request, monkeypatch, tmp_path_factory):
    """A model nobody faked is neither in the cache nor downloaded, as on a first run without
    a network, so a forgotten fake fails instead of loading gigabytes. The e2e suite runs the
    real models."""
    if "e2e_settings" not in request.fixturenames:
        monkeypatch.setattr(hub, "HF_HUB_CACHE", str(tmp_path_factory.getbasetemp() / "no-models"))
        monkeypatch.setattr(hub, "HF_HUB_OFFLINE", True)


@pytest.fixture
def nemotron(tmp_path, monkeypatch):
    """The engine and the voice model faked where tapeback ends, people being tones
    (tests/fake_engine). Returns the calls the faked Hub got."""
    return fake_engine.install(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def isolate_settings_sources(request, monkeypatch):
    """Cut Settings off from the developer's real configuration.

    Settings reads ~/.config/tapeback/.env and ./.env, so without this every test
    that constructs Settings() inherits whatever the machine happens to have
    configured. That makes results machine-dependent: a developer with
    TAPEBACK_CHUNK_LENGTH=2 in their user config sees different values than CI.
    Isolation is by construction — no test should depend on the ambient config.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", ())
    for name in [key for key in os.environ if key.startswith("TAPEBACK_")]:
        monkeypatch.delenv(name, raising=False)
    # Provider keys are read under their own names, not the TAPEBACK_ prefix, so the
    # sweep above never touched them: a developer with ANTHROPIC_API_KEY exported gave
    # every test a live provider chain, and one forgotten mock would bill the vendor.
    # Driven off the production table on purpose — a new provider must be isolated
    # the moment it is added, not the next time someone remembers this list.
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.env_var, raising=False)
    # Same rule applied to the machine's thermal state: without this every test that
    # builds a Transcriber on "cuda" polls the real GPU and can sit in the clamp wait,
    # so the suite's runtime would depend on how hot the developer's laptop is.
    monkeypatch.setenv("TAPEBACK_THERMAL_CLAMP_CHECK", "false")
    # Likewise for process isolation: a test that mocks WhisperModel would otherwise
    # spawn a real worker, which loads a real model and ignores the mock entirely.
    # Tests for the isolated path opt back in and mock the subprocess instead.
    monkeypatch.setenv("TAPEBACK_ISOLATE_TRANSCRIPTION", "false")
    # And for the model: the stand-in most tests give is a WhisperModel's.
    if not request.node.get_closest_marker("default_model"):
        monkeypatch.setattr("tapeback.settings.model_for", lambda _language: "large-v3-turbo")
    if request.node.get_closest_marker("pyannote"):
        monkeypatch.setenv("TAPEBACK_DIARIZE_ENGINE", "pyannote")


@pytest.fixture
def real_env_files(tmp_path, monkeypatch):
    """Settings' two .env files as in production, inside the test's tmp dir.

    The user config and the .env of the directory tapeback runs in, both empty.
    Returns (user_config, working_dir); the test is already chdir'ed into working_dir.
    """
    user_config = tmp_path / "config" / "tapeback" / ".env"
    user_config.parent.mkdir(parents=True)
    user_config.touch()
    working_dir = tmp_path / "project"
    working_dir.mkdir()
    monkeypatch.setitem(Settings.model_config, "env_file", (user_config, ".env"))
    monkeypatch.chdir(working_dir)
    return user_config, working_dir


@pytest.fixture
def tmp_vault(tmp_path):
    """Temporary Obsidian vault for tests."""
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault


@pytest.fixture
def vault_env(tmp_vault, monkeypatch):
    """tmp_vault + TAPEBACK_VAULT_PATH env var — for CLI tests that call get_settings()."""
    monkeypatch.setenv("TAPEBACK_VAULT_PATH", str(tmp_vault))
    return tmp_vault


@pytest.fixture
def settings(tmp_vault):
    """Settings with temporary vault."""
    return Settings(vault_path=tmp_vault)


@pytest.fixture
def session_wavs(tmp_path):
    """Factory: create session_dir with mic.wav + monitor.wav sine WAVs.

    Returns callable(session_name, duration=2.0) -> (session_dir, monitor_wav, mic_wav).
    """

    def _create(session_name: str, duration: float = 2.0) -> tuple[Path, Path, Path]:
        session_dir = tmp_path / session_name
        session_dir.mkdir()
        monitor_wav = session_dir / "monitor.wav"
        mic_wav = session_dir / "mic.wav"
        create_mono_wav(monitor_wav, duration=duration, sample_rate=48000, amplitude=0.5)
        create_mono_wav(mic_wav, duration=duration, sample_rate=48000, amplitude=0.5)
        return session_dir, monitor_wav, mic_wav

    return _create


@pytest.fixture
def recorder(tmp_path):
    """Recorder with temporary state directory."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    return Recorder(state_dir=state_dir)


@pytest.fixture
def session_file(recorder):
    """Path to session file."""
    return recorder.session_file


@pytest.fixture
def runner():
    """Click CLI test runner."""
    return CliRunner()


@pytest.fixture
def stereo_wav(tmp_path):
    """Factory fixture: returns callable(segments_spec) -> Path to stereo WAV."""

    def _create(segments_spec, sample_rate=16000):
        path = tmp_path / "stereo.wav"
        create_stereo_wav_segments(path, sample_rate, segments_spec)
        return path

    return _create


@pytest.fixture
def e2e_settings(tmp_path, monkeypatch):
    """Settings for e2e tests, with the HF token from the project's .env.

    Only the token comes back from the file isolate_settings_sources cut off: the rest of
    the developer's settings cannot change what the suite measures. Read by Settings, as
    tapeback reads it, so the value never leaves its SecretStr.
    """
    vault = tmp_path / "vault"
    vault.mkdir()
    with monkeypatch.context() as project:
        project.setitem(Settings.model_config, "env_file", (PROJECT_ENV,))
        token = Settings(vault_path=vault).hf_token
    return Settings(vault_path=vault, hf_token=token)


@pytest.fixture
def summarize_settings(tmp_vault):
    """Settings pre-configured for summarizer tests."""
    return Settings(
        vault_path=tmp_vault,
        llm_provider="anthropic",
        llm_api_key=SecretStr("sk-ant-test-key"),
    )


@pytest.fixture
def tray_app(settings):
    """TrayApp with mocked SNI / DBusMenu / recorder — exercises state machine
    without ever touching the session bus."""
    from tapeback.tray import TrayApp  # noqa: PLC0415 — optional dep

    app = TrayApp(settings)
    app._sni = MagicMock()
    app._menu = MagicMock()
    app._recorder = MagicMock()
    app._recorder.is_recording.return_value = False
    app._recorder.get_session_info.return_value = None
    return app


@pytest.fixture
def e2e_output_dir(tmp_path):
    """Temporary directory for intermediate pipeline files."""
    d = tmp_path / "e2e_output"
    d.mkdir()
    return d


@pytest.fixture
def release_tree(tmp_path):
    """A tree where every copy of the version agrees on 1.2.3 — what
    scripts/release_from_tag.py accepts. Tests break one copy at a time."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "tapeback"\nversion = "1.2.3"\n')
    (tmp_path / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "click"\nversion = "8.1.7"\n\n'
        '[[package]]\nname = "tapeback"\nversion = "1.2.3"\nsource = { editable = "." }\n'
    )
    for directory in ("packaging", "packaging/tapeback-llm"):
        (tmp_path / directory).mkdir(exist_ok=True)
        (tmp_path / directory / "PKGBUILD").write_text("pkgname=tapeback\npkgver=1.2.3\npkgrel=1\n")
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n## [1.2.3] — 2026-10-05\n\n### Fixed\n"
        "- The fix.\n\n## [1.2.2] — 2026-10-01\n\n### Added\n- The feature.\n"
    )
    (tmp_path / "README.md").write_text(
        "wget https://github.com/yastcher/tapeback/releases/download/v1.2.3/tapeback_1.2.3_amd64.deb\n"
        "sudo apt install ./tapeback_1.2.3_amd64.deb\n"
        "sudo apt install ./tapeback-tray_1.2.3_all.deb   # tray icon\n"
        "sudo apt install ./tapeback-llm-local_1.2.3_amd64.deb   # local summaries\n"
    )
    return tmp_path


@pytest.fixture
def fake_audio(tmp_path):
    """What the fake `parecord` records: the mic speaks 2 s, then the other side 2 s. A test
    may replace a file, or add `<device>.<n>.wav` for that device's n-th recorder."""
    audio = tmp_path / "fake-audio"
    audio.mkdir()
    create_mono_wav_segments(audio / "fake.mic.wav", 48000, [(2.0, 0.8), (2.0, 0.0)])
    create_mono_wav_segments(audio / "fake.monitor.wav", 48000, [(2.0, 0.0), (2.0, 0.8)])
    return audio


@pytest.fixture
def fake_parecord(tmp_path, monkeypatch, fake_audio):
    """A fake `parecord`, and `pactl`, on PATH and both sources pointed at it; returns a callable
    listing the recorders started. What a test leaves recording is killed after it."""
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    for name in ("parecord", "pactl"):
        (bin_dir / name).write_text(fake_parecord_module.SCRIPTS[name])
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "parecord.log"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_PARECORD_AUDIO", str(fake_audio))
    monkeypatch.setenv("FAKE_PARECORD_LOG", str(log))
    # Named sources skip the @DEFAULT_MONITOR@ probe, which needs a sound server.
    monkeypatch.setenv("TAPEBACK_MONITOR_SOURCE", "fake.monitor")
    monkeypatch.setenv("TAPEBACK_MIC_SOURCE", "fake.mic")
    yield partial(fake_parecord_module.read_calls, log)
    fake_parecord_module.kill_leftovers(bin_dir / "parecord")


@pytest.fixture
def system_timezone():
    """Set the machine's time zone for one test: `system_timezone("Asia/Tokyo")`.

    The C library reads TZ only on tzset(), so the zone is applied with it — and
    restored with it too: a monkeypatched TZ would be put back after this fixture's
    teardown, too late for the tzset that has to follow it."""
    original = os.environ.get("TZ")

    def _set(zone: str) -> None:
        os.environ["TZ"] = zone
        time.tzset()

    yield _set
    if original is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = original
    time.tzset()


@pytest.fixture
def cpu_only(monkeypatch):
    """No GPU for a flow whose model is a stand-in: CUDA would only add a real nvidia-smi
    poll, and make the run depend on the machine it happens to be on."""
    monkeypatch.setenv("TAPEBACK_DEVICE", "cpu")
    monkeypatch.setenv("TAPEBACK_GPU_TELEMETRY", "false")


@pytest.fixture
def ctrl_c(monkeypatch, fake_parecord):
    """The user presses Ctrl+C in `tapeback start`'s wait loop, armed before the command
    runs: `ctrl_c(after_recorders=3, ends_recorders=True)`. It comes once that many
    recorders have captured audio — a person stops a meeting that has been recorded —
    and the loop polls until then. `ends_recorders`: the terminal's SIGINT ends the
    recorders first, as in a real terminal. Only tapeback.cli's `time` is replaced."""

    def arm(after_recorders: int = 2, **options) -> None:
        sleep = fake_parecord_module.interrupt(fake_parecord, after_recorders, **options)
        monkeypatch.setattr(cli_module, "time", SimpleNamespace(sleep=sleep))

    return arm


@pytest.fixture
def ctrl_c_while_recording(ctrl_c):
    """Ctrl+C once both recorders have captured their audio; see `ctrl_c`."""
    ctrl_c()


@pytest.fixture
def recorded(runner, vault_env, fake_audio, fake_parecord, cpu_only, monkeypatch):
    """`recorded(said, seconds, lost={"mic": range(14)})`: that call, recorded by `tapeback
    start` and ended with Ctrl+C (tests/simulated_call.py), and what came of it."""
    for device in ("fake.mic", "fake.monitor"):
        create_mono_wav_segments(fake_audio / f"{device}.wav", 48000, [(0, 0)])

    def record(said: Said, seconds: int, **troubles: Seconds) -> SimulatedCall:
        call = SimulatedCall(fake_parecord, said, seconds, **troubles)
        call.plays(monkeypatch)
        model = mock_whisper_by_channel(call.words("mic"), call.words("monitor"))
        with patch("tapeback._whisper.WhisperModel", return_value=model):
            result = runner.invoke(cli_module.cli, call.START)
        assert [process_state(it.pid) for it in fake_parecord()] == [None] * len(fake_parecord())
        note = vault_env / "meetings" / f"{call.NAME}.md"
        audio = vault_env / "attachments" / "audio" / f"{call.NAME}.wav"
        call.stereo = wav_samples(audio).reshape(-1, 2) if audio.exists() else None
        call.note = note.read_text() if note.exists() else ""
        call.result, call.watch = result, call.said_meanwhile(result.output)
        return call

    return record


@pytest.fixture
def recording_started(vault_env, fake_parecord):
    """`recording_started(name)`: as `tapeback start`, unwatched; the dying ones gone."""

    def begin(session_name: str, clock=None, **options) -> None:
        Recorder(clock=clock).start(Settings(vault_path=vault_env, **options), session_name)
        fake_parecord_module.wait_for_deaths(fake_parecord)

    return begin


@pytest.fixture
def run_gate(tmp_path):
    """Run the real scripts/gate.sh with every command it calls stubbed on PATH.

    Returns a callable: `run_gate(*args, changed=[...], fail="uv run ty check")` runs
    the gate on a branch whose diff against origin/main is `changed` (None: no merge
    base at all), makes the `fail` command exit 1, and gives back the finished process
    and every command the gate invoked, in order. The repository root reads `<root>`.
    """
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    gate = scripts / "gate.sh"
    shutil.copy2(REPO_ROOT / "scripts" / "gate.sh", gate)
    logging_stub = (
        "#!/usr/bin/env bash\n"
        'printf "%s %s\\n" "${0##*/}" "$*" >> "$GATE_LOG"\n'
        'if [ "${0##*/} $*" = "$GATE_FAIL" ]; then exit 1; fi\n'
    )
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for path in (stubs / "uv", stubs / "python3", stubs / "docker", scripts / "deb-smoke.sh"):
        path.write_text(logging_stub)
        path.chmod(0o755)
    # git answers only the two questions the gate asks it.
    git = stubs / "git"
    git.write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in\n'
        '  *merge-base*) [ -n "$GATE_NO_BASE" ] && exit 1; echo base ;;\n'
        '  *"diff --name-only"*) printf "%s" "$GATE_CHANGED" ;;\n'
        "esac\n"
    )
    git.chmod(0o755)
    log = tmp_path / "commands.log"

    def run(
        *args: str, changed: Sequence[str] | None = (), fail: str = ""
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        env = {
            "PATH": f"{stubs}:{os.environ['PATH']}",
            "GATE_LOG": str(log),
            "GATE_FAIL": fail,
            "GATE_NO_BASE": "1" if changed is None else "",
            "GATE_CHANGED": "".join(f"{name}\n" for name in changed or ()),
        }
        result = subprocess.run(
            [gate, *args],
            env=os.environ | env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        lines = log.read_text().splitlines() if log.exists() else []
        return result, [line.replace(str(tmp_path), "<root>").rstrip() for line in lines]

    return run


# What aur-publish.sh asks besides git: curl finds the tag's tarball and hands back the
# same bytes every time, and makepkg --printsrcinfo reads the PKGBUILD it is run next to
# and logs where that was.
_FAKE_CURL = (
    '#!/usr/bin/env bash\ncase "$*" in *http_code*) printf 200 ;; *) printf tarball ;; esac\n'
)
_FAKE_MAKEPKG = (
    '#!/usr/bin/env bash\npwd >> "$MAKEPKG_CWD_LOG"\n'
    "sed -n 's/^pkgname=/pkgbase = /p; s/^pkgver=/pkgver = /p' PKGBUILD\n"
)


@pytest.fixture
def run_aur_publish(tmp_path):
    """Run the real scripts/aur-publish.sh against an AUR of local bare repositories.

    The script and packaging/ are copies of the real ones, git is real, curl and makepkg
    are stubs, and the package of every PKGBUILD starts with an empty repository. Returns
    a callable that runs the script for a version and gives back the finished process
    and, per package, the subjects of the commits its repository holds. Each directory
    makepkg ran in is logged to `makepkg-cwd.log`; the system temp directory is
    `system-tmp/`."""
    # The PKGBUILDs and their hooks only: packaging/ also holds makepkg's output.
    for source in [REPO_ROOT / "packaging" / "PKGBUILD", *REPO_ROOT.glob("packaging/*/PKGBUILD")]:
        target = tmp_path / source.parent.relative_to(REPO_ROOT)
        target.mkdir(parents=True, exist_ok=True)
        for path in (source, *source.parent.glob("*.install")):
            shutil.copy2(path, target)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(REPO_ROOT / "scripts" / "aur-publish.sh", scripts)
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in (("curl", _FAKE_CURL), ("makepkg", _FAKE_MAKEPKG)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    (tmp_path / "system-tmp").mkdir()
    aur = tmp_path / "aur"
    env = os.environ | {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "AUR_REMOTE": aur.as_uri(),
        # Only local repositories: a script that still names the real AUR fails here
        # instead of pushing with the developer's SSH key.
        "GIT_ALLOW_PROTOCOL": "file",
        "MAKEPKG_CWD_LOG": str(tmp_path / "makepkg-cwd.log"),
        "TMPDIR": str(tmp_path / "system-tmp"),
        # The developer's git config (signing, hooks, the default branch) stays out.
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    pkgbuilds = [tmp_path / "packaging" / "PKGBUILD", *(tmp_path / "packaging").glob("*/PKGBUILD")]
    names = sorted(
        line.removeprefix("pkgname=")
        for pkgbuild in pkgbuilds
        for line in pkgbuild.read_text().splitlines()
        if line.startswith("pkgname=")
    )
    for name in names:
        subprocess.run(
            ["git", "init", "-q", "--bare", "-b", "master", aur / f"{name}.git"],
            env=env,
            check=True,
        )

    def run(version: str) -> tuple[subprocess.CompletedProcess[str], dict[str, list[str]]]:
        result = subprocess.run(
            [scripts / "aur-publish.sh", version],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        commits = {}
        for name in names:
            log = subprocess.run(
                ["git", "-C", aur / f"{name}.git", "log", "--format=%s"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            commits[name] = log.stdout.splitlines() if log.returncode == 0 else []
        return result, commits

    return run


# --- WAV file helpers ---


def create_silent_wav(path: Path, duration: float = 1.0, sample_rate: int = 48000) -> None:
    """Create a silent (zero-amplitude) WAV file for testing."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        n_frames = int(duration * sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)


def create_mono_wav(
    path: Path, duration: float = 1.0, sample_rate: int = 48000, amplitude: float = 0.5
) -> None:
    """Create a mono WAV with a 440Hz sine wave at given amplitude."""
    n_frames = int(duration * sample_rate)
    t = np.linspace(0, duration, n_frames, dtype=np.float32)
    samples = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def create_stereo_wav(path, duration, sample_rate, left_amplitude, right_amplitude):
    """Create a stereo WAV with sine wave on each channel at given amplitudes."""
    n_frames = int(duration * sample_rate)
    t = np.linspace(0, duration, n_frames, dtype=np.float32)

    left = (left_amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    right = (right_amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    stereo = np.empty(n_frames * 2, dtype=np.int16)
    stereo[0::2] = left
    stereo[1::2] = right

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


def create_mono_wav_segments(path, sample_rate, segments_spec):
    """Create a mono WAV of 440 Hz sections; segments_spec: list of (duration, amplitude).
    An amplitude of 0 is digital silence."""
    samples = np.concatenate(
        [
            (
                amp * np.sin(2 * np.pi * 440 * np.linspace(0, dur, int(dur * sample_rate))) * 32767
            ).astype(np.int16)
            for dur, amp in segments_spec
        ]
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def wav_samples(path) -> np.ndarray:
    """A 16-bit WAV's samples, channels interleaved."""
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def create_stereo_wav_segments(path, sample_rate, segments_spec):
    """Create a stereo WAV with different amplitudes per time segment.

    segments_spec: list of (duration, left_amp, right_amp)
    """
    all_left = []
    all_right = []

    for duration, left_amp, right_amp in segments_spec:
        n_frames = int(duration * sample_rate)
        t = np.linspace(0, duration, n_frames, dtype=np.float32)
        all_left.append((left_amp * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16))
        all_right.append((right_amp * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16))

    left = np.concatenate(all_left)
    right = np.concatenate(all_right)

    stereo = np.empty(len(left) * 2, dtype=np.int16)
    stereo[0::2] = left
    stereo[1::2] = right

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


# --- Test data constants ---


SAMPLE_MD = """\
---
date: 2026-03-20
time: "14:30"
duration: "00:10:00"
language: en
---

# Meeting 2026-03-20 14:30

[00:00:01] **You:** Hello there.
[00:00:05] **Speaker 1:** Hi, let's discuss the plan.
"""

SAMPLE_TRANSCRIPT_MD = """\
---
date: 2026-03-20
time: "14:30"
duration: "00:10:00"
language: en
tags:
  - meeting
  - transcript
audio: "[[attachments/audio/2026-03-20_14-30-00.wav]]"
---

# Meeting 2026-03-20 14:30

[00:00:01] **You:** Hello there.
[00:00:05] **Speaker 1:** Hi, let's discuss the plan.
"""

VALID_LLM_RESPONSE = json.dumps(
    {
        "brief": "Discussed the project plan and assigned tasks.",
        "action_items": [
            {"assignee": "You", "action": "Send the report", "deadline": "Friday"},
            {"assignee": "Speaker 1", "action": "Review the code", "deadline": None},
        ],
        "key_decisions": ["Use PostgreSQL instead of MongoDB"],
        "is_trivial": False,
    }
)

VALID_LLM_RESPONSE_MINIMAL = json.dumps(
    {
        "brief": "Test summary.",
        "action_items": [],
        "key_decisions": [],
        "is_trivial": False,
    }
)


class HttpError(Exception):
    """Exception with status_code attribute, mimicking SDK exceptions (anthropic, openai)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


# --- Test helpers ---


def load_script(name: str) -> ModuleType:
    """Load `scripts/<name>.py` by path — `scripts/` is not an importable package."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first, as importlib's own recipe does: a dataclass in the script looks
    # its module up in sys.modules while the module is still executing.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def clear_all_provider_env_vars(monkeypatch) -> None:
    """Remove all provider-specific API key env vars.

    Redundant since isolate_settings_sources does the same for every test; kept because
    call sites read as an explicit statement of what the test depends on.
    """
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.env_var, raising=False)


def mock_anthropic_response(text: str, *, thinking: str | None = None) -> MagicMock:
    """A Messages.create response made of the SDK's own blocks: a text block, after a
    thinking block when `thinking` is given."""
    response = MagicMock()
    blocks: list[TextBlock | ThinkingBlock] = [TextBlock(type="text", text=text)]
    if thinking is not None:
        blocks.insert(0, ThinkingBlock(type="thinking", thinking=thinking, signature="sig"))
    response.content = blocks
    return response


@dataclass
class EndpointRequest:
    """One request as it reached the fake endpoint."""

    method: str
    path: str
    headers: bytes
    body: bytes

    @property
    def raw(self) -> bytes:
        return self.headers + self.body


@dataclass
class LlmEndpoint:
    """The fake endpoint as its test sees it."""

    url: str
    requests: list[EndpointRequest] = field(default_factory=list)
    status: int = 200  # what /chat/completions answers with


def _endpoint_handler(endpoint: LlmEndpoint) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _record(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            endpoint.requests.append(
                EndpointRequest(self.command, self.path, bytes(self.headers), body)
            )

        def _reply(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            self._record()
            if endpoint.status != 200:
                self._reply(endpoint.status, {"error": {"message": "endpoint failure"}})
                return
            message = {"role": "assistant", "content": VALID_LLM_RESPONSE}
            self._reply(
                200,
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "local",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                },
            )

        def do_GET(self) -> None:
            self._record()
            model = {"id": "local", "object": "model", "created": 0, "owned_by": "local"}
            self._reply(200, {"object": "list", "data": [model]})

        def log_message(self, format: str, *args: object) -> None:
            pass  # the test output stays the test's

    return Handler


@pytest.fixture
def llm_endpoint():
    """An OpenAI-compatible server on 127.0.0.1, standing in for the API a user names.

    It answers /v1/chat/completions with VALID_LLM_RESPONSE (or `status`) and /v1/models
    with one model, and keeps every request as the bytes that arrived: a test asserts on
    what crossed the wire, not on an object it built itself.
    """
    endpoint = LlmEndpoint(url="")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _endpoint_handler(endpoint))
    endpoint.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield endpoint
    server.shutdown()
    server.server_close()


@pytest.fixture
def fake_nvidia_smi(tmp_path, monkeypatch):
    """nvidia-smi as tapeback queries it, reporting the free VRAM and the throttle
    reasons a test sets; other queries fail, as for a driver that does not report them.
    Call it with (free_mib, reasons, ...): the reasons answer in order, the last one
    for good, so a clamp can release between two looks."""

    def report(free_mib: int, *reasons: str) -> None:
        looks = tmp_path / "fake-nvidia-smi-looks"
        script = tmp_path / "fake-nvidia-smi"
        script.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            "query = ' '.join(sys.argv[1:])\n"
            "if 'memory.free' in query:\n"
            f"    print({free_mib})\n"
            "elif 'clocks_event_reasons.active' in query:\n"
            f"    looks = pathlib.Path({str(looks)!r})\n"
            "    seen = int(looks.read_text()) if looks.exists() else 0\n"
            "    looks.write_text(str(seen + 1))\n"
            f"    answers = {list(reasons)!r}\n"
            "    print(answers[min(seen, len(answers) - 1)])\n"
            "else:\n"
            "    sys.exit(1)\n"
        )
        script.chmod(0o755)
        monkeypatch.setattr(_gpu, "NVIDIA_SMI", str(script))

    return report


FAKE_LLAMA_SERVER = Path(__file__).parent / "fake_llama_server.py"


@dataclass
class FakeLlamaServer:
    """tests/fake_llama_server.py behind an executable, and what it recorded."""

    binary: Path
    model: Path
    log: Path

    def starts(self) -> list[dict]:
        return [entry for entry in self._entries() if "argv" in entry]

    def requests(self) -> list[dict]:
        return [entry for entry in self._entries() if "path" in entry]

    def _entries(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture
def fake_llama_server(tmp_path, monkeypatch) -> FakeLlamaServer:
    """A llama-server stand-in and a model file to point it at. `exec` keeps the
    PID, so tapeback watches the process it started, as with the real binary."""
    binary = tmp_path / "fake-llama" / "llama-server"
    binary.parent.mkdir()
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_LLAMA_SERVER}" "$@"\n')
    binary.chmod(0o755)
    model = tmp_path / "summary-model.gguf"
    model.write_bytes(b"GGUF")
    log = tmp_path / "fake-llama.jsonl"
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(log))
    monkeypatch.setenv("FAKE_LLAMA_REPLIES", VALID_LLM_RESPONSE)
    return FakeLlamaServer(binary, model, log)


def voice_signal(duration: float, sr: int, fundamental: float) -> np.ndarray:
    """Generate a synthetic voice signal with harmonics."""
    t = np.linspace(0, duration, int(duration * sr), dtype=np.float32)
    return (
        np.sin(2 * np.pi * fundamental * t)
        + 0.5 * np.sin(2 * np.pi * fundamental * 2 * t)
        + 0.25 * np.sin(2 * np.pi * fundamental * 3 * t)
    ) * 10000


# --- Session file helpers ---


def create_session_file(session_file, pids=(99998, 99999), wav_dir=None, **overrides):
    """Write a session.json of one recorder per channel, (monitor, mic), and kwargs."""
    wav_dir = wav_dir or Path("/run/user/1000/tapeback/test_session")
    data = {
        "session_name": wav_dir.name,
        "started_at": "2026-03-17T14:30:00",
        "clock": 1773757800.0,
        "owner": os.getpid(),
        "devices": {"monitor": "fake.monitor", "mic": "fake.mic"},
        "takes": {
            channel: [{"path": str(wav_dir / f"{channel}.wav"), "pid": pid, "start": 0.0}]
            for channel, pid in zip(("monitor", "mic"), pids, strict=True)
        },
        **overrides,
    }
    session_file.write_text(json.dumps(data))
    return data


# --- Mock helpers ---


def mock_whisper_transcribe(segments_data):
    """Create a mock WhisperModel that returns given segments.

    segments_data: (start, end, text) tuples, or (start, end, text, words) with words as
    (start, end, word) or (start, end, word, probability) for a test that needs them.
    """
    mock_model = MagicMock()

    mock_info = MagicMock()
    mock_info.language = "en"
    mock_info.language_probability = 0.99
    mock_info.duration = 10.0

    mock_segments = []
    for start, end, text, *rest in segments_data:
        seg = MagicMock()
        seg.start = start
        seg.end = end
        seg.text = f" {text} "
        # faster-whisper words carry their leading space; probability stays clear of
        # the italic threshold.
        seg.words = [
            SimpleNamespace(start=w_start, end=w_end, word=f" {word}", probability=(*sure, 0.9)[0])
            for w_start, w_end, word, *sure in (rest[0] if rest else [])
        ]
        mock_segments.append(seg)

    # Each call to transcribe() returns a fresh iterator
    mock_model.transcribe.side_effect = lambda *a, **kw: (iter(list(mock_segments)), mock_info)

    return mock_model


def mock_whisper_by_channel(mic_segments, monitor_segments):
    """A WhisperModel stand-in that answers per channel, going by the 16 kHz file it is
    handed — so a test can tell who said what — and, like faster-whisper, reports that
    file's real duration. Segments: (start, end, text) tuples."""

    def transcribe(audio, **kwargs):
        segments = mic_segments if "mic_16k" in str(audio) else monitor_segments
        result, info = mock_whisper_transcribe(segments).transcribe(audio, **kwargs)
        with wave.open(str(audio), "rb") as wf:
            info.duration = wf.getnframes() / wf.getframerate()
        return result, info

    model = MagicMock()
    model.transcribe.side_effect = transcribe
    return model
