import datetime
import json
import os
import time
from unittest.mock import MagicMock, patch

from tapeback._session import read_session
from tapeback.recorder import Recorder, detect_devices, session_dir
from tapeback.settings import Settings


def test_detect_devices_auto_dynamic(settings):
    """Auto-detect should use @DEFAULT_MONITOR@/@DEFAULT_SOURCE@ when supported."""
    with (
        patch("tapeback.recorder.shutil.which", return_value="/usr/bin/pactl"),
        patch("tapeback.recorder._probe_source", return_value=True),
    ):
        monitor, mic = detect_devices(settings)

    assert monitor == "@DEFAULT_MONITOR@"
    assert mic == "@DEFAULT_SOURCE@"


def test_detect_devices_auto_fallback(settings):
    """Auto-detect should fall back to pactl info when dynamic refs not supported."""
    pactl_output = json.dumps(
        {
            "default_sink_name": "alsa_output.pci-0000_00_1f.3.analog-stereo",
            "default_source_name": "alsa_input.pci-0000_00_1f.3.analog-stereo",
        }
    )

    with (
        patch("tapeback.recorder.shutil.which", return_value="/usr/bin/pactl"),
        patch("tapeback.recorder._probe_source", return_value=False),
        patch("tapeback.recorder.subprocess.run") as mock_run,
    ):
        mock_run.return_value = MagicMock(stdout=pactl_output, returncode=0)

        monitor, mic = detect_devices(settings)

    assert monitor == "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"
    assert mic == "alsa_input.pci-0000_00_1f.3.analog-stereo"


def test_detect_devices_explicit(tmp_vault):
    """Explicit device names should be returned without calling pactl."""
    s = Settings(
        vault_path=tmp_vault,
        monitor_source="my_monitor",
        mic_source="my_mic",
    )

    with patch("tapeback.recorder.subprocess.run") as mock_run:
        monitor, mic = detect_devices(s)
        mock_run.assert_not_called()

    assert monitor == "my_monitor"
    assert mic == "my_mic"


def test_start_creates_session_file(tmp_path, settings):
    """start() writes session.json: one recorder per channel, each with its pid, file and
    device, owned by the process that started it, on the recorder's clock."""
    instant = datetime.datetime(2026, 12, 14, 6, 16, 23, tzinfo=datetime.UTC)
    recorder = Recorder(state_dir=tmp_path / "state", clock=lambda: instant)
    tokyo = settings.model_copy(update={"timezone": "Asia/Tokyo"})
    with (
        patch("tapeback.recorder.detect_devices", return_value=("monitor_dev", "mic_dev")),
        patch("tapeback.recorder.shutil.which", return_value="/usr/bin/parecord"),
        patch("tapeback.recorder.os.posix_spawnp", side_effect=[12345, 12346]),
    ):
        assert recorder.start(tokyo, session_name="test_session") == "test_session"

    directory = session_dir(tokyo, "test_session")
    assert json.loads(recorder.session_file.read_text()) == {
        "session_name": "test_session",
        "started_at": "2026-12-14T15:16:23+09:00",
        "clock": 1797228983.0,
        "ticks": 1797228983.0,
        "owner": os.getpid(),
        "rate": 48000,
        "devices": {"monitor": "monitor_dev", "mic": "mic_dev"},
        "takes": {
            "monitor": [{"path": str(directory / "monitor.wav"), "pid": 12345, "start": 0.0}],
            "mic": [{"path": str(directory / "mic.wav"), "pid": 12346, "start": 0.0}],
        },
        "your_name": "You",
        "other_name": "",
    }


def test_a_session_json_from_before_takes_is_read_as_one_take_per_channel(tmp_path):
    """A tapeback upgraded during a recording finds the session the old one wrote: its
    stop must still end and process it, and nobody may restart its recorders."""
    session_file = tmp_path / "session.json"
    session_file.write_text(
        json.dumps(
            {
                "pid_monitor": 4001,
                "pid_mic": 4002,
                "session_name": "meeting",
                "monitor_path": "/s/meeting/monitor.wav",
                "mic_path": "/s/meeting/mic.wav",
                "started_at": "2026-12-14T15:16:23+09:00",
            }
        )
    )

    assert read_session(session_file) == {
        "session_name": "meeting",
        "started_at": "2026-12-14T15:16:23+09:00",
        "clock": 0.0,
        "owner": 0,
        "rate": 0,
        "devices": {},
        "takes": {
            "monitor": [{"path": "/s/meeting/monitor.wav", "pid": 4001, "start": 0.0}],
            "mic": [{"path": "/s/meeting/mic.wav", "pid": 4002, "start": 0.0}],
        },
    }


def test_a_recording_is_timed_by_a_clock_that_stands_still_while_the_machine_sleeps(tmp_path):
    before = time.monotonic()

    assert before <= Recorder(state_dir=tmp_path).ticks() <= time.monotonic()


def test_no_recorder_is_started_under_a_stop_that_has_claimed_the_session(
    recording_started, fake_parecord
):
    recording_started("meeting")
    recorder = Recorder()
    session = json.loads(recorder.session_file.read_text())
    recorder.session_file.write_text(json.dumps({**session, "stopping": os.getpid()}))

    assert recorder.restart("mic") is None
    assert len(fake_parecord()) == 2
