import datetime
import json
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tapeback import _session
from tapeback._session import read_session
from tapeback.recorder import NoActiveRecording, Recorder, detect_devices, session_dir
from tapeback.settings import Settings
from tests.fake_parecord import gone, wait_until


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
        patch("tapeback._session.born", side_effect={12345: "8001", 12346: "8002"}.get),
    ):
        session = recorder.start(tokyo, session_name="test_session")

    assert json.loads(recorder.session_file.read_text()) == session
    directory = session_dir(tokyo, "test_session")
    speech, summary = session.pop("speech"), session.pop("summary")
    assert (speech["stt_backend"], speech["stt_model"]) == ("local", "large-v3-turbo")
    assert (summary["llm_provider"], summary["llm_base_url"]) == ("anthropic", "")
    assert session == {
        "session_name": "test_session",
        "started_at": "2026-12-14T15:16:23+09:00",
        "clock": 1797228983.0,
        "ticks": 1797228983.0,
        "owner": os.getpid(),
        "rate": 48000,
        "devices": {"monitor": "monitor_dev", "mic": "mic_dev"},
        "takes": {
            "monitor": [
                {
                    "path": str(directory / "monitor.wav"),
                    "pid": 12345,
                    "born": "8001",
                    "start": 0.0,
                }
            ],
            "mic": [
                {"path": str(directory / "mic.wav"), "pid": 12346, "born": "8002", "start": 0.0}
            ],
        },
        "your_name": "You",
        "other_name": "",
        "summarize": True,
        "mask_pii": False,
        "mask_terms": "",
        "vault": {
            "vault_path": str(settings.vault_path),
            "meetings_dir": "meetings",
            "attachments_dir": "attachments/audio",
        },
        "over": ["vault_path"],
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


@pytest.mark.parametrize(
    ("last_wrote", "ran_until"),
    [
        pytest.param(30, 90.0, id="it wrote to its file as it ended"),
        pytest.param(120, 0.0, id="it ended at once"),
        pytest.param(None, 0.0, id="it left no file"),
    ],
)
def test_a_stop_says_until_when_a_recorder_it_finds_dead_ran(
    recording_started, fake_parecord, monkeypatch, last_wrote, ran_until
):
    """Counted from the moment the stop came, not from when the last recorder had ended. How it
    is counted hours later: tests/regressions/test_a_recording_stopped_the_next_day.py."""
    clock = SimpleNamespace(now=datetime.datetime(2026, 12, 14, 6, 16, 23, tzinfo=datetime.UTC))
    ends_them = _session.wait_and_kill

    def takes_long(pids):
        ends_them(pids)
        clock.now += datetime.timedelta(seconds=5)

    monkeypatch.setattr(_session, "wait_and_kill", takes_long)
    monkeypatch.setattr("tapeback.recorder.time.time", lambda: clock.now.timestamp())
    recording_started("meeting", lambda: clock.now)
    recorder = Recorder(clock=lambda: clock.now)
    (mic,) = json.loads(recorder.session_file.read_text())["takes"]["mic"]
    os.kill(mic["pid"], signal.SIGKILL)
    assert wait_until(lambda: gone(mic["pid"]))
    clock.now += datetime.timedelta(seconds=120)
    if last_wrote is None:
        Path(mic["path"]).unlink()
    else:
        wrote = clock.now.timestamp() - last_wrote
        os.utime(mic["path"], (wrote, wrote))

    session = recorder.stop()

    assert session["stopped"] == 120.0
    assert [session["takes"][channel][-1]["until"] for channel in ("monitor", "mic")] == [
        120.0,
        ran_until,
    ]


def test_a_call_whose_recorders_had_both_been_seen_to_die_lasted_to_the_stop(recording_started):
    """The person was still in it: the watch went on trying to restart them."""
    clock = SimpleNamespace(now=datetime.datetime(2026, 12, 14, 6, 16, 23, tzinfo=datetime.UTC))
    recording_started("meeting", lambda: clock.now)
    recorder = Recorder(clock=lambda: clock.now)
    recorder.note_take("mic", ended=7.5)
    recorder.note_take("monitor", ended=9.0)
    clock.now += datetime.timedelta(seconds=120)

    session = recorder.stop()

    assert session["stopped"] == 120.0
    (mic,), (monitor,) = session["takes"]["mic"], session["takes"]["monitor"]
    assert (mic["ended"], monitor["ended"]) == (7.5, 9.0)
    assert "until" not in mic.keys() | monitor.keys()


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


def test_a_stop_where_nothing_was_ever_recorded_says_so(tmp_path):
    with pytest.raises(NoActiveRecording, match=r"^No recording in progress\.$"):
        Recorder(state_dir=tmp_path / "no state yet").stop()


def test_a_stop_says_nothing_of_when_to_a_session_an_older_tapeback_wrote(recording_started):
    recording_started("meeting")
    recorder = Recorder()
    session = json.loads(recorder.session_file.read_text())
    del session["ticks"]
    recorder.session_file.write_text(json.dumps(session))

    stopped = recorder.stop()

    assert "stopped" not in stopped
    assert all("until" not in row[-1] for row in stopped["takes"].values())
