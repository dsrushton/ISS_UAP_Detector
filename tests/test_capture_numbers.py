"""The numbers the legacy recorder gives captures and their stills."""

from __future__ import annotations

import sys

import pytest

from uapd.pipelines.legacy_v1 import DEFAULT_LEGACY_DIR


@pytest.fixture
def video(tmp_path, monkeypatch):
    if str(DEFAULT_LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_LEGACY_DIR))
    import SOD_Video

    monkeypatch.setattr(SOD_Video, "VIDEO_SAVE_DIR", str(tmp_path))

    def manager(*existing: int):
        for number in existing:
            (tmp_path / f"{number:05d}.avi").write_bytes(b"x")
        made = SOD_Video.VideoManager.__new__(SOD_Video.VideoManager)
        made.recording = False
        made.next_video_number = made._init_video_number()
        return made

    return manager


def test_a_run_starts_after_the_highest_number_not_in_a_gap(video):
    # 3 was deleted. Starting there, the run would write over 4 and 5.
    manager = video(0, 1, 2, 4, 5)
    assert [manager.get_next_video_number() for _ in range(2)] == [6, 7]


def test_first_run_starts_at_zero(video):
    assert video().get_next_video_number() == 0


def test_a_number_on_disk_is_never_given_out(video, tmp_path):
    manager = video(0)
    (tmp_path / "00001.avi").write_bytes(b"x")  # appeared after startup
    assert manager.get_next_video_number() == 2


def test_a_deleted_capture_gives_its_number_back(video, tmp_path):
    manager = video(0, 1)
    number = manager.get_next_video_number()
    recording = tmp_path / f"{number:05d}.avi"
    recording.write_bytes(b"x")
    assert not manager.release_video_number(number)  # still on disk
    recording.unlink()
    assert manager.release_video_number(number)
    assert manager.get_next_video_number() == number  # no gap


def test_only_the_latest_number_goes_back(video):
    manager = video()
    first = manager.get_next_video_number()
    manager.get_next_video_number()
    assert not manager.release_video_number(first)
    assert manager.get_next_video_number() == 2


def test_stills_are_numbered(monkeypatch, tmp_path):
    if str(DEFAULT_LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_LEGACY_DIR))
    import SOD_Capture

    capture = SOD_Capture.CaptureManager.__new__(SOD_Capture.CaptureManager)
    capture.last_save_time = 0
    capture.start_new_video(136)
    names = [capture.get_next_filename(check_interval=False) for _ in range(3)]
    assert names == ["00136-1.jpg", "00136-2.jpg", "00136-3.jpg"]
