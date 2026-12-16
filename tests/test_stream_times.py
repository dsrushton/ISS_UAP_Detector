"""When the YouTube broadcast stops and starts again (legacy/SOD_Stream.py)."""

from __future__ import annotations

import datetime
import sys

import pytest

from uapd.pipelines.legacy_v1 import DEFAULT_LEGACY_DIR


@pytest.fixture
def stream():
    if str(DEFAULT_LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_LEGACY_DIR))
    try:
        import SOD_Stream
    except ImportError:  # the YouTube packages are not installed
        pytest.skip("SOD_Stream needs the YouTube API packages")
    return SOD_Stream


def at(hour, minute, second=0):
    return datetime.datetime(2026, 12, 14, hour, minute, second)


def test_the_stream_stops_at_the_next_11_59(stream):
    stops = stream.STREAM_STOP_TIMES
    assert stream.seconds_until(stops, at(9, 0)) == 2 * 3600 + 59 * 60
    assert stream.seconds_until(stops, at(12, 0)) == 11 * 3600 + 59 * 60
    assert stream.seconds_until(stops, at(23, 58, 30)) == 30
    assert stream.seconds_until(stops, at(0, 0)) == 11 * 3600 + 59 * 60


def test_a_stream_started_in_the_minute_off_runs_to_the_next_stop(stream):
    assert stream.seconds_until(stream.STREAM_STOP_TIMES, at(11, 59, 30)) == 12 * 3600 - 30


def test_it_starts_again_at_12(stream):
    resumes = stream.STREAM_RESUME_TIMES
    assert stream.seconds_until(resumes, at(11, 59, 5)) == 55
    assert stream.seconds_until(resumes, at(23, 59, 20)) == 40  # midnight is the next day


def test_stopping_by_hand_calls_off_the_start_at_12(stream, monkeypatch):
    manager = stream.StreamManager.__new__(stream.StreamManager)
    manager.is_streaming = True
    manager.cycle_count = 0
    manager.youtube_api = None
    manager.frames_queue = None
    manager.stream_cycle_timer = None
    manager._resume_cancelled = stream.threading.Event()
    started = []

    def stop():
        manager.is_streaming = False
        return True

    monkeypatch.setattr(manager, "_graceful_stop_streaming", stop)
    monkeypatch.setattr(manager, "start_streaming", lambda queue: started.append(1) or True)
    manager._resume_cancelled.set()  # as stop_streaming does
    manager._cycle_stream()
    assert started == []
    manager._resume_cancelled.clear()
    monkeypatch.setattr(stream, "seconds_until", lambda times, now=None: 0.01)
    manager.is_streaming = True
    manager._cycle_stream()
    assert started == [1]
