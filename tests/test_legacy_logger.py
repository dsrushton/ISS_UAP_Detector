"""The performance report of the legacy loop: what it prints must be what happened."""

from __future__ import annotations

import sys

import pytest

from uapd.runtime.live import LEGACY_DIR


@pytest.fixture
def logger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the logger makes ./logs where it is run
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))
    import SOD_Logger

    return SOD_Logger.StatusLogger()


def take_report(logger, seconds, stream_frames=0):
    stats, logger._stats = logger._stats, {}
    return logger.report_lines(stats, logger._slow_frames, stream_frames, seconds)


def test_the_report_counts_every_frame_and_names_the_slowest(logger):
    logger.set_expected_fps(50.0)  # 20 ms a frame
    for index in range(100):
        work = 0.050 if index == 7 else 0.010
        logger.log_operation_time("frame_read", 0.001)
        logger.log_operation_time("detection", 0.004)
        logger.log_operation_time("debug_view", 0.002)
        logger.log_operation_time("display", 0.001)
        logger.log_operation_time("total_iteration", work)
        logger.log_operation_time("main_loop_cycle", 0.120 if index == 7 else 0.020)
    lines = take_report(logger, seconds=2.0)
    text = "\n".join(lines)
    assert "50.0 a second processed (the source is 50.0)" in text
    assert "10.4 ms of work on average, 50.0 ms at worst; 20.0 ms is available" in text
    assert "detection 4.0, drawing 2.0, window 1.0" in text
    assert "recording, restream and the rest 3.4" in text
    assert "1 of 100 frames took longer than was available" in text
    assert "Longest wait between two frames: 120 ms" in text
    assert lines[-1] == "Restream:  off"


def test_the_report_gives_the_restream_rate_and_copes_with_no_frames(logger):
    assert take_report(logger, seconds=30.0) == ["No frames were processed."]
    logger.log_operation_time("total_iteration", 0.010)
    assert take_report(logger, seconds=30.0, stream_frames=1800)[-1] == (
        "Restream:  60.0 frames a second sent"
    )
