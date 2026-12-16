"""The logs say how many frames were evaluated and how long each region model took."""

from __future__ import annotations

import sys

import pytest

from uapd.config import Config
from uapd.eval import run_eval
from uapd.pipelines.core import CorePipeline
from uapd.regions.combined import CombinedRegionModel
from uapd.timing import (
    EVALUATED,
    MODEL,
    SEARCH,
    Timings,
    report_lines,
)

from .test_core_pipeline import FakeRegionModel, Frames, feed_frame

CONFIG = Config.from_dict({"regions": {"cycle_frames": 4}})
SPOT = (640, 300, 12, 150)


def test_the_report_times_every_frame_and_the_model():
    pipeline = CorePipeline(CONFIG, FakeRegionModel())
    # Too small to pass: one rejected candidate on each frame.
    small = feed_frame((700, 400, 2, 150))
    report = run_eval(pipeline, Frames([small] * 8), frame_mode="all")

    assert report["summary"]["frames"] == 8 and report["summary"]["rejected"] == 8
    timings = report["run"]["timings_ms"]
    assert timings[EVALUATED]["count"] == 8 and timings[SEARCH]["count"] == 8
    assert timings[MODEL + "fake"]["count"] == 2  # frames 0 and 4


def test_two_models_used_as_one_are_timed_each_alone():
    class Named(FakeRegionModel):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def describe(self):
            return {"kind": "fake", "weights": f"models/{self.name}/best.pth"}

    pipeline = CorePipeline(CONFIG, CombinedRegionModel(Named("one"), Named("two")))
    for i in range(5):
        pipeline.process(feed_frame(), i)
    taken = pipeline.timings.take()
    assert taken[MODEL + "fake one/best.pth"][0] == 2
    assert taken[MODEL + "fake two/best.pth"][0] == 2
    assert not [name for name in taken if name == MODEL + "combined"]


def test_the_detectors_lines_of_the_performance_report():
    timings = Timings()
    for _ in range(900):
        timings.add(EVALUATED, 0.002)
        timings.add(SEARCH, 0.0015)
    for seconds in (0.040, 0.060):
        timings.add(MODEL + "pixel-seg run/best.pth", seconds)
    text = "\n".join(report_lines(timings.take(), 30.0))
    assert "Evaluated: 30.0 frames a second (every frame handled)" in text
    assert "Detection: 2.0 ms a frame (the search 1.5)" in text
    assert "pixel-seg run/best.pth: 50.0 ms a run, 60.0 at worst, 2 runs" in text
    assert report_lines({}, 30.0) == ["Evaluated: no frames"]


def test_the_live_detector_gives_the_logger_its_lines(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from uapd.runtime.live import LEGACY_DIR, CoreDetector

    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))
    import SOD_Detections
    import SOD_Logger

    monkeypatch.chdir(tmp_path)  # the logger makes ./logs where it is run
    detector = CoreDetector(
        lambda: CorePipeline(CONFIG, FakeRegionModel()), SOD_Detections.DetectionResults
    )
    assert detector.initialize_model()
    logger = SOD_Logger.StatusLogger()
    detector.set_logger(logger)
    crop = (CONFIG.frame.crop_left, CONFIG.frame.crop_right)
    for _ in range(6):
        detector.process_frame(feed_frame(SPOT), crop_left=crop[0], crop_right=crop[1])

    lines = logger.extra_lines(0.1)
    assert lines[0].startswith("Evaluated: 60.0 frames a second")
    assert any("fake" in line and "ms a run" in line for line in lines)
    detector.cleanup()


def test_frames_are_tallied_by_what_the_models_did_meanwhile():
    import threading

    from uapd.timing import FRAME_ALONE, FRAME_BESIDE, FRAME_INSIDE, timed_detect

    timings = Timings()
    model = FakeRegionModel()
    frame = feed_frame()

    timings.frame_started()
    timings.frame_finished(0.019)  # nothing ran

    timings.frame_started()
    timed_detect(model, frame, timings)  # on the frame's own thread
    timings.frame_finished(0.118)

    # A run on another thread that starts before a frame and ends after the next.
    running, finish = threading.Event(), threading.Event()

    class Slow(FakeRegionModel):
        def detect(self, frame):
            running.set()
            finish.wait(5)
            return super().detect(frame)

    worker = threading.Thread(target=timed_detect, args=(Slow(), frame, timings))
    worker.start()
    assert running.wait(5)
    for _ in range(2):
        timings.frame_started()
        timings.frame_finished(0.027)
    finish.set()
    worker.join(5)

    timings.frame_started()
    timings.frame_finished(0.019)  # the run is over

    taken = timings.take()
    assert taken[FRAME_ALONE][0] == 2
    assert taken[FRAME_INSIDE][0] == 1
    assert taken[FRAME_BESIDE][0] == 2

    taken[EVALUATED] = (5, 0.01, 0.002)
    lines = report_lines(taken, 30.0)
    assert "By frame:  no model running: 19.0 ms of work, 19.0 at worst, 2 frames" in lines
    assert any("a model running in the background: 27.0 ms" in line for line in lines)
    assert any("the models run inside the frame: 118.0 ms" in line for line in lines)
