"""The detector the live app gives the legacy main loop, with the region model faked."""

from __future__ import annotations

import dataclasses
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from uapd.config import Config  # noqa: E402
from uapd.pipelines.core import CorePipeline  # noqa: E402
from uapd.runtime.live import LEGACY_DIR, CoreDetector  # noqa: E402

from .test_core_pipeline import FakeRegionModel  # noqa: E402

CONFIG = Config()
LEFT, RIGHT = CONFIG.frame.crop_left, CONFIG.frame.crop_right


@pytest.fixture
def detector():
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))
    import SOD_Detections

    made = CoreDetector(
        lambda: CorePipeline(CONFIG, FakeRegionModel()), SOD_Detections.DetectionResults
    )
    assert made.initialize_model()
    yield made
    made.cleanup()


def feed(*squares):
    frame = np.zeros((720, 1280, 3), np.uint8)
    for x, y, size, value in squares:
        frame[y : y + size, x : x + size] = value
    return frame


def test_only_confirmed_tracks_reach_the_legacy_loop(detector, capsys):
    frame = feed((640, 300, 12, 150))
    first = detector.process_frame(frame, crop_left=LEFT, crop_right=RIGHT)
    second = detector.process_frame(frame, crop_left=LEFT, crop_right=RIGHT)
    third = detector.process_frame(frame, crop_left=LEFT, crop_right=RIGHT)

    # Pending: outlined in the debug view, but not an anomaly, so nothing is recorded.
    assert first.anomalies == [] and second.anomalies == []
    assert len(first.contours) == 1
    assert third.anomalies == [(640 - LEFT, 300, 12, 12)]
    assert third.metadata["anomaly_metrics"][0]["contrast"] == 150.0
    assert "Track 1 confirmed" in capsys.readouterr().out


def test_results_have_what_the_display_needs(detector):
    out = detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    width = 1280 - LEFT - RIGHT
    assert out.rcnn_boxes == {"space": [[0.0, 0.0, float(width), 720.0]]}
    assert out.rcnn_scores == {"space": [0.99]}
    assert out.darkness_detected is False
    assert out.space_mask.shape == (720, width)
    assert len(out.space_contours) == 1
    assert out.metadata["all_space_boxes"] == out.rcnn_boxes["space"]
    assert out.frame_number == 0


def test_a_flash_is_reported_as_a_transient(detector, capsys):
    flash = feed((640, 300, 12, 150))
    empty = feed()
    results = [
        detector.process_frame(f, crop_left=LEFT, crop_right=RIGHT)
        for f in (flash, flash, empty, empty, empty)
    ]
    assert all(r.anomalies == [] for r in results)
    assert detector.transients == 1
    assert (
        "Transient ignored: 12x12 px at (475, 300), seen on 2 frame(s)" in capsys.readouterr().out
    )


def test_test_frames_arrive_cropped_and_refresh_regions(detector):
    cropped = feed((640, 300, 12, 150))[:, LEFT : 1280 - RIGHT]
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    calls = detector.pipeline.region_model.calls
    out = detector.process_frame(cropped, is_test_frame=True)
    assert detector.pipeline.region_model.calls == calls + 1
    assert out.metadata["test_frame"] is True
    assert len(out.contours) == 1


def test_avoid_boxes_from_the_display_are_applied(detector):
    frame = feed((640, 300, 12, 150))
    for _ in range(3):
        out = detector.process_frame(
            frame, avoid_boxes=[(400, 250, 520, 350)], crop_left=LEFT, crop_right=RIGHT
        )
    assert out.anomalies == []
    assert detector.last_result.rejected[0].gates == ("avoid_box",)


def test_outlined_regions_are_drawn_as_shapes_and_box_results_are_left_alone(detector):
    from uapd.pipeline import Region
    from uapd.runtime.live import REGION_OUTLINES, draw_with_outlines

    calls = []

    def draw_boxes(frame, detections):
        calls.append({k: list(v) for k, v in detections.rcnn_boxes.items()})
        return frame.copy()

    colours = {"space": (0, 0, 255), "lf": (0, 255, 255)}
    frame = np.zeros((720, 939, 3), np.uint8)

    # A box model's results go straight to the legacy drawing.
    plain = detector.process_frame(feed())
    assert REGION_OUTLINES not in plain.metadata
    picture = draw_with_outlines(draw_boxes, frame, plain, colours)
    assert calls[-1] == plain.rcnn_boxes and not picture.any()

    # A segmentation model's regions: the outlined class loses its rectangle and
    # gets its shape; a class with only a box keeps the rectangle.
    triangle = ((100.0, 100.0), (400.0, 100.0), (100.0, 400.0))
    result = detector.last_result
    result.regions[:] = [
        Region("space", (100, 100, 400, 400), 0.9, triangle),
        Region("lf", (500, 500, 540, 540), 0.8),
    ]
    shaped = detector._to_legacy(result, 0, False)
    assert [label for label, _, _ in shaped.metadata[REGION_OUTLINES]] == ["space"]
    picture = draw_with_outlines(draw_boxes, frame, shaped, colours)
    assert calls[-1] == {"space": [], "lf": [[500, 500, 540, 540]]}
    assert shaped.rcnn_boxes["space"] == [[100, 100, 400, 400]]  # put back for the loop
    assert picture[100, 250].tolist() == [0, 0, 255]  # along the outline's top edge
    assert picture[399, 399].tolist() == [0, 0, 0]  # the box's far corner is not drawn
    assert picture[150, 150].tolist() == [0, 0, 0]  # space is a line: nothing inside it

    # Earth and the station are shaded all over, with no line round them, and
    # where two pieces overlap the shading is no stronger.
    colours["earth"] = (200, 100, 0)
    square = ((500.0, 100.0), (700.0, 100.0), (700.0, 300.0), (500.0, 300.0))
    shifted = tuple((x + 100, y) for x, y in square)
    result.regions[:] = [
        Region("earth", (500, 100, 700, 300), 0.9, square),
        Region("earth", (600, 100, 800, 300), 0.7, shifted),
    ]
    shaped = detector._to_legacy(result, 0, False)
    picture = draw_with_outlines(draw_boxes, np.full_like(frame, 100), shaped, colours)
    inside, edge, both = (picture[y, x].tolist() for y, x in ((290, 550), (300, 550), (200, 650)))
    assert inside == edge == both == [130, 100, 70]
    assert picture[200, 450].tolist() == [100, 100, 100]  # outside is untouched


def test_changed_thresholds_are_picked_up_and_passed_on(detector, capsys, monkeypatch):
    seen = []
    detector.on_thresholds = seen.append
    monkeypatch.setattr(detector.pipeline, "reload_thresholds", lambda: True)
    monkeypatch.setattr(detector.pipeline, "thresholds", lambda: {"lf": 0.5})
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)  # frame 0: looked at
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)  # frame 1: not
    assert seen == [{"lf": 0.5}]
    assert "Thresholds now: lf 0.50" in capsys.readouterr().out


def test_the_regions_are_refreshed_once_when_asked(detector):
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    calls = detector.pipeline.region_model.calls
    detector.refresh_next = True  # a test clip is about to take the feed's place
    out = detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    assert detector.pipeline.region_model.calls == calls + 1
    assert out.metadata["test_frame"] is False
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    assert detector.pipeline.region_model.calls == calls + 1


def test_the_panel_shows_sensitivity_and_stores_the_score_needed(tmp_path):
    from uapd.regions.thresholds import ModelThresholds
    from uapd.runtime.panel import sensitivity, shown_table, threshold

    models = [ModelThresholds(tmp_path / "best.pth", {"lf": (0.99, 0.99), "td": (0.25, 0.25)})]
    assert shown_table(models) == [{"lf": 0.01, "td": 0.75}]
    assert threshold(sensitivity(0.4)) == 0.4


def test_settings_from_the_panel_are_used_from_the_next_frame(detector, capsys):
    told = []
    detector.on_settings = told.append
    dot = (640, 300, 2, 150)  # 2 px: under the least size of 3
    for _ in range(4):
        out = detector.process_frame(feed(dot), crop_left=LEFT, crop_right=RIGHT)
    assert out.anomalies == []
    detector.settings.put({"min_dimension": 2, "min_area": 4})
    for _ in range(4):
        out = detector.process_frame(feed(dot), crop_left=LEFT, crop_right=RIGHT)
    assert len(out.anomalies) == 1
    assert told == [{"min_dimension": 2, "min_area": 4}]
    assert detector.pipeline.config.candidates.min_dimension == 2
    assert "Detection settings now: min_dimension 2, min_area 4" in capsys.readouterr().out

    detector.settings.put({"no_such_setting": 1})
    detector.process_frame(feed(dot), crop_left=LEFT, crop_right=RIGHT)
    assert "Settings not changed" in capsys.readouterr().out
    assert told == [{"min_dimension": 2, "min_area": 4}]


def test_the_share_of_darkness_that_stops_detection_can_be_changed(detector):
    detector.settings.put({"darkness_area_threshold": 0.1})
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    assert detector.pipeline.config.regions.darkness_area_threshold == 0.1
    assert detector.settings_made["darkness_area_threshold"] == 0.1


def test_the_number_of_flares_that_stops_detection_can_be_changed(detector):
    detector.settings.put({"max_lens_flares": 8})
    detector.process_frame(feed(), crop_left=LEFT, crop_right=RIGHT)
    assert detector.pipeline.config.regions.max_lens_flares == 8
    assert detector.settings_made["max_lens_flares"] == 8


def test_the_panels_darkness_fields_stand_for_a_share_of_the_picture():
    from uapd.framestate import frame_state
    from uapd.pipeline import STATE_DARK, STATE_OK, Region
    from uapd.runtime.panel import darkness_fields, darkness_threshold

    assert darkness_threshold(True, 40) == 0.4
    assert darkness_fields(0.4) == (True, 40)
    assert darkness_fields(darkness_threshold(False, 25))[0] is False
    # Unticked, a total-darkness region over the whole picture stops nothing.
    regions = [
        Region(label="td", score=0.9, box=(0, 0, 200, 100)),
        Region(label="space", score=0.9, box=(0, 0, 200, 100)),
    ]
    off = dataclasses.replace(CONFIG.regions, darkness_area_threshold=darkness_threshold(False, 5))
    low = dataclasses.replace(CONFIG.regions, darkness_area_threshold=darkness_threshold(True, 5))
    assert frame_state(regions, (100, 200), off)[0] == STATE_OK
    assert frame_state(regions, (100, 200), low)[0] == STATE_DARK


def test_a_held_test_frame_runs_the_region_model_only_when_asked(detector):
    cropped = feed()[:, LEFT : 1280 - RIGHT]
    detector.holding_still = detector.refresh_next = True
    detector.process_frame(cropped, is_test_frame=True)
    calls = detector.pipeline.region_model.calls
    detector.process_frame(cropped, is_test_frame=True)
    assert detector.pipeline.region_model.calls == calls


def test_t_goes_to_the_next_test_and_after_the_last_to_the_first():
    from uapd.runtime.live import next_test_index

    assert next_test_index(None, 4) == 0  # none running: the first
    assert [next_test_index(i, 4) for i in range(4)] == [1, 2, 3, 0]
    assert next_test_index(0, 1) == 0  # only the test frames


def test_the_legacy_keys_step_through_the_test_frames_and_enter_leaves(monkeypatch):
    import sys

    from uapd.pipelines.legacy_v1 import DEFAULT_LEGACY_DIR

    if str(DEFAULT_LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_LEGACY_DIR))
    try:
        import SOD_Main
    except ImportError:
        pytest.skip("the legacy app's packages are not installed")
    app = SOD_Main.SpaceObjectDetectionSystem.__new__(SOD_Main.SpaceObjectDetectionSystem)
    app.test_images = [object(), object(), object()]
    app.inject_test_frames, app.current_test_image, app.fps = 0, 0, 60
    app.next_test()
    assert (app.inject_test_frames, app.current_test_image) == (60, 0)
    app.inject_test_frames = 17  # part of the way through the first
    app.next_test()
    assert (app.inject_test_frames, app.current_test_image) == (60, 1)
    app.next_test()
    app.next_test()
    assert app.current_test_image == 0  # after the last, the first again
    app.stop_tests()
    assert app.inject_test_frames == 0


def test_the_panel_sends_only_what_changed():
    from uapd.runtime.panel import NUMBERS, SWITCHES, changed

    applied = {"min_contrast": 23, "top_margin": 3, "filter_lf": True}
    assert changed({"min_contrast": 23, "top_margin": 6, "filter_lf": False}, applied) == {
        "top_margin": 6,
        "filter_lf": False,
    }
    names = {f.name for f in dataclasses.fields(CONFIG.candidates)}
    assert {name for name, *_ in NUMBERS} | {name for name, _ in SWITCHES} <= names


def test_a_capture_that_started_on_the_no_feed_card_is_deleted(tmp_path):
    from uapd.runtime.live import delete_capture, started_on_the_card

    # No feed first seen on frame 1000 at 60 frames a second, 2.2 s to look back.
    assert started_on_the_card(started=900, now=1000, fps=60.0, seconds=2.2)
    assert not started_on_the_card(started=860, now=1000, fps=60.0, seconds=2.2)  # 2.3 s before
    assert not started_on_the_card(started=900, now=1000, fps=60.0, seconds=0)  # switched off

    videos, stills = tmp_path / "AVI", tmp_path / "JPG"
    videos.mkdir()
    stills.mkdir()
    for name in ("00007.avi", "00008.avi"):
        (videos / name).write_bytes(b"x")
    # Stills are numbered (00007-1.jpg); those of older captures are lettered.
    for name in ("00007-1.jpg", "00007-b.jpg", "00008-1.jpg", "00070-a.jpg"):
        (stills / name).write_bytes(b"x")
    gone = delete_capture(videos, stills, 7)
    assert sorted(p.name for p in gone) == ["00007-1.jpg", "00007-b.jpg", "00007.avi"]
    assert sorted(p.name for p in videos.iterdir()) == ["00008.avi"]
    assert sorted(p.name for p in stills.iterdir()) == ["00008-1.jpg", "00070-a.jpg"]
    assert delete_capture(videos, stills, 7) == []


def test_nothing_is_saved_for_test_material(capsys):
    from types import SimpleNamespace

    from uapd.runtime.live import nothing_saved

    stopped = []
    video = SimpleNamespace(recording=True, stop_recording=lambda: stopped.append(True))
    capture = object()
    system = SimpleNamespace(video=video, capture=capture)

    with nothing_saved(system, off=False):
        assert system.video is video and system.capture is capture
    assert not stopped

    try:
        with nothing_saved(system, off=True):
            # The legacy loop finds no recorder and no still writer to start.
            assert system.video is None and system.capture is None
            raise RuntimeError("the frame failed")
    except RuntimeError:
        pass
    assert stopped == [True]  # the feed's recording ended where the test began
    assert system.video is video and system.capture is capture
    assert "stopped the recording" in capsys.readouterr().out
