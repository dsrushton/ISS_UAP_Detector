from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from tests.test_collect import still_folder
from tests.test_core_pipeline import CONFIG
from uapd.app.jobs import Settings, prelabel_command
from uapd.config import RegionConfig
from uapd.events import EventLog
from uapd.labels import LabelError, load_folder
from uapd.labels.prelabel import prelabel_folder
from uapd.labels.review import VERDICT_DRAFT, VERDICT_OK, Review, read_review, write_review
from uapd.pipeline import STATE_OK, Detection, FrameResult, Region
from uapd.pipelines.core import CorePipeline
from uapd.regions import load_region_model
from uapd.regions.combined import CombinedRegionModel
from uapd.regions.manifest import (
    INPUT_BGR_FRAME,
    KIND_YOLO_BOXES,
    KIND_YOLO_SEG,
    ModelManifest,
    write_manifest,
)
from uapd.regions.schedule import BackgroundRegions, SyncRegions
from uapd.regions.thresholds import (
    LiveThresholds,
    ThresholdsError,
    clear_thresholds,
    default_thresholds,
    model_thresholds,
    thresholds_path,
    write_thresholds,
)


def yolo_manifest(kind=KIND_YOLO_BOXES, classes=("background", "lf", "td")):
    return ModelManifest(
        kind,
        classes,
        INPUT_BGR_FRAME,
        model_args={"confidence": 0.4, "class_confidence": {"lf": 0.7}},
    )


def test_defaults_come_from_the_config_for_box_models_and_the_manifest_for_yolo():
    legacy = default_thresholds(None, RegionConfig())
    assert "background" not in legacy
    assert legacy["lf"] == 0.99 and legacy["space"] == 0.80 and legacy["td"] == 0.25
    assert default_thresholds(yolo_manifest(), RegionConfig()) == {"lf": 0.7, "td": 0.4}


def test_the_file_beside_the_weights_overrides_and_its_removal_restores(tmp_path):
    weights = tmp_path / "best.pt"
    assert thresholds_path(weights) == tmp_path / "best.thresholds.json"
    live = LiveThresholds(weights, {"lf": 0.7, "td": 0.4})
    assert live.reload() is False and live.table == {"lf": 0.7, "td": 0.4}

    write_thresholds(weights, {"lf": 0.3, "moon": 0.1})  # a class the model has not
    assert live.reload() is True
    assert live.table == {"lf": 0.3, "td": 0.4} and live.from_file and live.version == 1
    assert live.reload() is False  # unchanged file: nothing to do

    table = live.table
    live.set({"td": 2.0})
    assert live.table == {"lf": 0.3, "td": 1.0}
    assert table == {"lf": 0.3, "td": 0.4}  # replaced whole, not edited in place

    clear_thresholds(weights)
    assert live.reload() is True and live.table == {"lf": 0.7, "td": 0.4} and not live.from_file

    thresholds_path(weights).write_text("not json")
    with pytest.raises(ThresholdsError):
        live.reload()


def test_sliders_show_each_model_the_classes_it_supplies(tmp_path):
    first, second = tmp_path / "seg.pt", tmp_path / "boxes.pt"
    write_manifest(first, yolo_manifest(KIND_YOLO_SEG, ("background", "space", "earth", "lf")))
    write_manifest(second, yolo_manifest())
    write_thresholds(first, {"earth": 0.2})

    (alone,) = model_thresholds(first, RegionConfig())
    assert alone.classes == {"space": (0.4, 0.4), "earth": (0.2, 0.4), "lf": (0.7, 0.7)}
    one, two = model_thresholds(first, RegionConfig(), second)
    assert list(one.classes) == ["space", "earth"]  # lf comes from the second model
    assert two.classes == {"lf": (0.7, 0.7), "td": (0.4, 0.4)}


class Values:
    def __init__(self, rows):
        self.rows = rows

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


def fake_yolo(monkeypatch, tmp_path):
    class Boxes:
        xyxy = Values([[0.0, 0.0, 100.0, 50.0], [5.0, 5.0, 20.0, 20.0], [30.0, 5.0, 40.0, 20.0]])
        cls = Values([1.0, 0.0, 0.0])
        conf = Values([0.9, 0.8, 0.5])

        def __len__(self):
            return 3

    class Result:
        boxes = Boxes()
        masks = None

    class FakeYolo:
        def __init__(self, weights, task=None):
            self.calls = 0

        def predict(self, frame, **options):
            self.calls += 1
            self.options = options
            return [Result()]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    write_manifest(weights, yolo_manifest())
    return weights


def test_a_yolo_model_filters_its_last_predictions_again_without_running(tmp_path, monkeypatch):
    weights = fake_yolo(monkeypatch, tmp_path)
    model = load_region_model(weights, RegionConfig())
    assert model.refilter() is None  # nothing predicted yet
    frame = np.zeros((50, 100, 3), np.uint8)
    assert [(r.label, r.score) for r in model.detect(frame)] == [("td", 0.9), ("lf", 0.8)]
    assert model._model.options["conf"] == 0.05 and model._model.options["max_det"] == 50

    model.set_thresholds({"lf": 0.45})
    assert [r.score for r in model.refilter()] == [0.9, 0.8, 0.5]
    model.set_thresholds({"lf": 0.85, "td": 0.95})
    assert model.refilter() == []
    assert model._model.calls == 1
    assert model.describe()["thresholds"] == {"lf": 0.85, "td": 0.95}

    # The detector's limit on regions is applied after the thresholds; labelling has none.
    model.set_thresholds({"lf": 0.1, "td": 0.1})
    model.max_boxes = 2
    assert [r.score for r in model.refilter()] == [0.9, 0.8]
    model.max_boxes = None
    assert len(model.refilter()) == 3


def test_a_model_starts_with_the_file_beside_its_weights(tmp_path, monkeypatch):
    weights = fake_yolo(monkeypatch, tmp_path)
    write_thresholds(weights, {"lf": 0.45})
    model = load_region_model(weights, RegionConfig())
    assert len(model.detect(np.zeros((50, 100, 3), np.uint8))) == 3
    assert model.describe()["thresholds_from_file"] is True
    write_thresholds(weights, {"lf": 0.95})
    assert model.reload_thresholds() is True
    assert [r.label for r in model.refilter()] == ["td"]


class LiveModel:
    """A region model with one threshold, counting how often it is run."""

    def __init__(self, classes=("space", "lf")):
        self.live = LiveThresholds("none.pt", dict.fromkeys(classes, 0.5))
        self.calls = 0
        self.scores = {"space": 0.9, "lf": 0.3}

    @property
    def thresholds_version(self):
        return self.live.version

    def thresholds(self):
        return dict(self.live.table)

    def set_thresholds(self, table):
        self.live.set(table)

    def reload_thresholds(self):
        return False

    def describe(self):
        return {"kind": "live"}

    def detect(self, frame):
        self.calls += 1
        return self.refilter()

    def refilter(self):
        if not self.calls:
            return None
        return [
            Region(name, (0.0, 0.0, 939.0, 400.0 if name == "space" else 10.0), score)
            for name, score in self.scores.items()
            if name in self.live.table and score >= self.live.table[name]
        ]

    def close(self):
        pass


@pytest.mark.parametrize("schedule", [SyncRegions, BackgroundRegions])
def test_a_schedule_refilters_between_runs_of_the_model(schedule):
    model = LiveModel()
    regions = schedule(model, cycle_frames=100)
    frame = np.zeros((10, 10, 3), np.uint8)
    try:
        first, source = regions.update(frame, 0)
        assert [r.label for r in first] == ["space"] and source == 0
        assert regions.update(frame, 1)[0] is first  # nothing changed: the same list

        model.set_thresholds({"lf": 0.2})
        second, source = regions.update(frame, 2)
        assert [r.label for r in second] == ["space", "lf"] and source == 0
        assert second is not first and regions.update(frame, 3)[0] is second
        assert model.calls == 1
    finally:
        regions.close()


def test_the_search_area_follows_a_threshold_change():
    model = LiveModel()
    pipeline = CorePipeline(CONFIG, model)
    frame = np.zeros((720, 939, 3), np.uint8)
    assert pipeline.process_cropped(frame, 0).state == STATE_OK
    area = pipeline.search_area
    pipeline.process_cropped(frame, 1)
    assert pipeline.search_area is area

    model.set_thresholds({"space": 0.95})  # space no longer passes
    result = pipeline.process_cropped(frame, 2)
    assert result.state != STATE_OK and result.regions == []
    assert pipeline.search_area is not area and not pipeline.search_area.mask.any()
    assert model.calls == 1 and pipeline.thresholds() == {"space": 0.95, "lf": 0.5}


def test_two_models_each_keep_the_thresholds_of_their_own_classes():
    first, second = LiveModel(("space", "lf")), LiveModel(("space", "lf"))
    both = CombinedRegionModel(first, second)
    both.set_thresholds({"space": 0.1, "lf": 0.2})
    assert first.thresholds() == {"space": 0.1, "lf": 0.5}
    assert second.thresholds() == {"space": 0.5, "lf": 0.2}
    assert both.thresholds() == {"space": 0.1, "lf": 0.2}
    assert both.thresholds_version == 2
    assert both.refilter() is None
    assert [r.label for r in both.detect(None)] == ["space", "lf"]
    assert [r.label for r in both.refilter()] == ["space", "lf"]


def test_an_event_lists_the_thresholds_in_force_during_it(tmp_path):
    def frame(index, detections=()):
        return FrameResult(index=index, state=STATE_OK, regions=[], detections=list(detections))

    hit = Detection(box=(1, 2, 6, 6), metrics={}, track=1)
    log = EventLog(tmp_path, {"source": "test"}, buffer_frames=3)
    log.set_thresholds({"lf": 0.9})
    log.observe(frame(0), False, None)
    log.set_thresholds({"lf": 0.8})  # before the event's lead-in: superseded
    for i in range(1, 6):
        log.observe(frame(i, [hit]), False, None)
    log.set_thresholds({"lf": 0.7})  # within the lead-in
    log.observe(frame(6, [hit]), True, "00001")
    log.set_thresholds({"lf": 0.6})  # while recording
    log.observe(frame(7, [hit]), True, "00001")
    log.close()
    event = json.loads(log.written[0].read_text())
    assert event["first_frame"] == 2
    assert event["thresholds"] == [
        {"from_frame": 1, "thresholds": {"lf": 0.8}},
        {"from_frame": 6, "thresholds": {"lf": 0.7}},
        {"from_frame": 7, "thresholds": {"lf": 0.6}},
    ]


def test_one_frame_is_labelled_again_and_the_folder_becomes_a_draft(tmp_path):
    folder = still_folder(tmp_path)
    names = [sample.image.name for sample in load_folder(folder).samples]

    def detect(found):
        return lambda frame: [Region(found, (0.0, 0.0, 50.0, 50.0), 0.9)]

    prelabel_folder(folder, detect("space"), source="model:abc")
    write_review(folder, Review(VERDICT_OK))
    assert prelabel_folder(folder, detect("iss"), source="model:abc", only=[names[1]]) == {"iss": 1}
    labels = [[a.label for a in s.annotations] for s in load_folder(folder).samples]
    assert labels == [["space"], ["iss"], ["space"]]
    assert read_review(folder).verdict == VERDICT_DRAFT
    with pytest.raises(LabelError, match="no frame"):
        prelabel_folder(folder, detect("iss"), only=["missing.jpg"])


def test_the_relabel_command_names_the_frame_and_the_thresholds(tmp_path):
    weights = tmp_path / "best.pth"
    weights.write_bytes(b"")
    command = prelabel_command(
        Settings(weights=str(weights)), tmp_path, frames=["a.jpg"], thresholds={"iss": 0.2}
    )
    assert command[-4:] == ["--frame", "a.jpg", "--threshold", "iss=0.20"]
