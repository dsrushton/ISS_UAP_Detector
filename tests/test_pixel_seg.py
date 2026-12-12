from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from uapd.config import RegionConfig
from uapd.labels import KIND_POLYGON, Annotation, Sample
from uapd.labels.pixelmap import UNKNOWN, class_map, confusion, overlap_scores, regions_map
from uapd.labels.store import write_folder
from uapd.pipeline import Region
from uapd.regions.fields import fill_space_holes
from uapd.train.config import TrainConfig


def square(x1, y1, x2, y2):
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def test_unlabelled_pixels_are_unknown_not_station():
    labels = ["space", "iss", "earth"]
    boxes = [(0, 0, 40, 30), (30, 0, 60, 30), (0, 40, 100, 60)]
    outlines = [square(0, 0, 40, 30), square(30, 0, 60, 30), square(0, 40, 100, 60)]
    out = class_map(labels, boxes, outlines, 100, 60)
    assert out[10, 10] == 0 and out[50, 50] == 1 and out[10, 50] == 2
    # Space wins where it overlaps the station: the station is what space leaves.
    assert out[10, 35] == 0
    # No outline here (right of the station, above the Earth): not known.
    assert out[10, 90] == UNKNOWN and out[35, 10] == UNKNOWN


def test_flare_boxes_and_bare_boxes_say_nothing_about_pixels():
    labels = ["space", "lf", "iss", "panel"]
    boxes = [(0, 0, 100, 35), (10, 10, 30, 30), (60, 0, 100, 60), (40, 40, 50, 50)]
    outlines = [square(0, 0, 100, 35), (), (), square(40, 40, 50, 50)]
    out = class_map(labels, boxes, outlines, 100, 60)
    assert out[20, 20] == UNKNOWN  # under the lens flare
    assert out[5, 80] == 0  # the station's bare box draws nothing over space
    assert out[45, 45] == 2  # an outlined panel is station
    # No outlines at all: nothing is known.
    assert (class_map(["space"], [(0, 0, 10, 10)], (), 20, 20) == UNKNOWN).all()


def test_regions_are_scored_against_the_labels_pixel_by_pixel():
    truth = np.full((10, 10), UNKNOWN, np.uint8)
    truth[:, :5] = 0
    truth[:5, 5:] = 2
    regions = [
        Region("space", (0, 0, 5, 10), 0.9),  # a box: its whole area
        Region("iss", (5, 0, 10, 10), 0.8, square(5, 0, 9, 2)),  # only 3 rows of station
        Region("lf", (0, 0, 10, 10), 0.99),  # not a field: ignored
    ]
    said = regions_map(regions, 10, 10)
    scores = overlap_scores(confusion(truth, said))
    assert scores["iou"]["space"] == 1.0 and scores["iou"]["earth"] is None
    assert scores["iou"]["iss"] == 0.6  # 15 of 25 station pixels, none wrongly
    assert scores["mean_iou"] == 0.8
    assert scores["unsaid"] == round(10 / 75, 4) and scores["pixels"] == 75


def test_small_islands_inside_space_become_space_and_large_ones_stay():
    space = np.ones((100, 100), bool)
    station = np.zeros((100, 100), bool)
    space[10:13, 10:13] = False  # a speck called station
    station[10:13, 10:13] = True
    space[20:22, 20:22] = False  # a speck in no class
    space[40:80, 40:80] = False  # a module
    station[40:80, 40:80] = True
    space[:, 95:] = False  # station at the frame edge: not an island
    station[:, 95:] = True
    new_space, new_station = fill_space_holes([space, station], ["space", "iss"], 0.02)
    assert new_space[11, 11] and not new_station[11, 11]
    assert new_space[20, 20]
    assert not new_space[60, 60] and new_station[60, 60]
    assert not new_space[50, 97] and new_station[50, 97]


def test_a_pixel_below_its_class_threshold_is_in_no_class():
    pytest.importorskip("torch")
    from uapd.regions.pixel_seg import class_masks

    probabilities = np.array([[[0.9, 0.45]], [[0.05, 0.35]], [[0.05, 0.2]]], np.float32)
    space, earth, station = class_masks(probabilities, [0.5, 0.5, 0.5])
    assert space.tolist() == [[True, False]]
    assert not earth.any() and not station.any()
    assert class_masks(probabilities, [0.4, 0.5, 0.5])[0].tolist() == [[True, True]]


def make_outlined_folder(folder, frames=6, size=(96, 64)):
    """Frames with dark space on the left, a grey station on the right."""
    folder.mkdir(parents=True)
    width, height = size
    samples = []
    for index in range(frames):
        image = np.zeros((height, width, 3), np.uint8)
        image[:, width // 2 :] = 150
        path = folder / f"frame_{index}.jpg"
        cv2.imwrite(str(path), image)
        half = width // 2
        samples.append(
            Sample(
                path,
                (
                    Annotation(
                        "space", (0, 0, half, height), KIND_POLYGON, square(0, 0, half, height)
                    ),
                    Annotation(
                        "iss",
                        (half, 0, width, height),
                        KIND_POLYGON,
                        square(half, 0, width, height),
                    ),
                ),
                group=str(folder),
            )
        )
    write_folder(folder, samples)
    return folder


def test_training_run_produces_weights_the_detector_loads(tmp_path):
    pytest.importorskip("torchvision")
    from uapd.regions import load_region_model
    from uapd.train import Reporter, run_training

    make_outlined_folder(tmp_path / "data" / "frames_1")
    config = TrainConfig(
        kind="pixel-seg",
        init="none",
        epochs=1,
        batch_size=2,
        warmup_steps=1,
        val_fraction=0.34,
        workers=0,
    )
    quiet = Reporter(stream=open(tmp_path / "log.txt", "w"), machine=True)  # noqa: SIM115
    run = run_training(config, [tmp_path / "data"], tmp_path / "models", quiet, device="cpu")
    assert run["status"] == "finished" and len(run["epochs"]) == 1
    val = run["epochs"][0]["val"]
    assert val["map"] == val["mean_iou"] and set(val["iou"]) == {"space", "earth", "iss"}
    assert val["iou"]["earth"] is None  # no Earth labelled: not scored

    best = tmp_path / "models" / next((tmp_path / "models").iterdir()).name / "best.pth"
    manifest = json.loads(best.with_suffix(".json").read_text())
    assert manifest["kind"] == "pixel-seg" and manifest["input"] == "rgb-normalized"
    assert manifest["classes"] == ["background", "space", "earth", "iss"]
    assert manifest["trained"]["data"]["frame_size"] == [96, 64]
    assert run["best_as_regions"]["model_kind"] == "pixel-seg"

    model = load_region_model(best, RegionConfig())
    assert model.describe()["thresholds"] == {"space": 0.5, "earth": 0.5, "iss": 0.5}
    regions = model.detect(np.zeros((64, 96, 3), np.uint8))
    assert all(r.outline and r.label in ("space", "earth", "iss") for r in regions)
    # A changed threshold is applied to the frame already seen, without the network.
    model.set_thresholds({"space": 1.0, "earth": 1.0, "iss": 1.0})
    assert model.refilter() == []

    # Continue from those weights, with them as the baseline on the same frames.
    again = run_training(
        config.replace(init=str(best)),
        [tmp_path / "data"],
        tmp_path / "models2",
        quiet,
        device="cpu",
        baseline=best,
    )
    assert again["baseline"]["model_kind"] == "pixel-seg"
    assert again["result"]["baseline_map"] == again["baseline"]["val"]["mean_iou"]
