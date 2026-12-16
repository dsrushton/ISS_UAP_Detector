from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_labels import make_csv_folder, make_xml_folder
from uapd.cli import main
from uapd.config import ConfigError, RegionConfig
from uapd.train.config import TrainConfig
from uapd.train.data import DataError, plan_data
from uapd.train.metrics import ImageBoxes, score


def test_train_config_rejects_unknown_and_invalid_settings(tmp_path):
    with pytest.raises(ConfigError, match="unknown training setting"):
        TrainConfig.from_dict({"epoch": 3})
    with pytest.raises(ConfigError, match="background is added automatically"):
        TrainConfig.from_dict({"classes": ["background", "space"]})
    profile = tmp_path / "train.toml"
    profile.write_text('epochs = 3\nclasses = ["space", "earth"]\n[aliases]\nsky = "space"\n')
    config = TrainConfig.load(profile)
    assert (config.epochs, config.classes, config.aliases) == (
        3,
        ("space", "earth"),
        {"sky": "space"},
    )
    assert config.fingerprint() != TrainConfig().fingerprint()


def test_plan_maps_notebook_names_and_splits_by_position(tmp_path):
    folder = make_csv_folder(tmp_path / "frames_1", frames=10)
    plan = plan_data([tmp_path], TrainConfig())
    assert [it.image.name for it in plan.val] == ["frame_8.jpg", "frame_9.jpg"]
    assert len(plan.train) == 8
    # Space -> space (class 1) by case; Earth_broad -> earth (class 2) by alias.
    assert plan.train[0].labels == (1, 2)
    assert plan.report["classes"]["earth"] == {"train_boxes": 8, "val_boxes": 2}
    assert plan.report["folders"][0]["image_size"] == [160, 120]
    assert plan.report["folders"][0]["folder"] == str(folder)
    assert any("'sun' has no training boxes" in w for w in plan.report["warnings"])


def test_unknown_labels_and_bad_boxes_are_counted_not_trained(tmp_path):
    rows = [[0, 0, 50, 50, "Space"], [0, 0, 9, 9, "e_t"], [5, 5, 0, 10, "ISS"]]
    make_csv_folder(tmp_path / "f", frames=5, rows=rows)
    plan = plan_data([tmp_path / "f"], TrainConfig())
    assert plan.train[0].labels == (1,)
    assert plan.report["dropped_unknown_labels"] == {"e_t": 5}
    assert plan.report["dropped_bad_boxes"] == 5
    with pytest.raises(DataError, match=r"e_t \(5\)"):
        plan_data([tmp_path / "f"], TrainConfig(unknown_labels="error"))


def test_january_xml_labels_need_no_mapping_and_moon_is_left_out(tmp_path):
    objects = [("space", 0, 0, 160, 60), ("panel", 5, 5, 40, 30), ("moon", 100, 10, 110, 20)]
    make_xml_folder(tmp_path / "sample_1" / "frames_1", frames=5, objects=objects)
    make_csv_folder(tmp_path / "old" / "frames_1", frames=5)
    plan = plan_data([tmp_path], TrainConfig())
    by_folder = {f["folder"]: f["format"] for f in plan.report["folders"]}
    assert sorted(by_folder.values()) == ["csv-frames", "voc-xml (2ndTrainingXMLs)"]
    xml_item = next(it for it in plan.train if it.image.name == "00000.jpg")
    assert xml_item.labels == (1, 8)  # space, panel
    assert plan.report["dropped_unknown_labels"] == {"moon": 5}
    assert any("different label sets" in w for w in plan.report["warnings"])


def test_whole_folders_can_be_held_out(tmp_path):
    make_csv_folder(tmp_path / "a", frames=4)
    make_csv_folder(tmp_path / "b", frames=3)
    plan = plan_data([tmp_path], TrainConfig(val_folders=("b",)))
    assert (len(plan.train), len(plan.val)) == (4, 3)
    assert {it.image.parent.name for it in plan.val} == {"b"}


def test_a_held_out_path_does_not_hold_out_other_folders_of_that_name(tmp_path):
    make_csv_folder(tmp_path / "one" / "frames_5", frames=4)
    make_csv_folder(tmp_path / "two" / "frames_5", frames=3)
    by_path = plan_data([tmp_path], TrainConfig(val_folders=(str(tmp_path / "two" / "frames_5"),)))
    assert (len(by_path.train), len(by_path.val)) == (4, 3)
    by_name = plan_data([tmp_path], TrainConfig(val_folders=("frames_5",)))
    assert (len(by_name.train), len(by_name.val)) == (0, 7)


def test_held_out_folders_and_a_share_of_the_others(tmp_path):
    make_csv_folder(tmp_path / "a", frames=10)
    make_csv_folder(tmp_path / "b", frames=3)
    config = TrainConfig(
        val_folders=("b",), val_folders_and_split=True, val_split="random", val_fraction=0.2
    )
    plan = plan_data([tmp_path], config)
    assert (len(plan.train), len(plan.val)) == (8, 5)
    assert {it.image.parent.name for it in plan.train} == {"a"}
    assert sorted(it.image.parent.name for it in plan.val) == ["a", "a", "b", "b", "b"]
    assert any("held-out folders" in w for w in plan.report["warnings"])


def test_a_path_without_labels_is_an_error(tmp_path):
    with pytest.raises(DataError, match="no labelled frames"):
        plan_data([tmp_path], TrainConfig())


def test_map_scores_matches_by_class_and_overlap():
    truth = [ImageBoxes(np.array([[0, 0, 10, 10], [20, 20, 40, 40]]), ("space", "earth"))]
    perfect = [ImageBoxes(truth[0].boxes, ("space", "earth"), (0.9, 0.8))]
    assert score(perfect, truth, ["space", "earth", "sun"])["ap"] == {
        "space": 1.0,
        "earth": 1.0,
        "sun": None,
    }
    assert score(perfect, truth, ["space", "earth", "sun"])["map"] == 1.0
    # Right place, wrong class; and right class, too little overlap.
    wrong = [
        ImageBoxes(np.array([[0, 0, 10, 10], [30, 30, 50, 50]]), ("earth", "earth"), (0.9, 0.8))
    ]
    assert score(wrong, truth, ["space", "earth"])["map"] == 0.0
    # A second box on an already matched object is a false alarm ranked below the hit.
    double = [ImageBoxes(np.array([[0, 0, 10, 10], [0, 0, 10, 9]]), ("space", "space"), (0.9, 0.8))]
    assert score(double, truth, ["space"])["ap"]["space"] == 1.0
    empty = [ImageBoxes(np.zeros((0, 4)), (), ())]
    assert score(empty, truth, ["space"])["map"] == 0.0


def test_train_check_reports_without_training(tmp_path, capsys):
    make_csv_folder(tmp_path / "frames_1", frames=5)
    assert main(["train", "--data", str(tmp_path), "--check", "--progress-json"]) == 0
    out = capsys.readouterr().out
    assert "4 training images, 1 validation images" in out
    event = json.loads(next(line for line in out.splitlines() if line.startswith("@uapd "))[6:])
    assert event["event"] == "check" and event["train_images"] == 4
    assert main(["train", "--check"]) == 2


def test_model_input_modes():
    torch = pytest.importorskip("torch")
    from uapd.regions.rcnn import IMAGENET_MEAN, IMAGENET_STD, model_input

    bgr = torch.zeros(3, 2, 2)
    bgr[0] = 1.0  # a pure blue frame as OpenCV gives it
    rgb = model_input(bgr, "rgb")
    assert rgb[2].min() == 1.0 and rgb[:2].max() == 0.0
    legacy = model_input(bgr, "legacy-v1")
    # V1's input: blue stays in the first channel and is normalised with the red statistics.
    assert legacy[0, 0, 0] == pytest.approx((1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0])
    # As best_map_model.pth was trained: RGB first, then the same extra normalisation.
    trained = model_input(bgr, "rgb-normalized")
    assert trained[2, 0, 0] == pytest.approx((1 - IMAGENET_MEAN[2]) / IMAGENET_STD[2])
    assert trained[0, 0, 0] == pytest.approx((0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0])


def test_training_frames_flip_with_their_boxes(tmp_path):
    torch = pytest.importorskip("torch")
    import cv2

    from uapd.train.data import Item
    from uapd.train.rcnn import Frames

    image = np.zeros((40, 60, 3), np.uint8)
    image[5:15, 10:30] = 255  # a white block, top left
    cv2.imwrite(str(tmp_path / "a.png"), image)
    item = Item(tmp_path / "a.png", ((10.0, 5.0, 30.0, 15.0),), (3,))
    plain, target = Frames([item])[0]
    assert target["boxes"].tolist() == [[10.0, 5.0, 30.0, 15.0]]
    seen = set()
    torch.manual_seed(0)
    for _ in range(40):
        flipped, target = Frames([item], hflip=True, vflip=True)[0]
        x1, y1, x2, y2 = (int(v) for v in target["boxes"][0])
        seen.add((x1, y1, x2, y2))
        assert flipped[:, y1:y2, x1:x2].min() == 1.0  # the box still covers the block
        assert flipped.sum() == plain.sum()
    assert seen == {(10, 5, 30, 15), (30, 5, 50, 15), (10, 25, 30, 35), (30, 25, 50, 35)}


def test_training_run_produces_weights_the_detector_loads(tmp_path):
    pytest.importorskip("torchvision")
    from uapd.regions import load_region_model
    from uapd.train import Reporter, run_training

    make_csv_folder(tmp_path / "data" / "frames_1", frames=6, size=(96, 64))
    config = TrainConfig(
        init="none",
        epochs=1,
        batch_size=2,
        min_size=64,
        max_size=96,
        learning_rate=0.0001,
        warmup_steps=1,
        val_fraction=0.34,
        workers=0,
    )
    quiet = Reporter(stream=open(tmp_path / "log.txt", "w"), machine=True)  # noqa: SIM115
    run = run_training(config, [tmp_path / "data"], tmp_path / "models", quiet, device="cpu")
    assert run["status"] == "finished" and len(run["epochs"]) == 1
    best = tmp_path / "models" / next((tmp_path / "models").iterdir()).name / "best.pth"
    assert run["result"]["best_weights"] == str(best)
    assert json.loads((best.parent / "run.json").read_text())["data"]["train_images"] == 4

    model = load_region_model(best, RegionConfig())
    info = model.describe()
    assert info["input"] == "rgb" and info["manifest"] is True
    assert info["classes"][:2] == ["background", "space"]
    assert isinstance(model.detect(np.zeros((64, 96, 3), np.uint8)), list)
    # The manifest's input can be overridden from the config.
    assert load_region_model(best, RegionConfig(input="legacy-v1")).describe()["input"] == (
        "legacy-v1"
    )

    # Continue from those weights, scoring them as the baseline on the same images.
    again = run_training(
        config.replace(init=str(best)),
        [tmp_path / "data"],
        tmp_path / "models2",
        quiet,
        device="cpu",
        baseline=best,
    )
    assert again["baseline"]["input"] == "rgb"
    assert again["baseline"]["val"]["images"] == 2
    assert "@uapd " in (tmp_path / "log.txt").read_text()

    # With no improvement allowed for, training stops after the first epoch that
    # fails to beat the one before it.
    impatient = run_training(
        config.replace(epochs=5, patience=1, min_improvement=10.0),
        [tmp_path / "data"],
        tmp_path / "models3",
        quiet,
        device="cpu",
    )
    assert len(impatient["epochs"]) == 2 and impatient["result"]["stopped_early"] is True


def test_yolo_box_labels_are_centre_and_size(tmp_path):
    from uapd.train import TRAINERS
    from uapd.train.data import Item
    from uapd.train.yolo_seg import box_lines

    assert "yolo-boxes" in TRAINERS
    triangle = ((10.0, 10.0), (60.0, 10.0), (10.0, 50.0))
    item = Item(
        tmp_path / "a.jpg",
        ((0.0, 0.0, 100.0, 50.0), (10.0, 10.0, 60.0, 50.0), (-20.0, 10.0, 0.0, 30.0)),
        (2, 1, 1),
        ((), triangle, ()),
    )
    # The whole frame; the box round an outline; a box wholly off the frame is dropped.
    assert box_lines(item, 100, 50) == [
        "1 0.50000 0.50000 1.00000 1.00000",
        "0 0.35000 0.60000 0.50000 0.80000",
    ]


def test_a_yolo_box_model_is_loaded_by_its_manifest(tmp_path, monkeypatch):
    import sys
    import types

    import numpy as np

    from uapd.config import RegionConfig
    from uapd.regions import load_region_model
    from uapd.regions.manifest import INPUT_BGR_FRAME, KIND_YOLO_BOXES, ModelManifest
    from uapd.regions.manifest import write_manifest as write_model_manifest

    class Values:
        def __init__(self, rows):
            self.rows = rows

        def cpu(self):
            return self

        def tolist(self):
            return self.rows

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
            self.task = task

        def predict(self, frame, **options):
            self.options = options
            return [Result()]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    write_model_manifest(
        weights,
        ModelManifest(
            KIND_YOLO_BOXES,
            ("background", "lf", "td"),
            INPUT_BGR_FRAME,
            model_args={"confidence": 0.4, "class_confidence": {"lf": 0.7}},
        ),
    )
    model = load_region_model(weights, RegionConfig())
    regions = model.detect(np.zeros((50, 100, 3), np.uint8))
    assert model.describe()["kind"] == KIND_YOLO_BOXES
    # The network is run low and filtered afterwards (uapd.regions.thresholds).
    assert model._model.task == "detect" and model._model.options["conf"] == 0.05
    # The lens flare at 0.5 is under its own confidence of 0.7; no region has an outline.
    assert [(r.label, r.score) for r in regions] == [("td", 0.9), ("lf", 0.8)]
    assert all(not r.outline for r in regions)


def test_yolo_labels_use_the_outline_where_there_is_one(tmp_path):
    from uapd.labels import KIND_POLYGON, Annotation, Sample
    from uapd.labels.store import write_folder
    from uapd.train.yolo_seg import label_lines

    folder = make_csv_folder(tmp_path / "frames_1", frames=1)
    for old in folder.glob("*.csv"):
        old.unlink()
    image = next(folder.glob("*.jpg"))
    triangle = ((10.0, 10.0), (60.0, 10.0), (10.0, 50.0))
    write_folder(
        folder,
        [
            Sample(
                image,
                (
                    Annotation("space", (10, 10, 60, 50), KIND_POLYGON, triangle),
                    Annotation("lf", (20, 20, 40, 30)),
                ),
                group="g",
            )
        ],
    )
    item = plan_data([folder], TrainConfig(val_fraction=0.0)).train[0]
    assert item.outlines == (triangle, ())
    space, flare = label_lines(item, width=100, height=100)
    assert space == "0 0.10000 0.10000 0.60000 0.10000 0.10000 0.50000"
    assert flare.split()[0] == "3" and len(flare.split()) == 9  # a rectangle: four points


def test_random_split_is_seeded_and_spread_through_the_folder(tmp_path):
    make_csv_folder(tmp_path / "frames_1", frames=50)
    config = TrainConfig(val_split="random")
    plan = plan_data([tmp_path], config)
    names = [it.image.name for it in plan.val]
    assert (len(plan.train), len(names)) == (40, 10)
    assert not {it.image.name for it in plan.train} & set(names)
    # Not the tail, and the same again with the same settings.
    assert names != [f"frame_{i}.jpg" for i in range(40, 50)]
    assert names == [it.image.name for it in plan_data([tmp_path], config).val]
    assert any("picked at random" in w for w in plan.report["warnings"])
    with pytest.raises(ConfigError, match="val_split"):
        TrainConfig(val_split="shuffle").validated()


def test_mirrored_validation_mirrors_boxes_with_the_frame(tmp_path):
    pytest.importorskip("torch")
    from uapd.train.rcnn import Frames

    make_csv_folder(tmp_path / "f", frames=1, rows=[[10, 20, 50, 60, "Space"]])
    items = plan_data([tmp_path / "f"], TrainConfig(val_fraction=0.0)).train
    plain_image, plain = Frames(items)[0]
    image, target = Frames(items, mirror=True)[0]
    # CSV rows are x, y, width, height; the frame is 160 wide.
    assert plain["boxes"].tolist() == [[10.0, 20.0, 60.0, 80.0]]
    assert target["boxes"].tolist() == [[100.0, 20.0, 150.0, 80.0]]
    assert (image == plain_image.flip(2)).all()


def test_a_folder_can_be_thinned_to_evenly_spread_training_frames(tmp_path):
    make_csv_folder(tmp_path / "frames_1", frames=20)
    make_csv_folder(tmp_path / "frames_2", frames=4)
    config = TrainConfig(val_fraction=0.5, train_frames_per_folder=5)
    plan = plan_data([tmp_path], config)
    long = [it.image.name for it in plan.train if it.image.parent.name == "frames_1"]
    everything = sorted(p.name for p in (tmp_path / "frames_1").glob("*.jpg"))
    # Five of the ten training frames, every second one; validation is untouched.
    assert long == everything[:10:2]
    assert sum(1 for it in plan.train if it.image.parent.name == "frames_2") == 2
    assert len(plan.val) == 12


def test_auto_optimizer_is_for_the_outline_trainer_only():
    assert TrainConfig(kind="yolo-seg", optimizer="auto").validated().optimizer == "auto"
    with pytest.raises(ConfigError, match="auto is for the yolo trainers"):
        TrainConfig(optimizer="auto").validated()
    with pytest.raises(ConfigError, match="mosaic"):
        TrainConfig(mosaic=1.5).validated()


def test_block_split_takes_one_run_per_folder_with_a_gap_and_keeps_short_folders_whole(tmp_path):
    make_csv_folder(tmp_path / "clip" / "frames_1", frames=40)
    for n in range(30):
        make_csv_folder(tmp_path / "stills" / f"still_{n:02d}", frames=4)
    config = TrainConfig(val_split="block", val_fraction=0.25, val_gap=3, val_whole_below=10)
    plan = plan_data([tmp_path], config)
    names = sorted(p.name for p in (tmp_path / "clip" / "frames_1").glob("*.jpg"))
    val = [names.index(it.image.name) for it in plan.val if it.image.parent.name == "frames_1"]
    train = [names.index(it.image.name) for it in plan.train if it.image.parent.name == "frames_1"]
    assert val == list(range(val[0], val[0] + 10))
    assert all(i < val[0] - 3 or i > val[-1] + 3 for i in train)
    left_out = set(range(40)) - set(val) - set(train)
    beside = set(range(val[0] - 3, val[0])) | set(range(val[-1] + 1, val[-1] + 4))
    assert left_out == beside & set(range(40))
    # Each folder of stills is on one side only, and some are on each.
    sides = {}
    for part, items in (("train", plan.train), ("val", plan.val)):
        for it in items:
            if it.image.parent.name.startswith("still_"):
                sides.setdefault(it.image.parent.name, set()).add(part)
    assert all(len(s) == 1 for s in sides.values())
    held = sum(1 for s in sides.values() if s == {"val"})
    assert 0 < held < 30
    # The same folders are held out again, and still are with more folders beside them.
    make_csv_folder(tmp_path / "stills" / "still_99", frames=4)
    again = plan_data([tmp_path], config)
    assert {it.image for it in plan.val} <= {it.image for it in again.val}


def test_touching_pieces_of_one_class_are_trained_as_one_outline():
    from uapd.train.data import Item
    from uapd.train.yolo_seg import fuse_touching, label_lines

    def square(x1, y1, x2, y2):
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    left, right, apart = square(10, 10, 40, 40), square(40, 10, 70, 40), square(100, 10, 120, 40)
    other = square(20, 20, 60, 30)  # another class, lying across the first two
    pieces = [(3, left), (1, other), (3, right), (3, apart)]
    fused = fuse_touching(pieces, 160, 120)
    station = [points for label, points in fused if label == 3]
    # The two that meet are one outline spanning both; the one apart is untouched.
    assert len(station) == 2 and apart in station
    joined = next(points for points in station if points != apart)
    xs, ys = [x for x, _ in joined], [y for _, y in joined]
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((10, 70, 10, 40), abs=1)
    assert [points for label, points in fused if label == 1] == [other]

    item = Item(
        Path("f.jpg"),
        tuple((0, 0, 1, 1) for _ in pieces),
        (3, 1, 3, 3),
        (left, other, right, apart),
    )
    assert len(label_lines(item, 160, 120)) == 4
    assert len(label_lines(item, 160, 120, merge_touching=True)) == 3
    # A ring made of two halves becomes one outline with its hole cut in.
    top = ((10, 10), (90, 10), (90, 50), (70, 50), (70, 30), (30, 30), (30, 50), (10, 50))
    bottom = ((10, 50), (30, 50), (30, 70), (70, 70), (70, 50), (90, 50), (90, 90), (10, 90))
    (ring,) = fuse_touching([(2, top), (2, bottom)], 160, 120)
    import cv2

    mask = np.zeros((120, 160), np.uint8)
    cv2.fillPoly(mask, [np.array(ring[1], np.int32)], 255)
    assert mask[20, 50] == 255 and mask[80, 50] == 255 and mask[50, 50] == 0


def test_flipped_validation_trains_on_every_frame_and_flips_labels_with_the_picture(tmp_path):
    from uapd.train.data import Item
    from uapd.train.yolo_seg import flipped_item

    make_csv_folder(tmp_path / "frames_1", frames=10)
    make_csv_folder(tmp_path / "frames_2", frames=10)
    config = TrainConfig(
        kind="yolo-seg", val_split="flipped", val_fraction=0.2, hflip=False, vflip=False
    )
    plan = plan_data([tmp_path], config)
    # Nothing is held back; a fifth of each folder is validation as well, flipped.
    assert len(plan.train) == 20 and all(not item.flip for item in plan.train)
    assert [item.flip for item in plan.val] == ["h", "v", "hv", "h"]
    assert {item.image for item in plan.val} < {item.image for item in plan.train}
    assert any("flipped copies" in line for line in plan.report["warnings"])

    outline = ((10.0, 20.0), (50.0, 20.0), (50.0, 40.0))
    item = Item(Path("f.jpg"), ((10.0, 20.0, 50.0, 40.0),), (1,), (outline,), flip="hv")
    moved = flipped_item(item, 200, 100)
    assert moved.boxes == ((150.0, 60.0, 190.0, 80.0),) and moved.flip == ""
    assert moved.outlines == (((190.0, 80.0), (150.0, 80.0), (150.0, 60.0)),)
    across = flipped_item(Item(Path("f.jpg"), item.boxes, (1,), (outline,), flip="h"), 200, 100)
    assert across.boxes == ((150.0, 20.0, 190.0, 40.0),)


def test_the_box_trainer_shows_flipped_validation_frames_flipped(tmp_path):
    pytest.importorskip("torch")
    from uapd.train.rcnn import Frames

    make_csv_folder(tmp_path / "frames_1", frames=6, size=(96, 64))
    config = TrainConfig(val_split="flipped", val_fraction=0.5, hflip=False, vflip=False)
    plan = plan_data([tmp_path], config)
    assert [item.flip for item in plan.val] == ["h", "v", "hv"]
    plain = {item.image: Frames([item])[0] for item in plan.train}
    for number, item in enumerate(plan.val):
        image, target = Frames(plan.val)[number]
        before, was = plain[item.image]
        dims = [d for d, letter in ((2, "h"), (1, "v")) if letter in item.flip]
        assert bool((image == before.flip(dims)).all())
        x1, y1, x2, y2 = was["boxes"][0].tolist()
        if "h" in item.flip:
            x1, x2 = 96 - x2, 96 - x1
        if "v" in item.flip:
            y1, y2 = 64 - y2, 64 - y1
        assert target["boxes"][0].tolist() == pytest.approx([x1, y1, x2, y2])
