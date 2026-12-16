"""Synthetic objects: drawing, hiding behind what is not sky, planting and scoring."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from uapd import synth
from uapd.labels import Annotation, Sample, load_folder
from uapd.labels.review import read_review
from uapd.labels.store import write_folder
from uapd.synth import SynthObject


def _object(**changes):
    values = dict(
        id=1, kind="dot", start_frame=0, frames=10, x=50.0, y=40.0, vx=2.0, vy=0.0,
        size=6.0, stretch=1.0, angle=0.0, peak=200.0, flicker=0.0, flicker_period=10.0,
        tint=(1.0, 1.0, 1.0),
    )  # fmt: skip
    return SynthObject(**{**values, **changes})


def test_an_object_is_drawn_where_it_says_and_moves():
    frame = np.zeros((80, 120, 3), np.uint8)
    record = synth.draw(frame, _object(), 3)
    assert record["centre"] == [56.0, 40.0]
    assert frame[40, 56].max() >= 195 and frame[40, 20].max() == 0
    x, y, w, h = record["box"]
    assert x <= 56 <= x + w and y <= 40 <= y + h and 6 <= w <= 12
    assert record["shown"] == 1.0
    assert synth.draw(frame, _object(), 10) is None  # its ten frames are over


def test_an_object_behind_something_is_hidden_and_says_so():
    frame = np.zeros((80, 120, 3), np.uint8)
    sky = np.ones((80, 120), np.uint8)
    sky[:, 50:] = 0  # the right-hand side is not sky
    record = synth.draw(frame, _object(x=60.0, vx=0.0), 0, sky)
    assert frame.max() < 20 and record["shown"] < 0.1 and record["box"] is None


def test_sky_is_the_labelled_space_less_what_else_is_labelled():
    square = ((0.0, 0.0), (100.0, 0.0), (100.0, 60.0), (0.0, 60.0))
    sample = Sample(
        image=None,
        annotations=(
            Annotation("space", (0, 0, 100, 60), kind="polygon", points=square),
            Annotation("lf", (40, 20, 60, 40)),
        ),
        group="g",
    )
    sky = synth.labelled_sky(sample, (80, 120), margin=0)
    assert sky[10, 10] == 1 and sky[30, 50] == 0 and sky[70, 10] == 0


def _label_folder(path, frames=6):
    path.mkdir()
    square = ((0.0, 0.0), (119.0, 0.0), (119.0, 50.0), (0.0, 50.0))
    samples = []
    for i in range(frames):
        image = np.zeros((80, 120, 3), np.uint8)
        image[50:] = 180  # Earth
        cv2.imwrite(str(path / f"{i:05d}.jpg"), image)
        samples.append(
            Sample(
                path / f"{i:05d}.jpg",
                (Annotation("space", (0, 0, 119, 50), kind="polygon", points=square),),
                group=str(path),
            )
        )
    write_folder(path, samples)
    return path


def test_a_planted_folder_keeps_its_labels_and_is_a_draft(tmp_path):
    source = _label_folder(tmp_path / "frames")
    done = synth.plant_folder(source, tmp_path / "planted", count=3, seed=4)
    assert done["frames"] == 6 and done["objects"] == 3
    before, after = load_folder(source), load_folder(tmp_path / "planted")
    assert [s.annotations for s in after.samples] == [s.annotations for s in before.samples]
    assert read_review(tmp_path / "planted").draft
    truth = json.loads((tmp_path / "planted" / synth.TRUTH_FILE).read_text())
    assert truth["seed"] == 4 and len(truth["objects"]) == 3 and truth["frames"]
    # Nothing was drawn on the Earth.
    planted = cv2.imread(str(tmp_path / "planted" / "00003.jpg"))
    assert abs(int(planted[60:].mean()) - 180) <= 2
    with pytest.raises(synth.SynthError, match="not empty"):
        synth.plant_folder(source, tmp_path / "planted")


def _report(frames, crop_left=10):
    return {
        "pipeline": {
            "name": "core",
            "config": {"frame": {"crop_left": crop_left, "crop_right": 0}},
        },
        "source": {"width": 200},
        "frame_mode": "all",
        "summary": {"frames": 3},
        "frames": frames,
    }


def test_score_counts_found_objects_and_says_what_stopped_the_rest():
    truth = {
        "seed": 1,
        "objects": [
            {"id": 1, "kind": "dot", "size": 6.0, "peak": 200.0},
            {"id": 2, "kind": "oval", "size": 4.0, "peak": 40.0},
            {"id": 3, "kind": "dot", "size": 6.0, "peak": 200.0},  # in the cropped-off bar
        ],
        "frames": {
            str(i): [
                {"id": 1, "centre": [60, 40], "box": [57, 37, 6, 6], "shown": 1.0, "peak": 200},
                {"id": 2, "centre": [120, 40], "box": [118, 38, 4, 4], "shown": 1.0, "peak": 40},
                {"id": 3, "centre": [4, 40], "box": [2, 38, 4, 4], "shown": 1.0, "peak": 200},
            ]
            for i in range(3)
        },
    }
    found = {"box": [47, 37, 6, 6], "metrics": {}}  # cropped frame: 10 px to the left
    faint = {"box": [108, 38, 4, 4], "gates": ["contrast"], "metrics": {}}
    frames = [
        {"index": 0, "state": "ok", "regions": [], "detections": [], "pending": [found],
         "rejected": [faint]},
        {"index": 1, "state": "ok", "regions": [], "detections": [found], "rejected": [faint]},
        {"index": 2, "state": "ok", "regions": [], "detections": [found], "rejected": [faint]},
    ]  # fmt: skip
    result = synth.score(_report(frames), truth)
    assert result["objects"] == 2 and result["objects_found"] == 1
    assert result["frames_shown"] == 6 and result["frames_found"] == 2
    assert result["recall_by"]["brightness"] == {"bright": "1 of 1", "faint": "0 of 1"}
    assert result["missed_frames_because"] == {
        "rejected: contrast": 3,
        "track not confirmed yet": 1,
    }
    first = result["per_object"][0]
    assert first["found"] and first["delay_frames"] == 1


def test_objects_written_by_hand_are_read_with_a_plain_look_for_what_is_left_out(tmp_path):
    path = tmp_path / "objects.json"
    entry = {"start_frame": 3, "frames": 20, "x": 50, "y": 60, "vx": 0.5, "vy": 0, "size": 6}
    path.write_text(json.dumps([{**entry, "peak": 70}, {**entry, "peak": 135, "kind": "oval"}]))
    first, second = synth.objects_from_file(path)
    assert (first.id, first.kind, first.peak, first.tint) == (1, "dot", 70, (1.0, 1.0, 1.0))
    assert (second.id, second.kind) == (2, "oval")
    assert first.centre(13) == (55.0, 60.0)

    path.write_text(json.dumps([{**entry, "peak": 70, "kind": "saucer"}]))
    with pytest.raises(synth.SynthError, match="kind"):
        synth.objects_from_file(path)
    path.write_text(json.dumps([entry]))  # no peak
    with pytest.raises(synth.SynthError, match="object 1"):
        synth.objects_from_file(path)


def test_a_clip_can_be_planted_only_where_a_detector_searches(tmp_path):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is needed to write a clip")
    source = tmp_path / "night.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(40):
        writer.write(np.zeros((240, 320, 3), np.uint8))  # dark everywhere
    writer.release()

    def searched(frame, index):
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[:100] = 255  # the detector searches the top of the picture only
        return mask

    done = synth.plant_clip(
        source, tmp_path / "out.mp4", count=8, seed=3, searched=searched, searched_by="a test"
    )
    truth = json.loads(Path(done["truth"]).read_text())
    assert truth["sky_searched_by"] == "a test"
    assert all(obj["y"] < 100 for obj in truth["objects"])
    anywhere = synth.plant_clip(source, tmp_path / "plain.mp4", count=8, seed=3)
    plain = json.loads(Path(anywhere["truth"]).read_text())
    assert "sky_searched_by" not in plain
    assert any(obj["y"] >= 100 for obj in plain["objects"])
