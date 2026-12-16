from __future__ import annotations

import datetime as dt
import json
import shutil

import cv2
import numpy as np
import pytest

from uapd.app.jobs import Settings, collect_command, prelabel_command
from uapd.cli import build_parser
from uapd.labels import KIND_BOX, KIND_POLYGON, Annotation, LabelError, load_folder
from uapd.labels import edit as label_edit
from uapd.labels.prelabel import prelabel_folder
from uapd.labels.review import VERDICT_DRAFT, Review, read_review, write_review
from uapd.labels.stills import export_still, list_chunks, spread_indices
from uapd.pipeline import Region
from uapd.runtime.collect import (
    CollectError,
    Collector,
    CollectSettings,
    chunk_command,
    run_collect,
)
from uapd.train.config import TrainConfig
from uapd.train.data import plan_data


def make_clip(path, frames=40, size=(200, 120), fps=60):
    """A clip whose frame *n* has brightness n * 5 in its middle and dark side bars."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for n in range(frames):
        image = np.zeros((size[1], size[0], 3), np.uint8)
        image[:, 20 : size[0] - 30] = min(n * 5, 255)
        writer.write(image)
    writer.release()
    return path


def test_collect_settings_and_the_ffmpeg_command(tmp_path):
    with pytest.raises(CollectError, match="every-seconds"):
        CollectSettings("feed", tmp_path, chunk_seconds=5, every_seconds=2).validated()
    command = chunk_command("http://feed/list.m3u8", tmp_path / "a.mp4.part", 5)
    assert command[0] == "ffmpeg" and "-ss" not in command
    # The feed's own video, no audio, nothing re-encoded.
    assert command[command.index("-c:v") + 1] == "copy" and "-an" in command
    assert command[command.index("-t") + 1] == "5.000" and command[-3:-1] == ["-f", "mp4"]
    assert "-ss" in chunk_command("clip.mp4", tmp_path / "a.mp4.part", 5, start=60.0)


def test_collector_saves_a_chunk_with_its_data_and_asks_again_for_a_dead_stream(tmp_path):
    clip = make_clip(tmp_path / "source.avi")
    asked, ran, events, lines = [], [], [], []

    def resolve(source):
        asked.append(source)
        return f"stream-{len(asked)}"

    def run_ffmpeg(command, timeout):
        ran.append(command)
        if "stream-1" in command:
            return "HTTP error 403 Forbidden"  # the old address stopped working
        shutil.copyfile(clip, command[-1])
        return None

    collector = Collector(
        CollectSettings("https://feed", tmp_path / "out", 5, 60),
        lines.append,
        events.append,
        resolve,
        run_ffmpeg,
        clock=lambda: dt.datetime(2026, 12, 7, 14, 15, 0, tzinfo=dt.UTC),
    )
    saved = collector.save_chunk(0)
    assert saved == tmp_path / "out" / "chunks" / "2026-12-07" / "20261207-141500.mp4"
    assert asked == ["https://feed", "https://feed"] and len(ran) == 2
    data = json.loads(saved.with_suffix(".json").read_text())
    assert (data["source"], data["frames"], data["fps"]) == ("https://feed", 40, 60.0)
    assert (data["width"], data["height"], data["seconds_asked"]) == (200, 120, 5)
    assert data["started"] == "2026-12-07T14:15:00+00:00" and data["uapd_version"]
    assert events[0]["event"] == "chunk" and events[0]["path"] == str(saved)
    assert not list(saved.parent.glob("*.part"))
    # The same second again (only when reading a file) does not overwrite.
    assert collector.save_chunk(1).name == "20261207-141500-2.mp4"

    def always_fails(command, timeout):
        return "no route to host"

    failing = Collector(
        CollectSettings("https://feed", tmp_path / "out2"),
        lines.append,
        None,
        resolve,
        always_fails,
    )
    assert failing.save_chunk(0) is None and "no route to host" in lines[-1]
    assert not list((tmp_path / "out2").rglob("*.mp4*"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_collect_from_a_file_with_real_ffmpeg(tmp_path, capsys):
    clip = make_clip(tmp_path / "feed.avi", frames=90, fps=30)  # 3 seconds
    settings = CollectSettings(str(clip), tmp_path / "out", chunk_seconds=1, every_seconds=1)
    assert run_collect(settings, machine=True) == 3
    chunks = list_chunks(tmp_path / "out")
    assert len(chunks) == 3 and all(c.data["frames"] == 30 for c in chunks)
    assert sorted(c.data["offset_in_source"] for c in chunks) == [0.0, 1.0, 2.0]
    assert capsys.readouterr().out.count('@uapd {"event": "chunk"') == 3


def test_frames_spread_around_a_still():
    # Half a second of a 60 fps feed that sends each camera frame twice.
    assert spread_indices(150, 300, 60.0, 0.5, 2) == list(range(136, 165, 2))
    assert spread_indices(2, 300, 60.0, 0.5, 2) == [0, 2, 4, 6, 8, 10, 12, 14, 16]
    assert spread_indices(299, 300, 60.0, 0.5, 2)[-1] == 299
    assert spread_indices(10, 300, 60.0, 0.0, 2) == [10]


def test_a_still_becomes_a_draft_label_folder_that_training_leaves_out(tmp_path):
    root = tmp_path / "collected"
    (root / "chunks" / "2026-12-07").mkdir(parents=True)
    clip = make_clip(root / "chunks" / "2026-12-07" / "20261207-141500.avi")
    clip.with_suffix(".json").write_text(json.dumps({"source": "https://feed", "frames": 40}))
    assert [c.name for c in list_chunks(root)] == ["20261207-141500"]

    folder, index = export_still(clip, 20, root, spread_seconds=0.4, step=2, crop=(20, 30))
    assert folder == root / "frames" / "20261207-141500_f0020"
    names = sorted(p.name for p in folder.glob("*.jpg"))
    assert names == [f"20261207-141500_f{n:04d}.jpg" for n in range(8, 33, 2)]
    assert names[index] == "20261207-141500_f0020.jpg"
    still = cv2.imread(str(folder / names[index]))
    # Cropped as the detector crops, and the frame asked for (brightness 20 * 5).
    assert still.shape == (120, 150, 3) and abs(int(still[60, 75, 0]) - 100) <= 3
    record = json.loads((folder / "still.json").read_text())
    assert (record["frame"], record["crop_left"], record["size"]) == (20, 20, [150, 120])
    assert record["chunk"]["source"] == "https://feed" and record["source_size"] == [200, 120]

    labels = load_folder(folder)
    assert labels.format == "labels-json" and len(labels.samples) == 13
    assert read_review(folder).verdict == VERDICT_DRAFT
    assert plan_data([folder], TrainConfig(val_fraction=0.0)).train == []

    # Labelled and marked ok, it is trained on; taking the same still again changes nothing.
    assert label_edit.add_box(folder, "lf", (10, 10, 40, 40)) == 13
    write_review(folder, Review("ok"))
    assert export_still(clip, 20, root, 0.4, 2, (20, 30)) == (folder, index)
    plan = plan_data([folder], TrainConfig(val_fraction=0.0))
    assert len(plan.train) == 13 and plan.report["classes"]["lf"]["train_boxes"] == 13
    assert len(list_chunks(root)[0].stills) == 1
    with pytest.raises(LabelError, match="no frame 99"):
        export_still(clip, 99, root)


def test_training_reports_draft_folders(tmp_path):
    from tests.test_labels import make_xml_folder

    make_xml_folder(tmp_path / "kept", frames=2)
    write_review(make_xml_folder(tmp_path / "fresh", frames=2), Review(VERDICT_DRAFT))
    plan = plan_data([tmp_path], TrainConfig(val_fraction=0.0))
    assert len(plan.train) == 2
    assert [f.rsplit("/", 1)[-1] for f in plan.report["draft_folders"]] == ["fresh"]
    assert "new stills left out" in " ".join(plan.report["warnings"])


def still_folder(tmp_path, frames=3):
    root = tmp_path / "collected"
    root.mkdir()
    clip = make_clip(root / "c.avi", frames=10)
    return export_still(clip, 4, root, spread_seconds=frames / 30, step=2)[0]


def test_boxes_are_drawn_and_removed_on_one_frame_or_the_folder(tmp_path):
    folder = still_folder(tmp_path)
    names = [s.image.name for s in load_folder(folder).samples]
    assert len(names) == 3
    assert label_edit.add_box(folder, "lf", (60, 50, 20, 10)) == 3  # dragged up and left
    assert label_edit.add_box(folder, "td", None, [names[0]]) == 1  # the whole frame
    assert label_edit.add_box(folder, "lf", (5, 5, 6, 6)) == 0  # a slip of the hand
    first, second = load_folder(folder).samples[:2]
    assert [(a.label, a.box, a.kind) for a in first.annotations] == [
        ("lf", (20.0, 10.0, 60.0, 50.0), KIND_BOX),
        ("td", (0.0, 0.0, 200.0, 120.0), KIND_BOX),
    ]
    assert all(a.source == "human-box" for a in first.annotations)
    assert [a.label for a in second.annotations] == ["lf"]
    # The smallest thing under the pointer goes; outside the lf box that is td.
    assert label_edit.annotation_at(first, (30, 30)).label == "lf"
    assert label_edit.annotation_at(first, (150, 100)).label == "td"
    assert label_edit.annotation_at(second, (150, 100)) is None
    assert label_edit.remove_at(folder, (30, 30), "lf", KIND_BOX) == 3
    assert [a.label for a in load_folder(folder).samples[0].annotations] == ["td"]
    assert label_edit.undo(folder)
    assert len(load_folder(folder).samples[0].annotations) == 2


def test_first_labels_from_a_model_keep_what_a_person_made(tmp_path):
    folder = still_folder(tmp_path)
    label_edit.add_box(folder, "lf", (20, 10, 60, 50))
    triangle = ((0.0, 0.0), (100.0, 0.0), (0.0, 60.0))
    seen = []

    def detect(frame):
        seen.append(frame.shape)
        return [
            Region("space", (0.0, 0.0, 100.0, 60.0), 0.9, triangle),
            Region("sun", (150.0, 10.0, 170.0, 30.0), 0.8),
        ]

    assert prelabel_folder(folder, detect, source="model:abc") == {"space": 3, "sun": 3}
    assert seen == [(120, 200, 3)] * 3
    # A second run replaces the model's labels and not the person's.
    prelabel_folder(folder, detect, source="model:def")
    for sample in load_folder(folder).samples:
        assert [(a.label, a.kind, a.source) for a in sample.annotations] == [
            ("lf", KIND_BOX, "human-box"),
            ("space", KIND_POLYGON, "model:def"),
            ("sun", KIND_BOX, "model:def"),
        ]
        assert sample.annotations[1].points == triangle
    assert isinstance(sample.annotations[0], Annotation)


def test_app_commands_for_collecting_and_first_labels(tmp_path):
    assert collect_command(Settings())[2:] == [
        "uapd",
        "collect",
        "--out",
        "data/collected",
        "--chunk-seconds",
        "5",
        "--every-seconds",
        "60",
        "--progress-json",
    ]
    assert collect_command(Settings(collect_source=" https://feed "))[4] == "https://feed"
    with pytest.raises(ValueError, match="every-seconds"):
        collect_command(Settings(collect_every_seconds="soon"))
    assert prelabel_command(Settings(weights="missing.pth"), tmp_path) is None
    weights = tmp_path / "seg.pt"
    weights.write_bytes(b"")
    command = prelabel_command(Settings(weights=str(weights), second_weights="gone.pth"), tmp_path)
    assert command[3:] == ["prelabel", str(tmp_path), "--weights", str(weights)]

    args = build_parser().parse_args(["collect", "--max-chunks", "2"])
    assert (args.source, args.chunk_seconds, args.every_seconds) == (None, 5.0, 60.0)


def make_moving_clip(path, frames=40, size=(240, 160), shift_from=None, jump_at=None):
    """A textured block (the station) on black; it slides right one pixel a frame
    from ``shift_from`` on, and is replaced by another picture from ``jump_at`` on."""
    rng = np.random.default_rng(0)
    block = cv2.resize(rng.integers(40, 255, (12, 16), np.uint8), (96, 72), interpolation=0)
    other = cv2.resize(rng.integers(40, 255, (12, 16), np.uint8), (96, 72), interpolation=0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60, size)
    for n in range(frames):
        image = np.zeros((size[1], size[0]), np.uint8)
        x = 60 + (max(n - shift_from, 0) if shift_from is not None else 0)
        image[40:112, x : x + 96] = other if jump_at is not None and n >= jump_at else block
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def labelled_still(tmp_path, spread=0.1, **clip):
    from uapd.labels import KIND_POLYGON, Annotation, Sample, load_folder
    from uapd.labels.review import Review, write_review
    from uapd.labels.store import write_folder

    root = tmp_path / "collected"
    (root / "chunks").mkdir(parents=True)
    path = make_moving_clip(root / "chunks" / "20261207-141500.mp4", **clip)
    folder, _ = export_still(path, 10, root, spread_seconds=spread, step=2)
    station = Annotation(
        "iss", (60, 40, 156, 112), KIND_POLYGON, ((60, 40), (156, 40), (156, 112), (60, 112))
    )
    space = Annotation(
        "space",
        (0, 0, 60, 160),
        KIND_POLYGON,
        ((0, 0), (60, 0), (60, 160), (0, 160)),
        source="human",
    )
    samples = [Sample(s.image, (station, space), s.group) for s in load_folder(folder).samples]
    write_folder(folder, samples)
    write_review(folder, Review("ok"))
    return folder


def test_a_chunk_is_labelled_from_its_still_and_the_labels_move_with_the_picture(tmp_path):
    from uapd.labels import load_folder
    from uapd.labels.follow import extend_still
    from uapd.labels.review import read_review

    folder = labelled_still(tmp_path, shift_from=20)
    before = {s.image.name: s.annotations for s in load_folder(folder).samples}
    summary = extend_still(folder)
    assert summary["frames_before"] == len(before) and summary["frames_left_out"] == 0
    after = {s.image.name: s.annotations for s in load_folder(folder).samples}
    # Every second frame of the 40 is there now; the ones labelled before are untouched.
    assert len(after) == 20 and all(after[name] == labels for name, labels in before.items())
    still = after["20261207-141500_f0018.jpg"]
    assert still[0].source == "followed:20261207-141500_f0010.jpg"
    assert still[0].box == pytest.approx((60, 40, 156, 112), abs=1.0)
    # By frame 38 the block has slid 18 px; its outline went with it, and the
    # space outline still starts at the left edge of the frame.
    station, space = after["20261207-141500_f0038.jpg"]
    assert station.box == pytest.approx((78, 40, 174, 112), abs=1.5)
    assert space.box[0] == 0 and space.box[2] == pytest.approx(78, abs=1.5)
    # Unchecked labels: the folder is a draft again, so training leaves it out.
    assert read_review(folder).draft
    record = json.loads((folder / "still.json").read_text())
    assert record["extended"]["frames"]["38"]["shift_x"] == pytest.approx(18, abs=1.5)
    # A second run finds nothing left to add.
    assert extend_still(folder)["frames_added"] == 0


def test_frames_the_still_does_not_describe_are_left_out_with_the_reason(tmp_path):
    from uapd.labels import load_folder
    from uapd.labels.follow import extend_still

    folder = labelled_still(tmp_path, jump_at=24)
    summary = extend_still(folder)
    names = {s.image.name for s in load_folder(folder).samples}
    assert "20261207-141500_f0022.jpg" in names and "20261207-141500_f0024.jpg" not in names
    assert [item["frame"] for item in summary["left_out"]] == list(range(24, 40, 2))
    record = json.loads((folder / "still.json").read_text())
    assert record["extended"]["left_out"][0]["reason"]


def test_one_frame_s_outlines_are_carried_to_the_frames_after_it(tmp_path):
    from uapd.labels import Sample, load_folder
    from uapd.labels.follow import carry_forward
    from uapd.labels.store import write_folder

    folder = labelled_still(tmp_path, spread=0.5, frames=24, shift_from=12)
    samples = load_folder(folder).samples
    names = [s.image.name for s in samples]
    # The frames after the third have other labels: a stale outline and a flare box.
    stale = Annotation("earth", (0, 0, 9, 9), KIND_POLYGON, ((0, 0), (9, 0), (9, 9), (0, 9)))
    flare = Annotation("lf", (5, 5, 20, 20), KIND_BOX)
    write_folder(
        folder, [*samples[:3], *(Sample(s.image, (stale, flare), s.group) for s in samples[3:])]
    )

    done = carry_forward(folder, names[2])
    assert done == {"changed": len(names) - 3, "kept": 0, "reasons": {}}
    after = {s.image.name: s.annotations for s in load_folder(folder).samples}
    # Earlier frames and the frame itself are untouched.
    assert all(after[n] == s.annotations for n, s in zip(names[:3], samples[:3], strict=True))
    last = after[names[-1]]
    assert [a.label for a in last] == ["iss", "space", "lf"]
    assert last[0].source == f"followed:{names[2]}" and last[2] == flare
    # The folder holds frames 0 to 22 of the clip; by 22 the block has slid 10 px.
    assert len(names) == 12
    assert last[0].box == pytest.approx((70, 40, 166, 112), abs=1.5)
    assert label_edit.undo(folder)
    assert load_folder(folder).samples[-1].annotations == (stale, flare)
    assert carry_forward(folder, names[-1]) == {"changed": 0, "kept": 0, "reasons": {}}
