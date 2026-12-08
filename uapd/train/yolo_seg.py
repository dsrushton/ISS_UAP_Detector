"""The YOLO trainers (ultralytics): outlines (``yolo-seg``) and boxes (``yolo-boxes``).

``yolo-seg`` learns the outline of each region instead of a box around it. Labels
with an outline (``uapd masks`` makes them from boxes) are trained as that shape;
labels that are only a box are trained as the rectangle.

``yolo-boxes`` learns the box of each label, as the Faster R-CNN trainer does, and
is several times faster in the detector. The two differ only in the label lines,
the pretrained model they start from and the score shown.

The run folder gets ``dataset/`` (links to the images, and the labels in YOLO's
text format), ``yolo/`` (what ultralytics writes: curves, sample pictures) and
the usual ``best.pt`` and ``last.pt`` with their manifests. Colour order,
resizing and normalising are ultralytics' business at both ends, so the manifest
input is ``bgr-frame``.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from uapd.regions.manifest import (
    INPUT_BGR_FRAME,
    KIND_YOLO_BOXES,
    KIND_YOLO_SEG,
    ModelManifest,
    write_manifest,
)
from uapd.regions.rcnn import sha256_file
from uapd.train import TrainError, TrainJob, now
from uapd.train.data import Item

# The score shown per epoch: mAP at IoU 0.5 on the validation frames, of masks
# for the outline model and of boxes for the box model.
SCORE = "metrics/mAP50(M)"
BOX_SCORE = "metrics/mAP50(B)"


Piece = tuple[int, tuple[tuple[float, float], ...]]


def flipped_item(item: Item, width: int, height: int) -> Item:
    """``item`` with its boxes and outlines where ``item.flip`` puts them."""
    across, down = "h" in item.flip, "v" in item.flip

    def move(x: float, y: float) -> tuple[float, float]:
        return (width - x if across else x, height - y if down else y)

    boxes = []
    for x1, y1, x2, y2 in item.boxes:
        (ax, ay), (bx, by) = move(x1, y1), move(x2, y2)
        boxes.append((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)))
    outlines = tuple(tuple(move(x, y) for x, y in points) for points in item.outlines)
    return replace(item, boxes=tuple(boxes), outlines=outlines, flip="")


def fuse_touching(pieces: list[Piece], width: int, height: int) -> list[Piece]:
    """``pieces`` (class id, outline) with those of one class that touch or
    overlap made one outline.

    A piece that touches no other of its class is returned exactly as it was.
    Pieces that meet are drawn together and the outline of the result is taken,
    to the nearest pixel; a hole left inside it is cut in to the outline.
    """
    import cv2
    import numpy as np

    from uapd.labels.automask import MaskSettings, mask_to_polygons

    trace = MaskSettings(smooth=0, min_piece=0.0, min_fill=0.0, simplify=1.0)
    out: list[Piece] = []
    for label in dict.fromkeys(label for label, _ in pieces):
        mine = [points for other, points in pieces if other == label]
        if len(mine) < 2:
            out.extend((label, points) for points in mine)
            continue
        drawn = []
        union = np.zeros((height, width), np.uint8)
        for points in mine:
            mask = np.zeros((height, width), np.uint8)
            cv2.fillPoly(mask, [np.array(points, np.float64).round().astype(np.int32)], 255)
            drawn.append(mask)
            union |= mask
        _, groups = cv2.connectedComponents(union, connectivity=8)
        members: dict[int, list[int]] = {}
        for number, mask in enumerate(drawn):
            ids = groups[mask > 0]
            # A piece too thin to cover a pixel touches nothing: it stays as it is.
            members.setdefault(int(ids[0]) if len(ids) else -number - 1, []).append(number)
        for group, numbers in members.items():
            if len(numbers) == 1:
                out.append((label, mine[numbers[0]]))
                continue
            together = (groups == group).astype(np.uint8)
            # Close the pixel-wide slits that pieces drawn side by side leave between them.
            together = cv2.morphologyEx(together, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            fused, _ = mask_to_polygons(together > 0, (0, 0, width, height), trace)
            out.extend((label, points) for points in fused)
    return out


def label_lines(item: Item, width: int, height: int, merge_touching: bool = False) -> list[str]:
    """YOLO segmentation label lines for one image: class then x y pairs, 0 to 1."""
    pieces: list[Piece] = []
    for index, (box, label) in enumerate(zip(item.boxes, item.labels, strict=True)):
        points = item.outlines[index] if item.outlines else ()
        if len(points) < 3:
            x1, y1, x2, y2 = box
            points = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        pieces.append((label, tuple(points)))
    if merge_touching:
        pieces = fuse_touching(pieces, width, height)
    lines = []
    for label, points in pieces:
        values = []
        for x, y in points:
            values.append(f"{min(max(x / width, 0.0), 1.0):.5f}")
            values.append(f"{min(max(y / height, 0.0), 1.0):.5f}")
        lines.append(f"{label - 1} {' '.join(values)}")
    return lines


def box_lines(item: Item, width: int, height: int) -> list[str]:
    """YOLO detection label lines for one image: class, box centre, width and
    height, 0 to 1. An outline counts as the box around it."""
    lines = []
    for (x1, y1, x2, y2), label in zip(item.boxes, item.labels, strict=True):
        x1, x2 = (min(max(v / width, 0.0), 1.0) for v in (x1, x2))
        y1, y2 = (min(max(v / height, 0.0), 1.0) for v in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{label - 1} {(x1 + x2) / 2:.5f} {(y1 + y2) / 2:.5f} {x2 - x1:.5f} {y2 - y1:.5f}"
        )
    return lines


def export_dataset(job: TrainJob, root: Path, boxes: bool = False) -> Path:
    """Write the data plan as a YOLO dataset below ``root``; returns its data file.

    ``boxes`` writes box labels (the detection format) instead of outlines.
    """
    import cv2

    sizes: dict[Path, tuple[int, int]] = {}
    counter = 0
    merge = job.config.merge_touching and not boxes
    labelled = written = 0
    for part, items in (("train", job.plan.train), ("val", job.plan.val)):
        images, labels = root / "images" / part, root / "labels" / part
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for item in items:
            folder = item.image.parent
            if folder not in sizes:
                # Frames of one folder come from one clip and share a size.
                frame = cv2.imread(str(item.image))
                if frame is None:
                    raise TrainError(f"could not read image {item.image}")
                sizes[folder] = (frame.shape[1], frame.shape[0])
            width, height = sizes[folder]
            counter += 1
            stem = f"{counter:06d}_{item.image.stem}"
            if item.flip:
                # A flipped validation frame is a picture of its own, written here.
                frame = cv2.imread(str(item.image))
                if frame is None:
                    raise TrainError(f"could not read image {item.image}")
                code = {"h": 1, "v": 0, "hv": -1}[item.flip]
                stem += f"_flip-{item.flip}"
                if not cv2.imwrite(
                    str(images / f"{stem}.jpg"),
                    cv2.flip(frame, code),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                ):
                    raise TrainError(f"could not write the flipped copy of {item.image}")
                item = flipped_item(item, width, height)
            else:
                os.symlink(item.image.resolve(), images / f"{stem}{item.image.suffix.lower()}")
            if boxes:
                lines = box_lines(item, width, height)
            else:
                lines = label_lines(item, width, height, merge)
            labelled += len(item.boxes)
            written += len(lines)
            (labels / f"{stem}.txt").write_text("".join(line + "\n" for line in lines))
    if merge:
        job.reporter.log(
            f"Touching pieces of one class are trained as one: {labelled} labels "
            f"became {written} outlines"
        )
    names = "".join(f"  {i}: {name}\n" for i, name in enumerate(job.config.classes))
    data = root / "data.yaml"
    val = "images/val" if job.plan.val else "images/train"
    data.write_text(f"path: {root.resolve()}\ntrain: images/train\nval: {val}\nnames:\n{names}")
    return data


def _total_loss(trainer: Any) -> float | None:
    """The epoch's training loss as one number, or None if ultralytics changed its shape."""
    try:
        parts = trainer.label_loss_items(trainer.tloss, prefix="train")
        return round(sum(float(v) for v in parts.values()), 4)
    except (AttributeError, TypeError, ValueError):
        return None


def train_yolo_seg(job: TrainJob) -> dict[str, Any]:
    return train_yolo(job, boxes=False)


def train_yolo_boxes(job: TrainJob) -> dict[str, Any]:
    return train_yolo(job, boxes=True)


def train_yolo(job: TrainJob, boxes: bool) -> dict[str, Any]:
    kind = KIND_YOLO_BOXES if boxes else KIND_YOLO_SEG
    score_key, score_name = (BOX_SCORE, "box mAP") if boxes else (SCORE, "mask mAP")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise TrainError(
            f"the {kind} trainer needs the ultralytics package: {exc} "
            "(install with: pip install -e '.[yolo]')"
        ) from exc

    config, report, run_dir = job.config, job.reporter, job.run_dir.resolve()
    data = export_dataset(job, run_dir / "dataset", boxes)
    # The box model starts from the detection weights of the same size.
    yolo_model = config.yolo_model.replace("-seg", "") if boxes else config.yolo_model
    if config.init == "coco":
        start = yolo_model
    elif config.init == "none":
        start = yolo_model.replace(".pt", ".yaml")
    else:
        start = config.init
    model = YOLO(start)
    if config.optimizer == "auto":
        optimizer: dict[str, Any] = {"optimizer": "auto"}
        chosen = "optimizer and learning rate chosen by ultralytics"
    else:
        optimizer = {
            "optimizer": {"sgd": "SGD", "adam": "Adam"}[config.optimizer],
            "lr0": config.learning_rate,
            "momentum": config.momentum,
        }
        chosen = f"{config.optimizer} at {config.learning_rate}"
    outlined = sum(1 for item in job.plan.train for points in item.outlines if points)
    total = sum(len(item.boxes) for item in job.plan.train)
    shapes = (
        f"{total} box labels"
        if boxes
        else f"{outlined} of {total} training labels have an outline, the rest are rectangles"
    )
    report.log(
        f"Training {start} on {len(job.plan.train)} images, up to {config.epochs} epochs; "
        f"{shapes}; {chosen}, mosaic {config.mosaic}"
    )
    report.event(
        "start",
        device=job.device or "auto",
        epochs=config.epochs,
        train_images=len(job.plan.train),
        val_images=len(job.plan.val),
        run_dir=str(job.run_dir),
    )

    started = time.perf_counter()
    best = {"score": -1.0, "epoch": 0}
    fresh = {"epoch": False}

    def on_epoch_start(trainer: Any) -> None:
        fresh["epoch"] = True

    def on_epoch(trainer: Any) -> None:
        nonlocal started
        # ultralytics also calls this once after training, when it re-scores best.pt.
        if not fresh["epoch"]:
            return
        fresh["epoch"] = False
        epoch = len(job.run["epochs"]) + 1
        metrics = {k: round(float(v), 4) for k, v in (trainer.metrics or {}).items()}
        value = metrics.get(score_key)
        # best.pt is the epoch ultralytics rates highest (its "fitness", mostly the
        # stricter mAP 50-95 of boxes and masks), which need not be the highest SCORE.
        fitness = getattr(trainer, "fitness", None)
        is_best = fitness is not None and fitness == getattr(trainer, "best_fitness", None)
        if is_best:
            best.update(score=value if value is not None else -1.0, epoch=epoch)
        seconds = round(time.perf_counter() - started, 1)
        started = time.perf_counter()
        entry = {
            "epoch": epoch,
            "loss": _total_loss(trainer),
            "val": {"map": value, "iou_threshold": 0.5, "metrics": metrics},
            "seconds": seconds,
            "best": is_best,
        }
        job.run["epochs"].append(entry)
        job.save_run()
        shown = "-" if value is None else f"{value:.4f}"
        report.log(
            f"Epoch {epoch}/{config.epochs}: {score_name} {shown}"
            f"{' (best so far)' if is_best else ''}, {seconds:.0f} s"
        )
        report.event("epoch", epochs=config.epochs, **entry)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_fit_epoch_end", on_epoch)
    model.train(
        data=str(data),
        epochs=config.epochs,
        imgsz=config.image_size,
        batch=config.batch_size,
        # ultralytics counts epochs without improvement itself; 0 here means never stop.
        patience=config.patience or config.epochs,
        **optimizer,
        weight_decay=config.weight_decay,
        mosaic=config.mosaic,
        fliplr=0.5 if config.hflip else 0.0,
        flipud=0.5 if config.vflip else 0.0,
        **({} if config.color_jitter else {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0}),
        save_period=1 if config.keep_epochs else -1,
        workers=config.workers,
        seed=config.seed,
        device=job.device,
        project=str(run_dir),
        name="yolo",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    weights = run_dir / "yolo" / "weights"
    result: dict[str, Any] = {
        "best_epoch": best["epoch"],
        "best_map": best["score"] if best["score"] >= 0 else None,
        "stopped_early": len(job.run["epochs"]) < config.epochs,
    }
    # ultralytics numbers its per-epoch files from 0.
    kept = {
        f"epoch-{int(p.stem[5:]) + 1:02d}": (p, int(p.stem[5:]) + 1)
        for p in sorted(weights.glob("epoch*.pt"))
        if p.stem[5:].isdigit()
    }
    files = {
        "last": (weights / "last.pt", len(job.run["epochs"])),
        "best": (weights / "best.pt", best["epoch"]),
        **kept,
    }
    scores = {entry["epoch"]: entry["val"]["map"] for entry in job.run["epochs"]}
    for name, (source, epoch) in files.items():
        if not source.is_file():
            continue
        target = run_dir / f"{name}.pt"
        shutil.copyfile(source, target)
        write_manifest(
            target,
            ModelManifest(
                kind,
                ("background", *config.classes),
                INPUT_BGR_FRAME,
                task="boxes" if boxes else "masks",
                model_args={"image_size": config.image_size},
                record={
                    "trained": {
                        "run": job.run_dir.name,
                        "epoch": epoch,
                        "saved": now(),
                        "uapd_version": job.run["uapd_version"],
                        "commit": job.run["commit"],
                        "train_config": config.to_dict(),
                        "train_config_fingerprint": config.fingerprint(),
                        "init": start,
                        "val": {"map": scores.get(epoch)},
                    },
                    "weights_sha256": sha256_file(target),
                },
            ),
        )
        if name in ("last", "best"):
            result[f"{name}_weights"] = str(job.run_dir / f"{name}.pt")
    if "best_weights" not in result:
        raise TrainError(f"ultralytics wrote no weights in {weights}")
    # The run folder has its own copies now; ultralytics' are duplicates.
    shutil.rmtree(weights, ignore_errors=True)
    report.log(
        f"\nBest model: {result['best_weights']} "
        f"(epoch {result['best_epoch']}, {score_name} {result['best_map']})"
    )
    return result
