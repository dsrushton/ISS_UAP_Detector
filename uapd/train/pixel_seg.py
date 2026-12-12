"""The per-pixel trainer (``pixel-seg``): space, Earth and station, pixel by pixel.

Each frame's outlines become a map with one class per pixel
(``uapd.labels.pixelmap``); pixels nothing is known about are left out of the
loss. The network is torchvision's DeepLabV3 on MobileNetV3, started from its
pretrained weights with a new last layer. Frames are fed as the detector feeds
them (``uapd.regions.rcnn.model_input``), at their own size.

``classes`` in the settings should stay the full list (the default): lens flare,
sun, total darkness and no feed are not learned, but their boxes say which
pixels to leave out. The model always has the three classes of
``PIXEL_CLASSES``.

The score is the mean overlap (IoU) of the three classes over the validation
frames' labelled pixels. It is stored under ``map`` as well, the name the run
folder and the app use for "the validation score".

With ``--baseline``, another region model of any kind is scored on the same
frames, as the detector would use it: its regions drawn as a map and compared
with the labels. The new model's best weights are scored the same way at the
end, so the two figures are like for like.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from uapd.labels.pixelmap import (
    PIXEL_CLASSES,
    UNKNOWN,
    class_map,
    confusion,
    overlap_scores,
    regions_map,
)
from uapd.regions.manifest import (
    INPUT_RGB_NORMALIZED,
    KIND_PIXEL_SEG,
    ModelManifest,
    read_manifest,
    write_manifest,
)
from uapd.regions.pixel_seg import DEFAULT_CONFIDENCE, DEFAULT_NETWORK, build_network
from uapd.regions.rcnn import model_input, sha256_file
from uapd.train import TrainError, TrainJob, now
from uapd.train.config import TrainConfig
from uapd.train.data import DataError, Item

PROGRESS_SECONDS = 0.5
INPUT = INPUT_RGB_NORMALIZED


def item_map(item: Item, classes: tuple[str, ...], width: int, height: int) -> np.ndarray:
    """The class map of a planned frame; ``classes`` are the settings' classes."""
    names = [classes[i - 1] for i in item.labels]
    return class_map(names, item.boxes, item.outlines, width, height)


def has_outlines(item: Item, classes: tuple[str, ...]) -> bool:
    """Whether the frame has an outline of a field at all (decided without the picture)."""
    return any(
        len(points) >= 3 and classes[i - 1] in (*PIXEL_CLASSES, "panel")
        for i, points in zip(item.labels, item.outlines or (), strict=False)
    )


class PixelFrames:
    """Map-style dataset: (model input, class map) per labelled frame."""

    def __init__(
        self,
        items: list[Item],
        classes: tuple[str, ...],
        size: tuple[int, int],
        hflip: bool = False,
        vflip: bool = False,
    ):
        self.items = items
        self.classes = classes
        self.size = size  # width, height every frame is brought to
        self.hflip = hflip
        self.vflip = vflip

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        import cv2
        import torch

        item = self.items[index]
        frame = cv2.imread(str(item.image), cv2.IMREAD_COLOR)  # BGR, as the detector gets it
        if frame is None:
            raise DataError(f"could not read image {item.image}")
        height, width = frame.shape[:2]
        target = item_map(item, self.classes, width, height)
        if (width, height) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            target = cv2.resize(target, self.size, interpolation=cv2.INTER_NEAREST)
        image = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        wanted = torch.from_numpy(target).long()
        # item.flip is a validation frame shown flipped (val_split = "flipped").
        if "h" in item.flip or (self.hflip and torch.rand(()) < 0.5):
            image, wanted = image.flip(2), wanted.flip(1)
        if "v" in item.flip or (self.vflip and torch.rand(()) < 0.5):
            image, wanted = image.flip(1), wanted.flip(0)
        return model_input(image, INPUT), wanted


def score_region_model(model: Any, items: list[Item], classes: tuple[str, ...]) -> dict[str, Any]:
    """Overlap of a region model's regions with the labels of ``items``.

    ``model`` is anything with ``detect(frame)``. Pixels it puts in no region
    count against it.
    """
    import cv2

    total = np.zeros((len(PIXEL_CLASSES), len(PIXEL_CLASSES) + 1), np.int64)
    for item in items:
        frame = cv2.imread(str(item.image), cv2.IMREAD_COLOR)
        if frame is None:
            raise DataError(f"could not read image {item.image}")
        height, width = frame.shape[:2]
        truth = item_map(item, classes, width, height)
        total += confusion(truth, regions_map(model.detect(frame), width, height))
    return overlap_scores(total)


def train_pixel_seg(job: TrainJob) -> dict[str, Any]:
    try:
        import cv2
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise TrainError(
            f"training needs PyTorch and torchvision: {exc} "
            "(install with: pip install -e '.[torch]')"
        ) from exc
    from uapd.train.rcnn import _optimizer

    config, plan, report = job.config, job.plan, job.reporter
    missing = [name for name in PIXEL_CLASSES if name not in config.classes]
    if missing:
        raise TrainError(f"pixel-seg needs these classes in the settings: {', '.join(missing)}")
    torch.manual_seed(config.seed)
    device = torch.device(job.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    classes = ("background", *PIXEL_CLASSES)
    model_args = {"network": DEFAULT_NETWORK, "confidence": DEFAULT_CONFIDENCE}

    train_items = [item for item in plan.train if has_outlines(item, config.classes)]
    val_items = [item for item in plan.val if has_outlines(item, config.classes)]
    left_out = len(plan.train) + len(plan.val) - len(train_items) - len(val_items)
    if left_out:
        report.log(f"{left_out} frames left out: no outline of space, Earth or the station.")
    if not train_items:
        raise DataError("no training frames with outlines")
    first = cv2.imread(str(train_items[0].image))
    if first is None:
        raise DataError(f"could not read image {train_items[0].image}")
    size = (first.shape[1], first.shape[0])

    model, init = _initial_model(config, torch, report)
    model.to(device)

    def loader(items: list[Item], training: bool) -> Any:
        return DataLoader(
            PixelFrames(
                items,
                config.classes,
                size,
                hflip=training and config.hflip,
                vflip=training and config.vflip,
            ),
            batch_size=config.batch_size,
            shuffle=training,
            drop_last=training and len(items) > config.batch_size,  # batch norm needs > 1
            num_workers=config.workers,
            pin_memory=device.type == "cuda",
        )

    train_loader = loader(train_items, True)
    steps_per_epoch = len(train_loader)
    optimizer, scheduler = _optimizer(model, config, steps_per_epoch * config.epochs, torch)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    def evaluate() -> dict[str, Any]:
        count = len(PIXEL_CLASSES)
        total = torch.zeros(count * (count + 1), dtype=torch.int64, device=device)
        model.eval()
        with torch.no_grad():
            for images, wanted in loader(val_items, False):
                wanted = wanted.to(device)
                with torch.autocast(device.type, enabled=use_amp):
                    said = model(images.to(device))["out"].argmax(1)
                known = wanted != UNKNOWN
                flat = wanted[known] * (count + 1) + said[known]
                total += torch.bincount(flat, minlength=count * (count + 1))
        scores = overlap_scores(total.cpu().numpy().reshape(count, count + 1))
        return {"map": scores["mean_iou"], **scores}

    report.log(
        f"Training {KIND_PIXEL_SEG} ({DEFAULT_NETWORK}) on {device}: {len(train_items)} images "
        f"at {size[0]}x{size[1]}, {config.epochs} epochs of {steps_per_epoch} steps"
    )
    if device.type == "cpu":
        report.log("No GPU found: training on the CPU is very slow.")
    report.event(
        "start",
        device=str(device),
        epochs=config.epochs,
        steps_per_epoch=steps_per_epoch,
        train_images=len(train_items),
        val_images=len(val_items),
        run_dir=str(job.run_dir),
    )

    if job.baseline is not None and val_items:
        job.run["baseline"] = _score_weights(job.baseline, val_items, config.classes)
        job.save_run()
        report.log(_region_line(f"Current model {job.baseline.name}", job.run["baseline"]["val"]))
        report.event("baseline", **job.run["baseline"])

    def record(epoch: int, val: dict[str, Any] | None) -> dict[str, Any]:
        data_keys = ("dropped_unknown_labels", "labels_sha256")
        return {
            "trained": {
                "run": job.run_dir.name,
                "epoch": epoch,
                "saved": now(),
                "uapd_version": job.run["uapd_version"],
                "commit": job.run["commit"],
                "train_config": config.to_dict(),
                "train_config_fingerprint": config.fingerprint(),
                "init": init,
                "data": {
                    "train_images": len(train_items),
                    "val_images": len(val_items),
                    "frame_size": list(size),
                    **{key: plan.report[key] for key in data_keys},
                },
                "val": val,
            }
        }

    last, best = job.run_dir / "last.pth", job.run_dir / "best.pth"
    best_score, best_epoch = -1.0, 0
    reference, stale, stopped_early = -1.0, 0, False
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        loss = _train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, epoch, config, report, torch
        )
        val = evaluate() if val_items else None

        torch.save(model.state_dict(), last)
        saved = ModelManifest(
            KIND_PIXEL_SEG,
            classes,
            INPUT,
            task="pixels",
            model_args=model_args,
            record={**record(epoch, val), "weights_sha256": sha256_file(last)},
        )
        write_manifest(last, saved)
        if config.keep_epochs:
            kept = job.run_dir / f"epoch-{epoch:02d}.pth"
            shutil.copyfile(last, kept)
            write_manifest(kept, saved)

        value = val["map"] if val and val["map"] is not None else None
        is_best = value is None or value >= best_score
        if is_best:
            best_score, best_epoch = (value if value is not None else best_score), epoch
            shutil.copyfile(last, best)
            write_manifest(best, saved)

        seconds = round(time.perf_counter() - started, 1)
        entry = {
            "epoch": epoch,
            "loss": round(loss, 4),
            "val": val,
            "seconds": seconds,
            "best": is_best,
        }
        job.run["epochs"].append(entry)
        job.save_run()
        if val is None:
            shown = "no validation frames"
        else:
            each = ", ".join(f"{name} {val['iou'][name]}" for name in PIXEL_CLASSES)
            shown = f"mean overlap {value} ({each})"
        report.log(
            f"Epoch {epoch}/{config.epochs}: loss {loss:.4f}, {shown}"
            f"{' (best so far)' if is_best and value is not None else ''}, {seconds:.0f} s"
        )
        report.event("epoch", epochs=config.epochs, **entry)

        if value is not None and config.patience > 0:
            if reference < 0 or value > reference + config.min_improvement:
                reference, stale = value, 0
            else:
                stale += 1
            if stale >= config.patience and epoch < config.epochs:
                stopped_early = True
                report.log(
                    f"Stopping early: the validation score has not risen by more than "
                    f"{config.min_improvement} for {stale} epochs."
                )
                break

    result = {
        "best_weights": str(best),
        "best_epoch": best_epoch,
        "best_map": best_score if best_score >= 0 else None,
        "stopped_early": stopped_early,
        "baseline_map": job.run.get("baseline", {}).get("val", {}).get("mean_iou"),
    }
    report.log(f"\nBest model: {best} (epoch {best_epoch}, mean overlap {result['best_map']})")
    if val_items:
        # The best weights as the detector uses them: thresholds, hole filling, outlines.
        del model
        as_regions = _score_weights(best, val_items, config.classes)
        job.run["best_as_regions"] = as_regions
        result["best_as_regions_map"] = as_regions["val"]["mean_iou"]
        report.log(_region_line("As the detector uses it", as_regions["val"]))
        if "baseline" in job.run:
            report.log(
                _region_line(f"Current model {job.baseline.name}", job.run["baseline"]["val"])
            )
    return result


def _region_line(name: str, val: dict[str, Any]) -> str:
    each = ", ".join(f"{label} {val['iou'][label]}" for label in PIXEL_CLASSES)
    return f"{name}: mean overlap {val['mean_iou']} ({each}), in no region {val['unsaid']}"


def _score_weights(path: Path, items: list[Item], classes: tuple[str, ...]) -> dict[str, Any]:
    """Score a weights file of any kind on ``items`` through the detector's own loader."""
    from uapd.config import RegionConfig
    from uapd.pipeline import PipelineError
    from uapd.regions import load_region_model

    try:
        model = load_region_model(path, RegionConfig())
    except PipelineError as exc:
        raise TrainError(str(exc)) from exc
    try:
        described = model.describe()
        return {
            "weights": str(path),
            "weights_sha256": described.get("weights_sha256"),
            "model_kind": described.get("kind"),
            "thresholds": described.get("thresholds"),
            "val": score_region_model(model, items, classes),
            "note": "not a held-out comparison unless these images are new to the model",
        }
    finally:
        model.close()


def _initial_model(config: TrainConfig, torch: Any, report: Any) -> tuple[Any, dict[str, Any]]:
    count = len(PIXEL_CLASSES)
    if config.init == "none":
        report.log("Starting from random weights (init = none): only useful for testing.")
        return build_network(count), {"from": "none"}

    if config.init == "coco":
        from torchvision.models import segmentation

        weights = segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        try:
            model = segmentation.deeplabv3_mobilenet_v3_large(weights=weights)
        except Exception as exc:
            raise TrainError(
                f"could not load the pretrained network: {exc!r}. It is downloaded from "
                "download.pytorch.org the first time; or start from a weights file."
            ) from exc
        # A new last layer for our classes; the extra training-only head is dropped,
        # so the saved weights are exactly what build_network makes.
        last = model.classifier[-1]
        model.classifier[-1] = torch.nn.Conv2d(last.in_channels, count, kernel_size=1)
        model.aux_classifier = None
        return model, {"from": "coco", "weights": str(weights)}

    path = Path(config.init)
    if not path.is_file():
        raise TrainError(f"init: {config.init!r} is not coco, none or a weights file")
    source = read_manifest(path)
    if source is None or source.kind != KIND_PIXEL_SEG:
        raise TrainError(f"{path} is not a {KIND_PIXEL_SEG!r} model; cannot continue from it")
    model = build_network(count)
    try:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    except Exception as exc:
        raise TrainError(f"could not load weights from {path}: {exc}") from exc
    return model, {"from": str(path), "weights_sha256": sha256_file(path)}


def _train_epoch(
    model, loader, optimizer, scheduler, scaler, device, epoch, config, report, torch
) -> float:
    model.train()
    total, steps = 0.0, len(loader)
    last_report = 0.0
    for step, (images, wanted) in enumerate(loader, start=1):
        images, wanted = images.to(device), wanted.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=scaler is not None):
            out = model(images)["out"]
        # A batch with no labelled pixel at all would give a loss of nan; sum and
        # divide by hand so it gives 0.
        summed = torch.nn.functional.cross_entropy(
            out.float(), wanted, ignore_index=UNKNOWN, reduction="sum"
        )
        loss = summed / (wanted != UNKNOWN).sum().clamp(min=1)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise TrainError(
                f"the loss became {value} at epoch {epoch}, step {step}; try a lower learning rate"
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        if scaler is not None:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= scale
        else:
            optimizer.step()
            stepped = True
        if stepped:
            scheduler.step()
        total += value
        if time.perf_counter() - last_report >= PROGRESS_SECONDS or step == steps:
            last_report = time.perf_counter()
            report.event(
                "step", epoch=epoch, epochs=config.epochs, step=step, steps=steps, loss=value
            )
    return total / max(steps, 1)
