"""The YOLO region models (ultralytics): outlines (``yolo-seg``) and boxes
(``yolo-boxes``).

The outline model gives each region its outline as well as its box, so the
search area follows the real edge of space instead of a rectangle around it. The
box model gives boxes only, as the Faster R-CNN does. Both are trained by
``uapd.train.yolo_seg``; the manifest beside the weights names the classes.

Scores from these models are not on the same scale as the Faster R-CNN's, so the
per-class thresholds of ``RegionConfig`` (tuned for that model) do not apply.
One confidence is used for every class: ``confidence`` in the manifest's
``model_args``, or ``DEFAULT_CONFIDENCE``. ``class_confidence`` there
(``{"lf": 0.7}``) sets it for single classes. Those are the defaults of the
model's threshold table, which can be changed while it runs
(``uapd.regions.thresholds``). So that a threshold can go down as well as up,
the network is run at ``SCORE_FLOOR`` and its predictions are filtered here;
the last frame's are kept and can be filtered again (``refilter``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from uapd.config import RegionConfig
from uapd.labels.automask import MaskSettings, mask_to_polygons
from uapd.pipeline import PipelineError, Region
from uapd.regions.fields import fill_fields
from uapd.regions.manifest import KIND_YOLO_BOXES, KIND_YOLO_SEG, ManifestError, read_manifest
from uapd.regions.rcnn import sha256_file
from uapd.regions.thresholds import (
    SCORE_FLOOR,
    YOLO_DEFAULT,
    LiveThresholds,
    default_thresholds,
)

DEFAULT_CONFIDENCE = YOLO_DEFAULT
# Predictions taken from the network per frame, before the thresholds.
RAW_MAX_DET = 50
DEFAULT_IMAGE_SIZE = 960
# How a predicted mask becomes outlines: small specks dropped, light smoothing.
OUTLINE = MaskSettings(smooth=3, min_piece=0.0005, simplify=1.0)


class YoloSegRegionModel:
    KIND = KIND_YOLO_SEG
    TASK = "segment"

    def __init__(self, weights: str | Path, config: RegionConfig, device: str | None = None):
        self.weights = Path(weights)
        self.config = config
        if not self.weights.is_file():
            raise PipelineError(f"model weights not found: {self.weights}")
        try:
            manifest = read_manifest(self.weights)
        except ManifestError as exc:
            raise PipelineError(str(exc)) from exc
        if manifest is None or manifest.kind != self.KIND:
            raise PipelineError(f"{self.weights} has no {self.KIND!r} manifest")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise PipelineError(
                f"this region model needs the ultralytics package: {exc} "
                "(install with: pip install -e '.[yolo]')"
            ) from exc
        self.manifest = manifest
        # The manifest lists background first, as the box models do; YOLO has no
        # background class, so its class 0 is the manifest's class 1.
        self.classes = manifest.classes
        self.image_size = int(manifest.model_args.get("image_size", DEFAULT_IMAGE_SIZE))
        self.confidence = float(manifest.model_args.get("confidence", DEFAULT_CONFIDENCE))
        self.class_confidence = {
            str(name): float(value)
            for name, value in dict(manifest.model_args.get("class_confidence", {})).items()
        }
        self.device = device
        try:
            self._model = YOLO(str(self.weights), task=self.TASK)
        except Exception as exc:
            raise PipelineError(f"could not load model weights from {self.weights}: {exc}") from exc
        self._sha256 = sha256_file(self.weights)
        # Predictions kept per frame; None keeps every one (labelling).
        self.max_boxes: int | None = config.max_boxes
        self.live = LiveThresholds(self.weights, default_thresholds(manifest, config))
        self.reload_thresholds()
        self._raw: tuple | None = None  # the last frame's predictions

    # --- thresholds (uapd.regions.thresholds) -------------------------------------------

    @property
    def thresholds_version(self) -> int:
        return self.live.version

    def thresholds(self) -> dict[str, float]:
        return dict(self.live.table)

    def set_thresholds(self, table: dict[str, float]) -> None:
        self.live.set(table)

    def reload_thresholds(self) -> bool:
        try:
            return self.live.reload()
        except ValueError as exc:
            raise PipelineError(str(exc)) from exc

    def refilter(self) -> list[Region] | None:
        """The last frame's predictions under the thresholds as they are now."""
        raw = self._raw
        return None if raw is None else self._regions(raw)

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.KIND,
            "weights": str(self.weights),
            "weights_sha256": self._sha256,
            "device": str(self.device or "auto"),
            "classes": list(self.classes),
            "input": self.manifest.input,
            "manifest": True,
            "confidence": self.confidence,
            "class_confidence": dict(self.class_confidence),
            "thresholds": dict(self.live.table),
            "thresholds_from_file": self.live.from_file,
        }

    def detect(self, frame: np.ndarray) -> list[Region]:
        table = self.live.table
        result = self._model.predict(
            frame,
            imgsz=self.image_size,
            # Run low and filtered in _regions, so a threshold can be lowered later.
            conf=min([SCORE_FLOOR, *table.values()]),
            max_det=max(RAW_MAX_DET, self.max_boxes or 0),
            device=self.device,
            retina_masks=self.TASK == "segment",  # masks at the frame's own size
            verbose=False,
        )[0]
        height, width = frame.shape[:2]
        if result.boxes is None or len(result.boxes) == 0:
            raw: tuple = ([], [], [], None, (height, width))
        else:
            masks = result.masks.data.cpu().numpy() > 0.5 if result.masks is not None else None
            if masks is not None and masks.shape[1:] != (height, width):
                masks = None
            raw = (
                result.boxes.xyxy.cpu().tolist(),
                [self.classes[int(label) + 1] for label in result.boxes.cls.cpu().tolist()],
                result.boxes.conf.cpu().tolist(),
                masks,
                (height, width),
            )
        self._raw = raw
        return self._regions(raw)

    def _regions(self, raw: tuple) -> list[Region]:
        """Raw predictions as regions: thresholds, field filling, outlines."""
        boxes, names, scores, masks, (height, width) = raw
        table = self.live.table
        kept = [
            (index, box, name, score)
            for index, (box, name, score) in enumerate(zip(boxes, names, scores, strict=True))
            if score >= table.get(name, self.confidence)
        ]
        kept.sort(key=lambda item: item[3], reverse=True)
        kept = kept[: self.max_boxes]
        if masks is not None and self.config.field_fill > 0 and kept:
            # Fields are made whole before they are outlined (uapd.regions.fields).
            filled = fill_fields(
                [masks[index] for index, *_ in kept],
                [name for _, _, name, _ in kept],
                gap=round(self.config.field_fill * width),
                space_hole_max=self.config.space_hole_max,
            )
            masks = dict(zip((index for index, *_ in kept), filled, strict=True))
        regions = []
        for index, box, name, score in kept:
            pieces = []
            if masks is not None:
                # Each separate piece of the mask is a region of its own, and a hole
                # left in a piece stays a hole (uapd.labels.automask.mask_to_polygons).
                pieces, _ = mask_to_polygons(masks[index], (0, 0, width, height), OUTLINE)
            if not pieces:
                regions.append(Region(name, tuple(float(v) for v in box), float(score)))
                continue
            for points in pieces:
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                regions.append(
                    Region(name, (min(xs), min(ys), max(xs), max(ys)), float(score), points)
                )
        regions.sort(key=lambda r: r.score, reverse=True)
        return regions

    def close(self) -> None:
        self._model = None


class YoloBoxRegionModel(YoloSegRegionModel):
    """The same, for weights that give boxes only."""

    KIND = KIND_YOLO_BOXES
    TASK = "detect"
