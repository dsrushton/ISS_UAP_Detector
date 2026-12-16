"""The per-pixel region model (``pixel-seg``): every pixel of the frame gets one
of space, Earth and station.

The YOLO outline model finds separate objects and trims each mask to its box, so
a field ends where its box ends (docs/PER_PIXEL_SEG.md). This model has no boxes
and no objects: it gives each pixel a probability for every class, and a class's
region is the pixels where it is the likeliest. Each separate piece of a class
is returned as a ``Region`` with its outline, so everything downstream works as
it does for the outline model.

Thresholds: a pixel belongs to its likeliest class only when that probability is
at least the class's threshold; otherwise it is in no region. ``confidence`` in
the manifest's ``model_args`` is the default for every class. A region's score
is the mean probability of its class over its pixels. ``max_boxes`` does not
apply: the pieces are not ranked predictions.

It supplies space, Earth and the station only. Lens flares, the sun, total
darkness and no feed come from a box model run as the second model
(``uapd.regions.combined``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from uapd.config import RegionConfig
from uapd.labels.automask import MaskSettings, mask_to_polygons
from uapd.pipeline import PipelineError, Region
from uapd.regions.fields import fill_space_holes
from uapd.regions.manifest import (
    KIND_PIXEL_SEG,
    ManifestError,
    read_manifest,
)
from uapd.regions.rcnn import model_input, sha256_file
from uapd.regions.thresholds import LiveThresholds, default_thresholds

DEFAULT_NETWORK = "deeplabv3_mobilenet_v3_large"
DEFAULT_CONFIDENCE = 0.5
# How a class's pixels become outlines: small specks dropped, light smoothing.
OUTLINE = MaskSettings(smooth=3, min_piece=0.0005, simplify=1.0)


def build_network(num_classes: int, network: str = DEFAULT_NETWORK) -> Any:
    """The network, without downloading pretrained weights."""
    from torchvision.models import segmentation

    if network != DEFAULT_NETWORK:
        raise ValueError(f"unknown pixel-seg network {network!r}")
    return segmentation.deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=num_classes, aux_loss=False
    )


def class_masks(probabilities: np.ndarray, thresholds: list[float]) -> list[np.ndarray]:
    """One boolean mask per class: the pixels where it is the likeliest class and
    at least as likely as its threshold."""
    best = probabilities.argmax(0)
    top = probabilities.max(0)
    return [(best == i) & (top >= t) for i, t in enumerate(thresholds)]


class PixelSegRegionModel:
    KIND = KIND_PIXEL_SEG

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
            import torch
        except ImportError as exc:
            raise PipelineError(
                f"this region model needs PyTorch and torchvision: {exc} "
                "(install with: pip install -e '.[torch]')"
            ) from exc
        self._torch = torch
        self.manifest = manifest
        # The manifest lists background first, as the other kinds do; the network
        # has no background class, so its output 0 is the manifest's class 1.
        self.classes = manifest.classes
        self.names = tuple(manifest.classes[1:])
        self.confidence = float(manifest.model_args.get("confidence", DEFAULT_CONFIDENCE))
        self.input = manifest.input
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            model = build_network(
                len(self.names), str(manifest.model_args.get("network", DEFAULT_NETWORK))
            )
            model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True))
        except Exception as exc:
            raise PipelineError(f"could not load model weights from {self.weights}: {exc}") from exc
        self._model = model.to(self.device).eval()
        self._sha256 = sha256_file(self.weights)
        self.max_boxes: int | None = config.max_boxes  # kept for the callers; not used
        self.live = LiveThresholds(self.weights, default_thresholds(manifest, config))
        self.reload_thresholds()
        self._raw: np.ndarray | None = None  # the last frame's probabilities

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
        """The last frame's probabilities under the thresholds as they are now."""
        raw = self._raw
        return None if raw is None else self._regions(raw)

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.KIND,
            "weights": str(self.weights),
            "weights_sha256": self._sha256,
            "device": str(self.device),
            "classes": list(self.classes),
            "input": self.input,
            "manifest": True,
            "confidence": self.confidence,
            "thresholds": dict(self.live.table),
            "thresholds_from_file": self.live.from_file,
        }

    def probabilities(self, frame: np.ndarray) -> np.ndarray:
        """Class probabilities of a cropped BGR frame, as (class, height, width)."""
        torch = self._torch
        image = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            logits = self._model(model_input(image, self.input)[None])["out"][0]
            return logits.float().softmax(0).cpu().numpy()

    def detect(self, frame: np.ndarray) -> list[Region]:
        self._raw = self.probabilities(frame)
        return self._regions(self._raw)

    def _regions(self, probabilities: np.ndarray) -> list[Region]:
        height, width = probabilities.shape[1:]
        table = self.live.table
        masks = class_masks(
            probabilities, [table.get(name, self.confidence) for name in self.names]
        )
        if self.config.field_fill > 0:
            masks = fill_space_holes(masks, self.names, self.config.space_hole_max)
        regions = []
        for index, name in enumerate(self.names):
            if not masks[index].any():
                continue
            # Each separate piece is a region of its own, and a hole left in a piece
            # stays a hole (uapd.labels.automask.mask_to_polygons).
            pieces, _ = mask_to_polygons(masks[index], (0, 0, width, height), OUTLINE)
            for points in pieces:
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                box = (min(xs), min(ys), max(xs), max(ys))
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]) + 1, int(box[3]) + 1
                inside = masks[index][y1:y2, x1:x2]
                near = probabilities[index, y1:y2, x1:x2][inside]
                score = float(near.mean()) if near.size else 0.0
                regions.append(Region(name, box, score, points))
        regions.sort(key=lambda r: r.score, reverse=True)
        return regions

    def close(self) -> None:
        self._model = None
