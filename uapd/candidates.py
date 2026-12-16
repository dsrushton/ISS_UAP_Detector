"""Candidate generator: bright objects enclosed by dark space.

Ported from V1's ``detect_anomalies`` / ``analyze_object`` with these differences:

* Everything is measured at full resolution on the cropped frame. V1 measured on
  a 0.6x image and compared against full-scale thresholds.
* ``area`` is the number of pixels the object covers. V1 used ``cv2.contourArea``,
  which is 16 for a 5x5 px object, and required 10 contour points.
* The background is a real ring around the object. V1 built its ring with the
  morphology kernel (size 1), which is empty, so its background was always 0.
* The edge gate is the distance from the top edge of the frame (``top_margin``),
  where the camera leaves artifacts. V1 measured the distance to the border of the
  space region and rejected on that; it is no longer measured.
* Nothing is dropped silently. Every measured candidate is returned with its full
  measurement vector and every gate it failed; an empty ``failed`` means it was
  accepted. Candidates too faint to pass the contrast gate whatever their
  background are counted (``CandidateSet.faint``) rather than measured, unless
  ``measure_faint`` is set.
* With ``noise_gate`` on, the sky's own noise is measured on every frame
  (``sky_noise``) and two things follow it. "Dark" is whatever is no brighter than
  the sky's usual pixel plus ``noise_dark_sigmas`` times its noise, when that is
  more than ``dark_region_threshold``: on a noisy night-side sky a fixed threshold
  leaves an object enclosed by dark only when the noise happens to close a loop
  around it. A pixel is then part of an object only when it is brighter than that
  as well as ``min_object_brightness``. And an object's brightest pixel must stand
  ``noise_peak_sigmas`` times the noise above the sky's usual pixel (the ``sky_noise`` gate): noise
  blobs are large enough and bright enough on average to pass the other gates,
  but have no bright pixel. Candidates that cannot pass it are counted
  (``CandidateSet.below_noise``), as the faint ones are.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from uapd.config import CandidateConfig

Box = tuple[float, float, float, float]  # x1, y1, x2, y2

# Region classes whose distance to each candidate is measured.
CONTEXT_LABELS = ("lf", "iss", "panel")

# Gate names, in the order they are checked.
GATE_MIN_DIMENSION = "min_dimension"
GATE_MAX_SIZE = "max_size"
GATE_MIN_AREA = "min_area"
GATE_ASPECT_RATIO = "aspect_ratio"
GATE_MIN_BRIGHTNESS = "min_brightness"
GATE_MAX_BRIGHTNESS = "max_brightness"
GATE_BG_BRIGHTNESS = "bg_brightness"
GATE_CONTRAST = "contrast"
GATE_TOP_EDGE = "top_edge"
GATE_SKY_NOISE = "sky_noise"
GATE_AVOID_BOX = "avoid_box"


def overlap_gate(label: str) -> str:
    return f"overlap_{label}"


@dataclass(frozen=True)
class SearchArea:
    """Where to look. Rebuilt only when the space regions change."""

    mask: np.ndarray  # uint8, 255 inside space
    bounds: tuple[int, int, int, int]  # x, y, w, h of the mask's bounding box


@dataclass(frozen=True)
class SkyNoise:
    """The noise of the searched sky on one frame, and the two limits made from it."""

    median: float  # the sky's usual pixel, to a part of a brightness step
    sigma: float  # its spread: 1.4826 x the median distance from the median, at least 1
    dark_threshold: int  # pixels no brighter than this were dark on this frame
    peak_floor: float  # an object's brightest pixel had to reach this

    def record(self) -> dict[str, float]:
        return {
            "median": round(self.median, 2),
            "sigma": round(self.sigma, 2),
            "dark_threshold": self.dark_threshold,
            "peak_floor": round(self.peak_floor, 2),
        }


def sky_noise(value: np.ndarray, space: np.ndarray, config: CandidateConfig) -> SkyNoise:
    """Measure the noise of ``value`` where ``space`` is set.

    Median and median distance from it, so that neither an object nor a bright
    edge that the space mask lets in moves the answer. Both come from the
    histogram: numpy's median over a quarter of a million pixels is far slower.
    """
    counts = cv2.calcHist([value], [0], space, [256], [0, 256]).ravel().astype(np.float64)
    if counts.sum() == 0:
        median, sigma = 0.0, 1.0
    else:
        median = _histogram_median(counts)
        distance = np.zeros(256, np.float64)
        np.add.at(distance, np.abs(np.arange(256) - int(median)), counts)
        # A clean sky has no spread at all; one brightness step is the least that counts.
        sigma = max(1.4826 * _histogram_median(distance), 1.0)
    dark = max(config.dark_region_threshold, median + config.noise_dark_sigmas * sigma)
    dark = int(min(dark, 255))
    return SkyNoise(
        median=float(median),
        sigma=float(sigma),
        dark_threshold=dark,
        # Never under noise_peak_min: on a quiet sky the noise alone sets a floor
        # low enough for hot pixels to clear.
        peak_floor=float(max(median + config.noise_peak_sigmas * sigma, config.noise_peak_min)),
    )


def _histogram_median(counts: np.ndarray) -> float:
    """The median of whole-number values counted in ``counts``, to a part of a step.

    Each value's pixels are spread evenly over its step, so the answer moves
    smoothly from frame to frame: whole steps would move the peak floor by a
    whole ``noise_peak_sigmas`` at a time.
    """
    half = counts.sum() / 2
    reached = np.cumsum(counts)
    at = int(np.searchsorted(reached, half))
    before = reached[at - 1] if at else 0.0
    return at - 0.5 + (half - before) / counts[at] if counts[at] else float(at)


@dataclass(frozen=True)
class Candidate:
    box: tuple[int, int, int, int]  # x, y, w, h in the cropped frame
    metrics: dict[str, Any]
    failed: tuple[str, ...]  # gates failed, in check order; empty when accepted

    @property
    def accepted(self) -> bool:
        return not self.failed


@dataclass(frozen=True)
class CandidateSet:
    candidates: list[Candidate]
    found: int  # objects found, before any were set aside
    faint: int = 0  # certain contrast rejects that were counted, not measured
    below_noise: int = 0  # certain sky_noise rejects that were counted, not measured
    noise: SkyNoise | None = None  # the sky's noise on this frame, when noise_gate is on

    @property
    def truncated(self) -> bool:
        """True when the max_candidates limit left some objects unmeasured."""
        return self.found > len(self.candidates) + self.faint + self.below_noise


Outline = Sequence[tuple[float, float]]


def build_search_area(
    shape: tuple[int, int],
    space_boxes: Sequence[Box],
    space_outlines: Sequence[Outline] = (),
    not_space: Sequence[Outline] = (),
) -> SearchArea:
    """Combine the space regions into one mask for a frame of ``shape`` (height, width).

    Space is the boxes plus the outlines, less the ``not_space`` outlines (the
    shapes of other regions, which a space outline can enclose).
    """
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    for x1, y1, x2, y2 in space_boxes:
        cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)
    for points in space_outlines:
        cv2.fillPoly(mask, [np.array(points, np.int32)], 255)
    for points in not_space:
        cv2.fillPoly(mask, [np.array(points, np.int32)], 0)

    return SearchArea(mask=mask, bounds=cv2.boundingRect(mask))


def find_candidates(
    frame: np.ndarray,
    area: SearchArea,
    config: CandidateConfig,
    region_boxes: Mapping[str, Sequence[Box]] | None = None,
    avoid_boxes: Sequence[Box] = (),
) -> CandidateSet:
    """Find and measure every bright object enclosed by dark space in ``frame``.

    ``frame`` is the cropped BGR (or single-channel) frame that ``area`` was built
    for. ``region_boxes`` maps region labels to boxes; distances to the
    ``CONTEXT_LABELS`` classes are measured for every candidate.
    """
    if frame.shape[:2] != area.mask.shape:
        raise ValueError(
            f"frame is {frame.shape[1]}x{frame.shape[0]} but the search area is "
            f"{area.mask.shape[1]}x{area.mask.shape[0]}"
        )
    rx, ry, rw, rh = area.bounds
    if rw == 0 or rh == 0:
        return CandidateSet(candidates=[], found=0)
    region_boxes = region_boxes or {}

    roi = frame[ry : ry + rh, rx : rx + rw]
    value = _max_channel(roi)
    space = area.mask[ry : ry + rh, rx : rx + rw]

    noise = sky_noise(value, space, config) if config.noise_gate else None
    dark_threshold = noise.dark_threshold if noise else config.dark_region_threshold
    peak_floor = noise.peak_floor if noise else None

    search = _search_mask(value, space, config, dark_threshold)
    contours, _ = cv2.findContours(search, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = len(contours)
    faint = 0
    below_noise = 0
    if not config.measure_faint:
        # Contrast is object mean minus background, so it cannot exceed the brightest
        # pixel in the object's box. Below min_contrast the contrast gate must fail.
        kept = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            brightest = value[y : y + h, x : x + w].max()
            if brightest < config.min_contrast:
                faint += 1
            elif peak_floor is not None and brightest < peak_floor:
                # No pixel of the object's box reaches the floor, so none of the
                # object does: the sky_noise gate must fail.
                below_noise += 1
            else:
                kept.append(contour)
        contours = kept
    if len(contours) > config.max_candidates:
        contours = sorted(contours, key=_bbox_area, reverse=True)[: config.max_candidates]

    candidates = [
        _measure(contour, value, (rx, ry), config, region_boxes, avoid_boxes, peak_floor)
        for contour in contours
    ]
    # Stable order, independent of how OpenCV walked the mask.
    candidates.sort(key=lambda c: (c.box[1], c.box[0], c.box[3], c.box[2]))
    return CandidateSet(
        candidates=candidates, found=found, faint=faint, below_noise=below_noise, noise=noise
    )


def _max_channel(image: np.ndarray) -> np.ndarray:
    """Brightest of the colour channels per pixel (numpy's max over the axis is ~20x slower)."""
    if image.ndim == 2:
        return image
    channels = cv2.split(image)
    value = channels[0]
    for channel in channels[1:]:
        value = cv2.max(value, channel)
    return value


def _search_mask(
    value: np.ndarray, space: np.ndarray, config: CandidateConfig, dark_threshold: int
) -> np.ndarray:
    """Bright pixels that lie inside an outline of dark space (V1's hybrid mask).

    ``dark_threshold`` is ``config.dark_region_threshold``, or the frame's own
    when the noise gate is on.
    """
    kernel = np.ones((config.morph_kernel_size, config.morph_kernel_size), np.uint8)

    _, dark = cv2.threshold(value, dark_threshold, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    dark = cv2.bitwise_and(dark, space)

    # Filling the outer outlines of the dark areas turns anything they enclose into
    # search area. Bright areas that reach the edge of the dark are not enclosed.
    outlines, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    enclosed = np.zeros_like(space)
    cv2.drawContours(enclosed, outlines, -1, 255, -1)

    # Where the frame's own dark threshold is above min_object_brightness, pixels
    # between the two are sky: counted as bright they would join an object to the
    # noise beside it.
    bright_above = max(config.min_object_brightness, dark_threshold)
    _, bright = cv2.threshold(value, bright_above, 255, cv2.THRESH_BINARY)
    bright = cv2.dilate(bright, kernel)
    return cv2.bitwise_and(bright, enclosed)


def _bbox_area(contour: np.ndarray) -> int:
    _, _, w, h = cv2.boundingRect(contour)
    return w * h


def _measure(
    contour: np.ndarray,
    value: np.ndarray,
    offset: tuple[int, int],
    config: CandidateConfig,
    region_boxes: Mapping[str, Sequence[Box]],
    avoid_boxes: Sequence[Box],
    peak_floor: float | None = None,
) -> Candidate:
    x, y, w, h = cv2.boundingRect(contour)

    # Work in a small window around the object: its box plus the background ring.
    pad = max(config.background_ring, 0)
    wx1, wy1 = max(x - pad, 0), max(y - pad, 0)
    wx2, wy2 = min(x + w + pad, value.shape[1]), min(y + h + pad, value.shape[0])
    window = value[wy1:wy2, wx1:wx2]

    obj = np.zeros(window.shape, np.uint8)
    cv2.drawContours(obj, [contour], -1, 255, -1, offset=(-wx1, -wy1))
    ring_kernel = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
    ring = cv2.bitwise_xor(cv2.dilate(obj, ring_kernel), obj)

    area = int(cv2.countNonZero(obj))
    obj_brightness = float(cv2.mean(window, mask=obj)[0])
    peak_brightness = int(window[obj > 0].max())
    if cv2.countNonZero(ring):
        bg_brightness = float(cv2.mean(window, mask=ring)[0])
        contrast = obj_brightness - bg_brightness
    else:
        bg_brightness = None
        contrast = None

    gx, gy = x + offset[0], y + offset[1]
    box_xyxy = (gx, gy, gx + w, gy + h)
    aspect_ratio = w / h

    metrics: dict[str, Any] = {
        "width": w,
        "height": h,
        "area": area,
        "bbox_area": w * h,
        "aspect_ratio": aspect_ratio,
        "obj_brightness": obj_brightness,
        "peak_brightness": peak_brightness,
        "bg_brightness": bg_brightness,
        "contrast": contrast,
        "top_distance": gy,  # rows between the top edge of the frame and the object
    }

    failed: list[str] = []
    if w < config.min_dimension or h < config.min_dimension:
        failed.append(GATE_MIN_DIMENSION)
    if w > config.max_width or h > config.max_height:
        failed.append(GATE_MAX_SIZE)
    if area < config.min_area:
        failed.append(GATE_MIN_AREA)
    if aspect_ratio > config.max_aspect_ratio or aspect_ratio < 1 / config.max_aspect_ratio:
        failed.append(GATE_ASPECT_RATIO)
    if obj_brightness <= config.min_object_brightness:
        failed.append(GATE_MIN_BRIGHTNESS)
    if obj_brightness >= config.max_object_brightness:
        failed.append(GATE_MAX_BRIGHTNESS)
    if bg_brightness is not None and bg_brightness > config.max_bg_brightness:
        failed.append(GATE_BG_BRIGHTNESS)
    if contrast is not None and contrast < config.min_contrast:
        failed.append(GATE_CONTRAST)
    if gy < config.top_margin:
        failed.append(GATE_TOP_EDGE)
    if peak_floor is not None and peak_brightness < peak_floor:
        failed.append(GATE_SKY_NOISE)

    filtered = {"lf": config.filter_lf, "iss": config.filter_iss, "panel": config.filter_panel}
    for label in CONTEXT_LABELS:
        distance, overlaps = _nearest(box_xyxy, region_boxes.get(label, ()))
        metrics[f"distance_{label}"] = distance
        if filtered[label] and overlaps:
            failed.append(overlap_gate(label))
    if _nearest(box_xyxy, avoid_boxes)[1]:
        failed.append(GATE_AVOID_BOX)

    return Candidate(box=(gx, gy, w, h), metrics=metrics, failed=tuple(failed))


def _nearest(box: Box, others: Sequence[Box]) -> tuple[float | None, bool]:
    """Gap in pixels to the nearest of ``others`` (None when empty), and whether any overlaps.

    Boxes that only share an edge have a gap of 0 but do not overlap.
    """
    best: float | None = None
    overlaps = False
    for other in others:
        gap = math.hypot(
            max(other[0] - box[2], box[0] - other[2], 0.0),
            max(other[1] - box[3], box[1] - other[3], 0.0),
        )
        if best is None or gap < best:
            best = gap
        if box[0] < other[2] and box[2] > other[0] and box[1] < other[3] and box[3] > other[1]:
            overlaps = True
    return best, overlaps
