"""Make the masks of the large fields (space, Earth, station) whole.

An outline model marks pixel by pixel, so a field comes back with holes and
narrow cuts wherever something in it does not look like the rest: a white cloud
in the Earth, a small object in space. A cut around an object in space takes the
object out of the search area, which is the opposite of what the search is for.

``fill_fields`` closes those holes and cuts, with one limit: a pixel that another
mask of the same frame covers is left alone. So space seen through the station's
truss stays space, and a module standing in space stays out of it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

FIELDS = ("space", "earth", "iss")


def fill_fields(
    masks: Sequence[np.ndarray],
    labels: Sequence[str],
    gap: int,
    space_hole_max: float,
) -> list[np.ndarray]:
    """The masks, with those of the field classes filled in.

    ``masks`` are boolean arrays of one frame, ``labels`` their classes. Cuts
    narrower than ``gap`` pixels are closed. Holes are filled whatever their
    size, except in space, where a hole larger than ``space_hole_max`` (share of
    the frame) is kept: nothing that size is an object the search would report,
    and it may be a part of the station the model did not mark.
    """
    import cv2

    masks = [np.asarray(m, bool) for m in masks]
    if not masks:
        return []
    covered = np.sum(masks, axis=0, dtype=np.uint16)
    kernel = None
    if gap > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    out = []
    for mask, label in zip(masks, labels, strict=True):
        if label not in FIELDS or not mask.any():
            out.append(mask)
            continue
        own = mask.astype(np.uint8) * 255
        outer, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        whole = np.zeros_like(own)
        cv2.drawContours(whole, outer, -1, 255, -1)
        holes = cv2.bitwise_and(whole, cv2.bitwise_not(own))
        if label == "space" and holes.any():
            holes = _drop_large(holes, space_hole_max * mask.size)
        added = cv2.bitwise_or(own, holes)
        if kernel is not None:
            # Padded with copies of the edge, so the frame edge changes nothing.
            padded = cv2.copyMakeBorder(added, gap, gap, gap, gap, cv2.BORDER_REPLICATE)
            closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
            added = closed[gap:-gap, gap:-gap]
        claimed = (covered - mask) > 0
        out.append(mask | ((added > 0) & ~claimed))
    return out


def _drop_large(holes: np.ndarray, largest: float) -> np.ndarray:
    import cv2

    count, marked, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] <= largest
    return np.where(keep[marked], 255, 0).astype(np.uint8)


def fill_space_holes(
    masks: Sequence[np.ndarray], labels: Sequence[str], space_hole_max: float
) -> list[np.ndarray]:
    """For masks that share the frame between them (a per-pixel model): give
    space the islands that lie inside it.

    Such a model puts every pixel in one class, so a small bright thing in open
    space may come back as a speck of station or Earth, or of nothing, and would
    then be outside the search area. Every island wholly surrounded by space and
    no larger than ``space_hole_max`` (share of the frame) becomes space and is
    taken out of the other masks. A larger one is left: it may be a real part of
    the station.
    """
    import cv2

    masks = [np.asarray(m, bool) for m in masks]
    if "space" not in labels:
        return masks
    at = list(labels).index("space")
    own = masks[at].astype(np.uint8) * 255
    outer, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    whole = np.zeros_like(own)
    cv2.drawContours(whole, outer, -1, 255, -1)
    holes = cv2.bitwise_and(whole, cv2.bitwise_not(own))
    if not holes.any():
        return masks
    filled = _drop_large(holes, space_hole_max * own.size) > 0
    return [m | filled if i == at else m & ~filled for i, m in enumerate(masks)]
