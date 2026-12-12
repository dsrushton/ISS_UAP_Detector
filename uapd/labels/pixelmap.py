"""Labels of a frame as one class per pixel, for a per-pixel region model.

The outlines of space, the Earth and the station are drawn into a map the size
of the frame. A pixel no outline covers is ``UNKNOWN`` and is left out of
training: it is not called station. The labels do not reach everywhere (the
glow along the limb, the night side of the Earth, glare, the parts of the
station outside its January 2025 box), and "everything else is station" teaches
those as station (docs/PER_PIXEL_SEG.md).

Boxes of lens flares, the sun, total darkness and no feed are ``UNKNOWN`` too,
whatever is drawn under them: what the picture shows there is not a field, and
the box model reports those classes.

No PyTorch here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# The classes of the map, in the order of their values.
PIXEL_CLASSES = ("space", "earth", "iss")
UNKNOWN = 255

# Labels drawn as each class. Later classes are drawn first, so space and the
# Earth win where outlines overlap: the station was found as what they leave.
DRAWN_AS = {"space": 0, "earth": 1, "iss": 2, "panel": 2}
# Labels whose boxes are left out of training.
LEFT_OUT = ("lf", "sun", "td", "nofeed")


def class_map(
    labels: Sequence[str],
    boxes: Sequence[Sequence[float]],
    outlines: Sequence[Sequence[Sequence[float]]],
    width: int,
    height: int,
) -> np.ndarray:
    """A ``height`` x ``width`` map of class values, ``UNKNOWN`` where nothing is known.

    ``outlines`` has one entry per label, empty for a label that is only a box,
    or is empty altogether when no label has an outline. A field label that is
    only a box says nothing about single pixels and is not drawn.
    """
    import cv2

    out = np.full((height, width), UNKNOWN, np.uint8)
    outlines = outlines or [()] * len(labels)
    for value in sorted(set(DRAWN_AS.values()), reverse=True):
        for label, points in zip(labels, outlines, strict=True):
            if DRAWN_AS.get(label) == value and len(points) >= 3:
                cv2.fillPoly(out, [np.round(np.array(points)).astype(np.int32)], value)
    for label, box in zip(labels, boxes, strict=True):
        if label in LEFT_OUT:
            x1, y1 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
            x2, y2 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
            out[y1:y2, x1:x2] = UNKNOWN
    return out


def regions_map(regions: Sequence, width: int, height: int) -> np.ndarray:
    """What a region model said of a frame, as the same kind of map.

    ``regions`` are ``uapd.pipeline.Region``s. Those of the field classes are
    drawn, the highest score last so that it wins an overlap; a region with no
    outline is its whole box. A pixel in no region is ``UNKNOWN``.
    """
    import cv2

    out = np.full((height, width), UNKNOWN, np.uint8)
    for region in sorted(regions, key=lambda r: r.score):
        value = DRAWN_AS.get(region.label)
        if value is None or region.label not in PIXEL_CLASSES:
            continue
        if len(region.outline) >= 3:
            cv2.fillPoly(out, [np.round(np.array(region.outline)).astype(np.int32)], value)
        else:
            x1, y1, x2, y2 = (int(round(v)) for v in region.box)
            out[max(y1, 0) : y2, max(x1, 0) : x2] = value
    return out


def confusion(truth: np.ndarray, said: np.ndarray) -> np.ndarray:
    """Pixel counts as ``[true class][said class]``; the last column is "nothing said".

    Pixels whose true class is ``UNKNOWN`` are not counted.
    """
    count = len(PIXEL_CLASSES)
    known = truth != UNKNOWN
    column = np.where(said[known] == UNKNOWN, count, said[known]).astype(np.int64)
    flat = truth[known].astype(np.int64) * (count + 1) + column
    return np.bincount(flat, minlength=count * (count + 1)).reshape(count, count + 1)


def overlap_scores(matrix: np.ndarray) -> dict:
    """Overlap (IoU) of each class from a ``confusion`` matrix, and their mean.

    A class with no labelled pixels has no score and is left out of the mean.
    ``unsaid`` is the share of labelled pixels the model put in no class.
    """
    iou: dict[str, float | None] = {}
    for index, name in enumerate(PIXEL_CLASSES):
        true = int(matrix[index].sum())
        hit = int(matrix[index, index])
        said = int(matrix[:, index].sum())
        iou[name] = round(hit / (true + said - hit), 4) if true else None
    scored = [v for v in iou.values() if v is not None]
    total = int(matrix.sum())
    return {
        "mean_iou": round(sum(scored) / len(scored), 4) if scored else None,
        "iou": iou,
        "pixel_accuracy": round(int(np.trace(matrix[:, :-1])) / total, 4) if total else None,
        "unsaid": round(int(matrix[:, -1].sum()) / total, 4) if total else None,
        "pixels": total,
    }
