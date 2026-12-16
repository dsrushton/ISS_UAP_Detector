"""Edits a person makes to an outlined label folder, one click at a time.

* ``add_outline`` - outline whatever is at a point (with a mask model) and label it.
* ``add_box`` - label a box a person drew (lens flares and the like).
* ``remove_outline`` - take away the outline under a point.
* ``remove_at`` - take away the outline or box under a point. A piece of the
  station found by elimination can be taken away too: it is remembered as erased
  (``elimination.json``, "removed"), so it stays away when the station is worked
  out again.
* ``undo`` - put the labels back as they were before the last edit.

Each edit can cover one frame or every frame of the folder: a clip's camera
barely moves, so the same point usually lands on the same thing in all of them.
After an edit the class found by elimination (the station; see
``uapd.labels.automask.eliminate_folder``) is worked out again for the frames
that changed, so adding a missing piece of Earth also takes it out of the station.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from uapd.labels import KIND_BOX, KIND_POLYGON, Annotation, LabelError, Sample, load_folder
from uapd.labels.automask import (
    ELIMINATION_FILE,
    SOURCE_ELIMINATION,
    SOURCE_HUMAN,
    MaskSettings,
    carve,
    eliminate_sample,
    fill_annotations,
    mask_to_polygons,
    read_elimination,
    removed_pieces,
    write_elimination,
)
from uapd.labels.store import LABELS_FILE, write_folder

UNDO_FILE = "labels.undo.json"
ELIMINATION_UNDO_FILE = "elimination.undo.json"
CLICK_SOURCE = f"{SOURCE_HUMAN}-click"
BOX_SOURCE = f"{SOURCE_HUMAN}-box"
# A drawn box smaller than this on either side is taken for a slip of the hand.
MIN_BOX = 3.0
CLICK_SETTINGS = MaskSettings(min_piece=0.0005)
ELIMINATION_SETTINGS = MaskSettings(min_piece=0.002)

PointMasker = Callable[[np.ndarray, Sequence[float]], np.ndarray]
Progress = Callable[[int, int], None]


def _inside(points: Sequence[tuple[float, float]], point: Sequence[float]) -> bool:
    import cv2

    contour = np.array(points, np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def _area(annotation: Annotation) -> float:
    x1, y1, x2, y2 = annotation.box
    return (x2 - x1) * (y2 - y1)


def keep_undo(folder: Path, stored: dict[str, Any] | None = None) -> None:
    """Keep the labels as they are now for ``undo``, before an edit is saved.

    ``stored`` is the folder's elimination record when the edit changes it too
    (pieces erased); it is then written, and the record as it was is kept as well.
    """
    folder = Path(folder)
    shutil.copyfile(folder / LABELS_FILE, folder / UNDO_FILE)
    if stored is None:
        (folder / ELIMINATION_UNDO_FILE).unlink(missing_ok=True)
    else:
        shutil.copyfile(folder / ELIMINATION_FILE, folder / ELIMINATION_UNDO_FILE)
        write_elimination(folder, stored)


def _apply(
    folder: Path,
    frames: Sequence[str] | None,
    change: Callable[[Sample, np.ndarray], list[Annotation] | None],
    progress: Progress | None,
    erased: dict[str, list[Any]] | None = None,
) -> int:
    """Run ``change`` on the chosen frames and save. Returns how many frames changed.

    ``erased`` is filled by ``change``: per image, the pieces of the eliminated
    class it took away, to be remembered as erased.
    """
    import cv2

    folder = Path(folder)
    labels = load_folder(folder)
    if labels.format != "labels-json":
        raise LabelError(f"{folder} has no {LABELS_FILE}; only outlined folders can be edited")
    chosen = None if frames is None else set(frames)
    todo = [s for s in labels.samples if chosen is None or s.image.name in chosen]
    stored = read_elimination(folder)
    changed, stored_changed = 0, False
    result: dict[str, Sample] = {}
    for number, sample in enumerate(todo, start=1):
        image = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
        if image is None:
            raise LabelError(f"could not read image {sample.image}")
        annotations = change(sample, image)
        if annotations is not None:
            if stored is not None:
                pieces = (erased or {}).get(sample.image.name)
                if pieces:
                    stored.setdefault("removed", {}).setdefault(sample.image.name, []).extend(
                        pieces
                    )
                    stored_changed = True
                annotations = eliminate_sample(
                    annotations,
                    stored["boxes"].get(sample.image.name, []),
                    image.shape[:2],
                    ELIMINATION_SETTINGS,
                    stored["target"],
                    removed=removed_pieces(stored, sample.image.name),
                )
            result[sample.image.name] = Sample(sample.image, tuple(annotations), sample.group)
            changed += 1
        if progress is not None:
            progress(number, len(todo))
    if changed:
        keep_undo(folder, stored if stored_changed else None)
        write_folder(folder, [result.get(s.image.name, s) for s in labels.samples])
    return changed


def add_outline(
    folder: Path,
    label: str,
    point: Sequence[float],
    masker: PointMasker,
    frames: Sequence[str] | None = None,
    progress: Progress | None = None,
) -> int:
    """Outline what is at ``point`` in each of ``frames`` (None = all) and label it."""

    def change(sample: Sample, image: np.ndarray) -> list[Annotation] | None:
        import cv2

        height, width = image.shape[:2]
        polygons, _ = mask_to_polygons(masker(image, point), (0, 0, width, height), CLICK_SETTINGS)
        if not polygons:
            return None
        # What a person outlines comes out of the model's space and Earth outlines.
        shape = (height, width)
        clicked = np.zeros(shape, np.uint8)
        for points in polygons:
            cv2.fillPoly(clicked, [np.array(points, np.int32)], 255)
        current: list[Annotation] = list(sample.annotations)
        for other in ("space", "earth"):
            if other == label.lower():
                continue
            theirs = [
                a
                for a in current
                if a.label.lower() == other
                and a.kind == KIND_POLYGON
                and not a.source.startswith(SOURCE_HUMAN)
            ]
            before = fill_annotations(shape, theirs, [other]) > 0
            if (before & (clicked > 0)).any():
                source = theirs[0].source
                current = carve(
                    current, shape, other, before & (clicked == 0), ELIMINATION_SETTINGS, source
                )
        added = []
        for points in polygons:
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            added.append(
                Annotation(
                    label,
                    (min(xs), min(ys), max(xs), max(ys)),
                    KIND_POLYGON,
                    points,
                    source=CLICK_SOURCE,
                )
            )
        return [*current, *added]

    return _apply(folder, frames, change, progress)


def add_box(
    folder: Path,
    label: str,
    box: Sequence[float] | None,
    frames: Sequence[str] | None = None,
    progress: Progress | None = None,
) -> int:
    """Label ``box`` (x1, y1, x2, y2; None = the whole frame) in each of ``frames``."""

    def change(sample: Sample, image: np.ndarray) -> list[Annotation] | None:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (0.0, 0.0, width, height) if box is None else box
        x1, x2 = sorted((min(max(float(x1), 0.0), width), min(max(float(x2), 0.0), width)))
        y1, y2 = sorted((min(max(float(y1), 0.0), height), min(max(float(y2), 0.0), height)))
        if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
            return None
        added = Annotation(label, (x1, y1, x2, y2), KIND_BOX, source=BOX_SOURCE)
        return [*sample.annotations, added]

    return _apply(folder, frames, change, progress)


def annotation_at(sample: Sample, point: Sequence[float]) -> Annotation | None:
    """The smallest outline or box under ``point`` that a person can remove, if any."""
    x, y = float(point[0]), float(point[1])
    under = []
    for a in sample.annotations:
        if a.kind == KIND_POLYGON:
            if _inside(a.points, point):
                under.append(a)
        elif a.box[0] <= x <= a.box[2] and a.box[1] <= y <= a.box[3]:
            under.append(a)
    return min(under, key=_area) if under else None


def remove_at(
    folder: Path,
    point: Sequence[float],
    label: str | None = None,
    kind: str | None = None,
    frames: Sequence[str] | None = None,
    progress: Progress | None = None,
) -> int:
    """Take away the smallest outline or box under ``point`` (of ``label`` and
    ``kind``, if given), in each of ``frames``."""
    stored = read_elimination(Path(folder))
    target = str(stored["target"]).lower() if stored else None
    erased: dict[str, list[Any]] = {}

    def change(sample: Sample, image: np.ndarray) -> list[Annotation] | None:
        candidates = replace(
            sample,
            annotations=tuple(
                a
                for a in sample.annotations
                if (label is None or a.label.lower() == label.lower())
                and (kind is None or a.kind == kind)
            ),
        )
        found = annotation_at(candidates, point)
        if found is None:
            return None
        if found.label.lower() == target and found.source == SOURCE_ELIMINATION:
            # A piece of the class found by elimination: it would be worked out
            # again from its box, so it is remembered as erased.
            x1, y1, x2, y2 = found.box
            points = found.points or ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
            erased[sample.image.name] = [[list(p) for p in points]]
        return [a for a in sample.annotations if a is not found]

    return _apply(folder, frames, change, progress, erased)


def outline_at(sample: Sample, point: Sequence[float]) -> Annotation | None:
    """The smallest outline under ``point`` that a person can remove, if any."""
    under = [
        a
        for a in sample.annotations
        if a.kind == KIND_POLYGON and a.source != SOURCE_ELIMINATION and _inside(a.points, point)
    ]
    return min(under, key=_area) if under else None


def remove_outline(
    folder: Path,
    point: Sequence[float],
    label: str | None = None,
    frames: Sequence[str] | None = None,
    progress: Progress | None = None,
) -> int:
    """Take away the smallest outline under ``point`` (of ``label``, if given)."""

    def change(sample: Sample, image: np.ndarray) -> list[Annotation] | None:
        candidates = replace(
            sample,
            annotations=tuple(
                a for a in sample.annotations if label is None or a.label.lower() == label.lower()
            ),
        )
        found = outline_at(candidates, point)
        if found is None:
            return None
        return [a for a in sample.annotations if a is not found]

    return _apply(folder, frames, change, progress)


def can_undo(folder: Path) -> bool:
    return (Path(folder) / UNDO_FILE).is_file()


def undo(folder: Path) -> bool:
    """Put the labels back as they were before the last edit. False if there is none."""
    folder = Path(folder)
    if not can_undo(folder):
        return False
    shutil.move(folder / UNDO_FILE, folder / LABELS_FILE)
    if (folder / ELIMINATION_UNDO_FILE).is_file():
        shutil.move(folder / ELIMINATION_UNDO_FILE, folder / ELIMINATION_FILE)
    return True
