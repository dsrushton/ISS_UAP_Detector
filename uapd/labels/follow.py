"""Label the rest of a chunk from its still.

A folder of stills (``uapd.labels.stills``) holds one labelled frame of a chunk
and its neighbours within half a second. ``extend_still`` adds the other frames
of the chunk to the folder and gives each the still's labels, moved to where the
picture has moved to.

The camera is fixed to the station, so most chunks do not move at all and the
labels are simply repeated. When the camera pans or zooms the whole picture
shifts together, so the shift is measured on the station (corners inside the
still's ``iss`` and ``panel`` labels, followed frame to frame) and the labels
are moved by it. Earth is not measured: its surface slides past while its
outline stays where it is.

``carry_forward`` does the same inside any outlined folder: the outlines of one
frame are put on every frame after it, which is how one corrected frame corrects
the rest of its clip (the "Extend to following frames" button in Relabel).

A frame is left out, with the reason recorded in ``still.json``, when the
station cannot be followed into it or the picture has moved too far for the
still's labels to describe it. Nobody has looked at the labels this writes, so
the folder becomes a draft again and is left out of training until marked ok.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from uapd import __version__
from uapd.labels import (
    KIND_BOX,
    KIND_MASK,
    KIND_POLYGON,
    Annotation,
    LabelError,
    Sample,
    load_folder,
)
from uapd.labels.review import VERDICT_DRAFT, Review, read_review, write_review
from uapd.labels.stills import JPEG_QUALITY, STILL_FILE, _commit
from uapd.labels.store import LABELS_FILE, write_folder

SOURCE_FOLLOWED = "followed"
# Labels whose corners show how the picture has moved.
STATION_LABELS = ("iss", "panel")
# A label point this close to the edge of the still stays on that edge.
EDGE_PX = 2.0
# Fewer corners than this cannot be trusted to give the movement.
MIN_CORNERS = 12
# A frame is used when at least this share of the followed corners agree on one movement.
MIN_AGREEMENT = 0.6
# The furthest the picture may have moved: shift as a share of the frame's width,
# zoom as a ratio, turn in degrees.
MAX_SHIFT = 0.2
MAX_ZOOM = 1.2
MAX_TURN = 8.0
# With no station to follow the labels are repeated unchanged, but only while the
# picture differs from the still by no more than this (mean grey level, 0 to 255,
# on a 160 x 120 copy).
MAX_DIFFERENCE_UNFOLLOWED = 4.0

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def station_mask(annotations: tuple[Annotation, ...], width: int, height: int) -> np.ndarray:
    """Where the still's station labels are, as a 0/255 image."""
    import cv2

    mask = np.zeros((height, width), np.uint8)
    for a in annotations:
        if a.label.lower() not in STATION_LABELS:
            continue
        if len(a.points) >= 3:
            cv2.fillPoly(mask, [np.array(a.points, np.float64).round().astype(np.int32)], 255)
        elif a.kind == KIND_BOX:
            x1, y1, x2, y2 = (int(round(v)) for v in a.box)
            mask[max(y1, 0) : y2, max(x1, 0) : x2] = 255
    return mask


def describe_motion(matrix: np.ndarray) -> dict[str, float]:
    """A 2x3 movement (shift, zoom, turn) as numbers a person can read."""
    a, b = float(matrix[0, 0]), float(matrix[1, 0])
    return {
        "zoom": round(math.hypot(a, b), 5),
        "turn_degrees": round(math.degrees(math.atan2(b, a)), 4),
        "shift_x": round(float(matrix[0, 2]), 2),
        "shift_y": round(float(matrix[1, 2]), 2),
    }


def motion_problem(matrix: np.ndarray, width: int, height: int) -> str | None:
    """Why this movement is too large for the still's labels, or None."""
    m = describe_motion(matrix)
    # How far the middle of the picture has gone, which a zoom about a corner also moves.
    cx, cy = width / 2, height / 2
    moved = matrix @ np.array([cx, cy, 1.0])
    shift = math.hypot(moved[0] - cx, moved[1] - cy)
    if shift > MAX_SHIFT * width:
        return f"the picture has shifted {shift:.0f} px"
    if not 1 / MAX_ZOOM <= m["zoom"] <= MAX_ZOOM:
        return f"the picture has zoomed by {m['zoom']:.2f}"
    if abs(m["turn_degrees"]) > MAX_TURN:
        return f"the picture has turned {m['turn_degrees']:.1f} degrees"
    return None


def move_annotation(
    annotation: Annotation, matrix: np.ndarray, width: int, height: int, source: str
) -> Annotation | None:
    """``annotation`` where ``matrix`` puts it, kept inside the frame.

    Points on the edge of the still stay on that edge: a label that ran to the
    edge of the picture still does when the picture has shifted. None when
    nothing of it is left in the frame, or it is a mask image, which is not moved.
    """
    import cv2

    if annotation.kind == KIND_MASK:
        return None
    outline = len(annotation.points) >= 3
    if outline:
        points = np.array(annotation.points, np.float64)
    else:
        x1, y1, x2, y2 = annotation.box
        points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
    moved = points @ matrix[:, :2].T + matrix[:, 2]
    for axis, size in ((0, width), (1, height)):
        moved[points[:, axis] <= EDGE_PX, axis] = 0.0
        moved[points[:, axis] >= size - EDGE_PX, axis] = float(size)
        moved[:, axis] = moved[:, axis].clip(0.0, float(size))
    if cv2.contourArea(moved.astype(np.float32)) < 4.0:
        return None
    moved = moved.round(1)
    box = (
        float(moved[:, 0].min()),
        float(moved[:, 1].min()),
        float(moved[:, 0].max()),
        float(moved[:, 1].max()),
    )
    return Annotation(
        label=annotation.label,
        box=box,
        kind=annotation.kind,
        points=tuple((float(x), float(y)) for x, y in moved) if outline else (),
        source=source,
    )


def _small(gray: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)


def follow(grays: dict[int, np.ndarray], still: int, mask: np.ndarray) -> dict[int, dict[str, Any]]:
    """How the picture of each frame in ``grays`` has moved since frame ``still``.

    Returns, per frame other than the still, ``matrix`` (2x3, still to frame) or
    None, ``method`` ("followed" or "repeated"), ``corners``, ``agreeing``,
    ``difference`` and, when the frame cannot be labelled, ``problem``.
    """
    import cv2

    reference = grays[still]
    height, width = reference.shape
    found = cv2.goodFeaturesToTrack(
        reference, maxCorners=400, qualityLevel=0.01, minDistance=7, mask=mask
    )
    start = found.reshape(-1, 2).astype(np.float32) if found is not None else np.zeros((0, 2))
    small = _small(reference)
    out: dict[int, dict[str, Any]] = {}
    for direction in (1, -1):
        order = sorted(
            (i for i in grays if (i - still) * direction > 0), key=lambda i: abs(i - still)
        )
        origin, now, previous = start.copy(), start.copy(), reference
        for index in order:
            gray = grays[index]
            entry: dict[str, Any] = {
                "matrix": None,
                "difference": round(float(np.abs(_small(gray) - small).mean()), 3),
            }
            out[index] = entry
            if len(start) < MIN_CORNERS:
                # Nothing of the station to follow: the labels can only be repeated.
                entry.update(method="repeated", corners=len(start), agreeing=0)
                if entry["difference"] > MAX_DIFFERENCE_UNFOLLOWED:
                    entry["problem"] = (
                        "no station to follow and the picture has changed "
                        f"({entry['difference']:.1f} grey levels)"
                    )
                else:
                    entry["matrix"] = IDENTITY.copy()
                continue
            if len(now):
                after, status, _ = cv2.calcOpticalFlowPyrLK(
                    previous, gray, now.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3
                )
                kept = status.reshape(-1) == 1
                origin, now = origin[kept], after.reshape(-1, 2)[kept]
            previous = gray
            entry.update(method="followed", corners=len(now), agreeing=0)
            if len(now) < MIN_CORNERS:
                entry["problem"] = f"only {len(now)} station corners could be followed"
                continue
            matrix, agreeing = cv2.estimateAffinePartial2D(
                origin, now, method=cv2.RANSAC, ransacReprojThreshold=2.0
            )
            count = int(agreeing.sum()) if agreeing is not None else 0
            entry["agreeing"] = count
            if matrix is None or count < max(MIN_CORNERS, MIN_AGREEMENT * len(now)):
                entry["problem"] = (
                    f"the station corners do not agree on one movement ({count} of {len(now)})"
                )
                continue
            problem = motion_problem(matrix, width, height)
            if problem:
                entry["problem"] = problem
                continue
            entry["matrix"] = matrix
    return out


def extend_still(folder: str | Path, step: int | None = None) -> dict[str, Any]:
    """Add the rest of the chunk to a folder of stills, labelled from its still.

    Frames already in the folder keep their labels. Returns a summary: frames
    added, frames left out and why. Raises LabelError when the folder is not a
    folder of stills or its chunk is gone.
    """
    import cv2

    folder = Path(folder)
    try:
        with open(folder / STILL_FILE, encoding="utf-8") as fh:
            record = json.load(fh)
        clip, still = Path(record["clip"]), int(record["frame"])
        left, right = int(record.get("crop_left", 0)), int(record.get("crop_right", 0))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LabelError(f"{folder} is not a folder of stills: {exc!r}") from exc
    step = max(int(step or record.get("step", 2)), 1)
    still_name = f"{clip.stem}_f{still:04d}.jpg"
    labels = load_folder(folder)
    by_name = {s.image.name: s for s in labels.samples}
    if still_name not in by_name:
        raise LabelError(f"{folder} has no labels for its still {still_name}")
    template = by_name[still_name].annotations

    video = cv2.VideoCapture(str(clip))
    frames: dict[int, np.ndarray] = {}
    try:
        if not video.isOpened():
            raise LabelError(f"could not open the chunk {clip}")
        index = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            # Every step-th frame counted from the still, as the still's neighbours were.
            if (index - still) % step == 0:
                if left + right < image.shape[1]:
                    image = image[:, left : image.shape[1] - right]
                frames[index] = image
            index += 1
    finally:
        video.release()
    if still not in frames:
        raise LabelError(f"could not read frame {still} of {clip.name}")

    grays = {i: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for i, image in frames.items()}
    height, width = grays[still].shape
    moves = follow(grays, still, station_mask(template, width, height))

    source = f"{SOURCE_FOLLOWED}:{still_name}"
    samples = dict(by_name)
    added, left_out, motions = [], [], {}
    for index in sorted(moves):
        name = f"{clip.stem}_f{index:04d}.jpg"
        move = moves[index]
        if name in by_name:
            continue
        if move["matrix"] is None:
            left_out.append({"frame": index, "reason": move["problem"]})
            continue
        moved = [move_annotation(a, move["matrix"], width, height, source) for a in template]
        path = folder / name
        if not cv2.imwrite(str(path), frames[index], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise LabelError(f"could not write {path}")
        samples[name] = Sample(path, tuple(a for a in moved if a is not None), group=str(folder))
        added.append(index)
        motions[str(index)] = {
            "method": move["method"],
            "corners": move["corners"],
            "agreeing": move["agreeing"],
            "difference": move["difference"],
            **describe_motion(move["matrix"]),
        }

    summary = {
        "frames_before": len(by_name),
        "frames_added": len(added),
        "frames_left_out": len(left_out),
        "left_out": left_out,
    }
    if not added:
        return summary
    write_folder(folder, [samples[name] for name in sorted(samples)])
    record["frames"] = sorted({*record.get("frames", []), *added})
    record["extended"] = {
        "step": step,
        "limits": {
            "min_corners": MIN_CORNERS,
            "min_agreement": MIN_AGREEMENT,
            "max_shift": MAX_SHIFT,
            "max_zoom": MAX_ZOOM,
            "max_turn_degrees": MAX_TURN,
            "max_difference_unfollowed": MAX_DIFFERENCE_UNFOLLOWED,
        },
        "frames": motions,
        "left_out": left_out,
        "uapd_version": __version__,
        "commit": _commit(),
    }
    with open(folder / STILL_FILE, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    review = read_review(folder)
    write_review(
        folder,
        Review(
            VERDICT_DRAFT,
            review.bad_frames,
            f"{len(added)} frames of the chunk labelled from the still; not checked yet",
        ),
    )
    return summary


def carry_forward(folder: str | Path, frame: str, progress: Any = None) -> dict[str, Any]:
    """Put the outlines of ``frame`` on every frame after it in ``folder``.

    Each later frame loses its own outlines and gets those of ``frame``, moved to
    follow the station. Its boxes stay as they are: lens flares and the like are
    drawn frame by frame. A frame the station cannot be followed into keeps the
    labels it had. The labels as they were can be brought back once
    (``uapd.labels.edit.undo``). Returns ``changed``, ``kept`` and ``reasons``.
    """
    import cv2

    from uapd.labels.automask import SOURCE_ELIMINATION, read_elimination, removed_pieces
    from uapd.labels.edit import keep_undo

    folder = Path(folder)
    labels = load_folder(folder)
    if labels.format != "labels-json":
        raise LabelError(f"{folder} has no {LABELS_FILE}; only outlined folders can be edited")
    names = [s.image.name for s in labels.samples]
    if frame not in names:
        raise LabelError(f"{folder} has no labels for {frame}")
    first = names.index(frame)
    later = labels.samples[first:]
    template = tuple(a for a in later[0].annotations if len(a.points) >= 3)
    summary: dict[str, Any] = {"changed": 0, "kept": 0, "reasons": {}}
    if len(later) < 2 or not template:
        return summary

    grays: dict[int, np.ndarray] = {}
    for number, sample in enumerate(later):
        gray = cv2.imread(str(sample.image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise LabelError(f"could not read image {sample.image}")
        if number and gray.shape != grays[0].shape:
            raise LabelError(f"{sample.image.name} is not the size of {frame}")
        grays[number] = gray
        if progress is not None:
            progress(number + 1, len(later))
    height, width = grays[0].shape
    moves = follow(grays, 0, station_mask(template, width, height))

    source = f"{SOURCE_FOLLOWED}:{frame}"
    stored = read_elimination(folder)
    erased = removed_pieces(stored, frame)
    stored_changed = False
    result: dict[str, Sample] = {}
    for number, sample in enumerate(later[1:], start=1):
        move = moves[number]
        if move["matrix"] is None:
            summary["kept"] += 1
            reason = move["problem"].split(" (")[0]
            summary["reasons"][reason] = summary["reasons"].get(reason, 0) + 1
            continue
        moved = [
            move_annotation(
                a,
                move["matrix"],
                width,
                height,
                # A piece found by elimination stays one, so it is still erased, not
                # just deleted, when a person right-clicks it.
                a.source if a.source == SOURCE_ELIMINATION else source,
            )
            for a in template
        ]
        if stored is not None:
            # Pieces erased on the frame stay erased on the frames it is carried to.
            pieces = [
                move_annotation(
                    Annotation("", (0.0, 0.0, 0.0, 0.0), KIND_POLYGON, tuple(map(tuple, points))),
                    move["matrix"],
                    width,
                    height,
                    source,
                )
                for points in erased
            ]
            kept = [[list(p) for p in piece.points] for piece in pieces if piece is not None]
            if kept or sample.image.name in stored.get("removed", {}):
                stored.setdefault("removed", {})[sample.image.name] = kept
                stored_changed = True
        own_boxes = [a for a in sample.annotations if len(a.points) < 3]
        result[sample.image.name] = Sample(
            sample.image, (*(a for a in moved if a is not None), *own_boxes), sample.group
        )
    summary["changed"] = len(result)
    if result:
        keep_undo(folder, stored if stored_changed else None)
        write_folder(folder, [result.get(s.image.name, s) for s in labels.samples])
    return summary
