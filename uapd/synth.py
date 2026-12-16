"""Synthetic objects: small moving lights planted into real footage.

They are the tripwire of the evaluation gate (``docs/V2_PLAN.md`` section 6): a
detector, a region model or a parameter profile that grows greedy and starts
rejecting the unknown must lose planted objects, and that is measurable because
where each one is on each frame is written down.

Three things are made here:

* ``plant_clip``: a video with objects planted in it and a truth file beside it,
  to run ``uapd eval`` on. ``score`` then says how many of the planted objects
  the report found, by size and brightness, and what stopped the ones it missed.
* ``plant_folder``: a copy of a folder of labelled frames with objects planted
  inside its space, labels unchanged. Trained on, it shows a region model small
  bright things that are still space, so that it does not learn to cut them out
  or call them lens flares. No label says "object": nothing is trained to find
  them. The copy is a draft until a person marks it ok.
* ``sky_mask`` / ``labelled_sky``: where an object may show. An object is drawn
  only on sky, so one that drifts behind the station is hidden by it, as a real
  one would be.

Keep clips made for scoring and folders made for training apart: different
source footage, different seeds. A set that was trained on proves nothing.

All positions are in pixels of the full frame, as the video holds it; ``score``
moves a report's boxes (cropped frame) into the same frame before comparing.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from uapd import __version__
from uapd.labels import IMAGE_SUFFIXES, KIND_POLYGON, LabelError, Sample, load_folder
from uapd.labels.review import VERDICT_DRAFT, Review, write_review
from uapd.labels.store import LABELS_FILE

SCHEMA_VERSION = 1
TRUTH_FILE = "synth.json"  # in a planted folder; beside a clip it is <clip>.truth.json
KINDS = ("dot", "oval", "streak")
# A pixel belongs to an object's box when the object raised it by at least this much.
VISIBLE_LEVELS = 8.0
# An object counts as on show on a frame when this share of its light was drawn on sky.
SHOWN_SHARE = 0.5
SKY_CLASSES = ("space",)
SIZE_EDGES = (5.0, 9.0)  # small < 5 px <= medium < 9 px <= large
PEAK_EDGES = (60.0, 130.0)  # faint < 60 <= medium < 130 <= bright


class SynthError(ValueError):
    """Planting or scoring that cannot be done; the message is for the person."""


@dataclass(frozen=True)
class SynthObject:
    """One planted object: where it starts, how it moves and what it looks like."""

    id: int
    kind: str  # "dot", "oval" or "streak"
    start_frame: int
    frames: int  # how many frames it lasts
    x: float  # centre on its first frame
    y: float
    vx: float  # pixels per frame
    vy: float
    size: float  # visible width in pixels, across its short side
    stretch: float  # long side over short side
    angle: float  # of the long side, degrees
    peak: float  # brightness added at the centre, 0 to 255
    flicker: float  # 0 = steady; 0.5 = dims to half
    flicker_period: float  # frames
    tint: tuple[float, float, float]  # blue, green, red, each about 1

    def centre(self, index: int) -> tuple[float, float]:
        t = index - self.start_frame
        return self.x + self.vx * t, self.y + self.vy * t

    def alive(self, index: int) -> bool:
        return self.start_frame <= index < self.start_frame + self.frames

    def brightness(self, index: int) -> float:
        if not self.flicker:
            return self.peak
        phase = 2 * math.pi * (index - self.start_frame) / max(self.flicker_period, 1.0)
        return self.peak * (1.0 - self.flicker * 0.5 * (1.0 - math.cos(phase)))


# --- where an object may show -------------------------------------------------------------


def sky_mask(frame: np.ndarray, dark: int = 40, margin: int = 6) -> np.ndarray:
    """Dark sky by brightness alone, for footage with no labels: large dark areas,
    drawn in from their edges by ``margin`` pixels. 1 where an object may show."""
    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 3)
    mask = (grey < dark).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    least = 0.02 * mask.size
    keep = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= least:
            keep[labels == label] = 1
    if margin > 0:
        keep = cv2.erode(keep, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return keep


def labelled_sky(sample: Sample, shape: tuple[int, int], margin: int = 4) -> np.ndarray:
    """The space a frame's labels give, less everything else they outline or box."""
    mask = np.zeros(shape, np.uint8)
    others = np.zeros(shape, np.uint8)
    for a in sample.annotations:
        target = mask if a.label in SKY_CLASSES else others
        if a.kind == KIND_POLYGON and len(a.points) >= 3:
            cv2.fillPoly(target, [np.round(np.array(a.points)).astype(np.int32)], 1)
        elif a.label not in SKY_CLASSES or not _has_outlines(sample, a.label):
            x1, y1, x2, y2 = (int(round(v)) for v in a.box)
            target[max(y1, 0) : y2, max(x1, 0) : x2] = 1
    mask[others > 0] = 0
    if margin > 0:
        mask = cv2.erode(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return mask


def _has_outlines(sample: Sample, label: str) -> bool:
    return any(a.label == label and a.kind == KIND_POLYGON for a in sample.annotations)


# --- drawing ------------------------------------------------------------------------------


def _glow(obj: SynthObject, index: int) -> tuple[np.ndarray, int, int]:
    """The light an object adds on one frame, and where its top-left corner goes."""
    cx, cy = obj.centre(index)
    short = max(obj.size / 3.0, 0.45)  # the visible width is about three sigma
    long = short * max(obj.stretch, 1.0)
    reach = int(math.ceil(3.0 * long)) + 2
    x0, y0 = int(math.floor(cx)) - reach, int(math.floor(cy)) - reach
    ys, xs = np.mgrid[0 : 2 * reach + 1, 0 : 2 * reach + 1].astype(np.float32)
    dx, dy = xs + x0 - cx, ys + y0 - cy
    turn = math.radians(obj.angle)
    along = dx * math.cos(turn) + dy * math.sin(turn)
    across = -dx * math.sin(turn) + dy * math.cos(turn)
    glow = np.exp(-0.5 * ((along / long) ** 2 + (across / short) ** 2))
    return glow * obj.brightness(index), x0, y0


def draw(
    frame: np.ndarray, obj: SynthObject, index: int, sky: np.ndarray | None = None
) -> dict[str, Any] | None:
    """Add ``obj`` to ``frame`` in place, on sky only when ``sky`` is given.

    Returns what was drawn: its box (x, y, w, h), centre, the most it raised a
    pixel and the share of its light that landed on sky; None when the object
    is not alive on this frame or nothing of it is in the picture.
    """
    if not obj.alive(index):
        return None
    glow, x0, y0 = _glow(obj, index)
    height, width = frame.shape[:2]
    left, top = max(x0, 0), max(y0, 0)
    right, bottom = min(x0 + glow.shape[1], width), min(y0 + glow.shape[0], height)
    if right <= left or bottom <= top:
        return None
    total = float(glow.sum())
    part = glow[top - y0 : bottom - y0, left - x0 : right - x0]
    if sky is not None:
        part = part * sky[top:bottom, left:right]
    area = frame[top:bottom, left:right].astype(np.float32)
    area += part[:, :, None] * np.asarray(obj.tint, np.float32)
    frame[top:bottom, left:right] = np.clip(area, 0, 255).astype(np.uint8)
    lit = np.argwhere(part >= VISIBLE_LEVELS)
    cx, cy = obj.centre(index)
    record: dict[str, Any] = {
        "id": obj.id,
        "centre": [round(cx, 2), round(cy, 2)],
        "peak": round(float(part.max()), 1),
        "shown": round(float(part.sum()) / total, 3) if total else 0.0,
        "box": None,
    }
    if len(lit):
        (y1, x1), (y2, x2) = lit.min(axis=0), lit.max(axis=0)
        record["box"] = [int(left + x1), int(top + y1), int(x2 - x1 + 1), int(y2 - y1 + 1)]
    return record


# --- choosing objects ---------------------------------------------------------------------


def make_objects(
    rng: np.random.Generator,
    count: int,
    total_frames: int,
    sky: np.ndarray,
    *,
    first_id: int = 1,
) -> list[SynthObject]:
    """``count`` objects with plausible size, brightness and path, each starting on
    ``sky`` (1 where an object may be). Sizes and brightnesses are spread so that
    some are at or under what a detector can see: the misses are the measurement.
    """
    places = np.argwhere(sky > 0)
    if not len(places):
        raise SynthError("there is no dark sky in this footage to plant an object in")
    objects = []
    for number in range(count):
        kind = str(rng.choice(KINDS, p=(0.6, 0.25, 0.15)))
        longest = max(min(total_frames, 240), 2)
        frames = int(rng.integers(min(45, longest - 1), longest)) if longest > 2 else longest
        start = int(rng.integers(0, max(total_frames - frames, 0) + 1))
        y, x = places[int(rng.integers(len(places)))]
        speed = 0.0 if rng.random() < 0.15 else float(rng.uniform(0.2, 4.0))
        heading = float(rng.uniform(0, 2 * math.pi))
        size = float(np.exp(rng.uniform(math.log(3.0), math.log(16.0))))
        stretch, angle = 1.0, 0.0
        if kind == "oval":
            stretch, angle = float(rng.uniform(1.4, 2.5)), float(rng.uniform(0, 180))
        elif kind == "streak":
            speed = max(speed, 1.5)
            stretch, angle = float(1.5 + speed), math.degrees(heading)
        objects.append(
            SynthObject(
                id=first_id + number,
                kind=kind,
                start_frame=start,
                frames=frames,
                x=float(x),
                y=float(y),
                vx=round(speed * math.cos(heading), 3),
                vy=round(speed * math.sin(heading), 3),
                size=round(size, 2),
                stretch=round(stretch, 2),
                angle=round(angle, 1),
                peak=round(float(rng.uniform(30, 230)), 1),
                flicker=round(float(rng.uniform(0.2, 0.7)), 2) if rng.random() < 0.25 else 0.0,
                flicker_period=round(float(rng.uniform(8, 40)), 1),
                tint=tuple(round(float(v), 3) for v in rng.uniform(0.85, 1.0, 3)),
            )
        )
    return objects


def objects_from_file(path: str | Path) -> list[SynthObject]:
    """Objects written out by hand: a JSON list, each entry the fields of a
    ``SynthObject``. ``id`` defaults to the place in the list, and a plain steady
    white dot is assumed for whatever of the look is left out.
    """
    with open(path, encoding="utf-8") as fh:
        entries = json.load(fh)
    if not isinstance(entries, list) or not entries:
        raise SynthError(f"{path} should be a list of objects")
    look = {
        "kind": "dot", "stretch": 1.0, "angle": 0.0, "flicker": 0.0,
        "flicker_period": 30.0, "tint": (1.0, 1.0, 1.0),
    }  # fmt: skip
    objects = []
    for number, entry in enumerate(entries, start=1):
        fields = {"id": number, **look, **entry}
        fields["tint"] = tuple(float(v) for v in fields["tint"])
        try:
            obj = SynthObject(**fields)
        except TypeError as exc:
            raise SynthError(f"{path}, object {number}: {exc}") from None
        if obj.kind not in KINDS:
            raise SynthError(f"{path}, object {number}: kind should be one of {KINDS}")
        objects.append(obj)
    return objects


def _plant_frame(
    frame: np.ndarray, objects: list[SynthObject], index: int, sky: np.ndarray
) -> list[dict[str, Any]]:
    records = []
    for obj in objects:
        record = draw(frame, obj, index, sky)
        if record is not None:
            records.append(record)
    return records


def _truth(
    source: Path, seed: int, objects: list[SynthObject], frames: dict[str, Any], **more: Any
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "source": str(source),
        "seed": seed,
        "coordinates": "full frame",
        "uapd_version": __version__,
        "commit": _git_commit(),
        **more,
        "objects": [asdict(obj) for obj in objects],
        "frames": frames,
    }


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
        fh.write("\n")


# --- a clip to test against ---------------------------------------------------------------


def plant_clip(
    source: str | Path,
    out: str | Path,
    *,
    count: int = 12,
    seed: int = 1,
    max_frames: int | None = None,
    first_frame: int = 0,
    crop: tuple[int, int] = (0, 0),
    objects: list[SynthObject] | None = None,
    progress: Callable[[int, int], None] | None = None,
    searched: Callable[[np.ndarray, int], np.ndarray] | None = None,
    searched_by: Any = None,
) -> dict[str, Any]:
    """Write ``out`` (a video) as ``source`` with ``count`` objects planted, and
    ``<out>.truth.json`` beside it. Returns a summary.

    ``objects`` plants exactly those (see ``objects_from_file``) in place of
    ``count`` chosen by ``seed``; their places are in full-frame pixels.

    ``crop`` is the width of the black bars left and right of the picture, which
    the detector cuts off: nothing is planted there. ``first_frame`` starts the
    clip that far into ``source``, so one recording can give several clips.

    ``searched`` narrows the sky to where a detector looks: given a full frame
    and its index in the clip it returns a mask of the frame, non-zero where the
    detector searches. Dark sky by brightness alone takes in the night side of
    the Earth and an unlit station, which a region model calls Earth and
    station; objects planted there are never searched for, and a score counts
    them as missed. ``searched_by`` says what made the mask and goes into the
    truth file.
    """
    source, out = Path(source), Path(out)
    if shutil.which("ffmpeg") is None:
        raise SynthError("ffmpeg is needed to write the clip")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SynthError(f"could not open video: {source}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - max(first_frame, 0)
        if max_frames is not None:
            total = min(total, max_frames)
        if total < 2:
            raise SynthError(f"{source} has too few frames")
        # Objects start on the sky of a frame from the middle of the clip; each
        # frame's own sky then decides what of them shows.
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame + total // 2)
        ok, middle = cap.read()
        if not ok:
            raise SynthError(f"could not read the middle of {source}")
        rng = np.random.default_rng(seed)

        def sky(frame: np.ndarray, index: int) -> np.ndarray:
            mask = sky_mask(frame)
            mask[:, : crop[0]] = 0
            mask[:, width - crop[1] :] = 0
            if searched is not None:
                inside = (searched(frame, index) > 0).astype(np.uint8)
                # Drawn in from its edge, as the dark sky is.
                mask *= cv2.erode(inside, np.ones((13, 13), np.uint8))
            return mask

        if objects is None:
            objects = make_objects(rng, count, total, sky(middle, total // 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

        out.parent.mkdir(parents=True, exist_ok=True)
        writer = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps:.5f}", "-i", "-",
                "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )  # fmt: skip
        frames: dict[str, Any] = {}
        done = 0
        try:
            for index in range(total):
                ok, frame = cap.read()
                if not ok:
                    break
                records = _plant_frame(frame, objects, index, sky(frame, index))
                if records:
                    frames[str(index)] = records
                writer.stdin.write(frame.tobytes())
                done += 1
                if progress is not None:
                    progress(done, total)
        finally:
            writer.stdin.close()
            code = writer.wait()
        if code != 0:
            raise SynthError(f"ffmpeg could not write {out} (exit code {code})")
    finally:
        cap.release()
    truth_path = out.with_name(out.name + ".truth.json")
    _write_json(
        truth_path,
        _truth(
            source,
            seed,
            objects,
            frames,
            clip=out.name,
            fps=fps,
            frame_count=done,
            first_frame=first_frame,
            crop=list(crop),
            **({"sky_searched_by": searched_by} if searched is not None else {}),
        ),
    )
    return {"clip": str(out), "truth": str(truth_path), "frames": done, "objects": len(objects)}


# --- a folder to train on -----------------------------------------------------------------


def plant_folder(
    folder: str | Path,
    out: str | Path,
    *,
    count: int = 6,
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Copy a folder of labelled frames to ``out`` with objects planted in its
    space. The labels are copied as they are; the copy is a draft."""
    folder, out = Path(folder), Path(out)
    if not (folder / LABELS_FILE).is_file():
        raise SynthError(f"{folder} has no {LABELS_FILE}; plant into a folder of labelled frames")
    if out.exists() and any(out.iterdir()):
        raise SynthError(f"{out} is not empty")
    try:
        labels = load_folder(folder)
    except LabelError as exc:
        raise SynthError(str(exc)) from None
    samples = [s for s in labels.samples if s.image.suffix.lower() in IMAGE_SUFFIXES]
    if len(samples) < 2:
        raise SynthError(f"{folder} has too few labelled frames")
    middle = cv2.imread(str(samples[len(samples) // 2].image), cv2.IMREAD_COLOR)
    if middle is None:
        raise SynthError(f"could not read {samples[len(samples) // 2].image}")
    rng = np.random.default_rng(seed)
    start_sky = labelled_sky(samples[len(samples) // 2], middle.shape[:2])
    objects = make_objects(rng, count, len(samples), start_sky)

    out.mkdir(parents=True, exist_ok=True)
    frames: dict[str, Any] = {}
    for index, sample in enumerate(samples):
        frame = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
        if frame is None:
            raise SynthError(f"could not read {sample.image}")
        records = _plant_frame(frame, objects, index, labelled_sky(sample, frame.shape[:2]))
        if records:
            frames[sample.image.name] = records
        if not cv2.imwrite(str(out / sample.image.name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise SynthError(f"could not write {out / sample.image.name}")
        if progress is not None:
            progress(index + 1, len(samples))
    shutil.copyfile(folder / LABELS_FILE, out / LABELS_FILE)
    _write_json(out / TRUTH_FILE, _truth(folder, seed, objects, frames, frame_count=len(samples)))
    write_review(
        out,
        Review(
            verdict=VERDICT_DRAFT,
            note=f"Synthetic objects planted in the space of {folder}; labels copied unchanged.",
        ),
    )
    return {"folder": str(out), "frames": len(samples), "objects": len(objects)}


# --- scoring a report against the truth ---------------------------------------------------


def _bucket(value: float, edges: tuple[float, float], names: tuple[str, str, str]) -> str:
    return names[0] if value < edges[0] else names[1] if value < edges[1] else names[2]


def _near(box: list[float], truth_box: list[int], reach: float) -> bool:
    """Whether a found box's centre is within ``reach`` pixels of a planted box."""
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    x, y, w, h = truth_box
    return x - reach <= cx <= x + w + reach and y - reach <= cy <= y + h + reach


def score(report: dict[str, Any], truth: dict[str, Any], reach: float = 6.0) -> dict[str, Any]:
    """How many planted objects a ``uapd eval`` report found.

    An object is on show on a frame when most of its light was drawn and it is
    inside the part of the frame the pipeline searched (after its crop). It is
    found on that frame when a detection is on it, and found at all when that
    happened on any frame. With a report made with ``--frames all``
    the misses are told apart by what stopped them.
    """
    config = (report.get("pipeline") or {}).get("config") or {}
    crop = config.get("frame") or {}
    left = int(crop.get("crop_left", 0)) if report["pipeline"].get("name") != "legacy-v1" else 0
    right = int(crop.get("crop_right", 0)) if left else 0
    width = int((report.get("source") or {}).get("width") or 0)
    has_candidates = report.get("frame_mode") in ("candidates", "all")
    by_frame = {int(f["index"]): f for f in report.get("frames", [])}
    processed = int(report["summary"]["frames"])

    def full(box: list[float]) -> list[float]:
        return [box[0] + left, box[1], box[2], box[3]]

    specs = {int(o["id"]): o for o in truth["objects"]}
    tally: dict[int, dict[str, Any]] = {
        oid: {"shown": 0, "found": 0, "first_shown": None, "first_found": None, "why": Counter()}
        for oid in specs
    }
    for key, records in truth["frames"].items():
        index = int(key)
        if index >= processed:
            continue
        frame = by_frame.get(index, {})
        found = [full(d["box"]) for d in frame.get("detections", [])]
        waiting = [full(d["box"]) for d in frame.get("pending", [])]
        rejected = [
            (full(r["box"]), r.get("gates") or ["unknown"]) for r in frame.get("rejected", [])
        ]
        for record in records:
            box = record.get("box")
            if box is None or record["shown"] < SHOWN_SHARE:
                continue
            cx = record["centre"][0]
            if cx < left or (width and cx >= width - right):
                continue  # outside what the pipeline looks at
            entry = tally[int(record["id"])]
            entry["shown"] += 1
            if entry["first_shown"] is None:
                entry["first_shown"] = index
            if any(_near(b, box, reach) for b in found):
                entry["found"] += 1
                if entry["first_found"] is None:
                    entry["first_found"] = index
            elif any(_near(b, box, reach) for b in waiting):
                entry["why"]["track not confirmed yet"] += 1
            else:
                gates = [g[0] for b, g in rejected if _near(b, box, reach)]
                if gates:
                    entry["why"][f"rejected: {gates[0]}"] += 1
                elif frame.get("state") not in (None, "ok", "searched"):
                    entry["why"][f"frame not searched: {frame.get('state')}"] += 1
                else:
                    entry["why"]["no candidate" if has_candidates else "not detected"] += 1

    # What was detected that is not a planted object: the cost side of any setting
    # that finds more of them. A track that was on a planted object at any time is
    # that object's, wherever else it was drawn.
    planted_tracks: set[int] = set()
    elsewhere: list[tuple[int | None, int]] = []
    for index, frame in by_frame.items():
        boxes = [r["box"] for r in truth["frames"].get(str(index), []) if r.get("box")]
        for detection in frame.get("detections", []):
            if any(_near(full(detection["box"]), box, 2 * reach) for box in boxes):
                if detection.get("track") is not None:
                    planted_tracks.add(detection["track"])
            else:
                elsewhere.append((detection.get("track"), index))
    other = [(track, index) for track, index in elsewhere if track not in planted_tracks]

    objects = []
    groups: dict[str, Counter] = {"size": Counter(), "brightness": Counter(), "kind": Counter()}
    found_groups: dict[str, Counter] = {k: Counter() for k in groups}
    misses: Counter[str] = Counter()
    for oid, entry in sorted(tally.items()):
        spec = specs[oid]
        if not entry["shown"]:
            continue
        hit = entry["found"] > 0
        keys = {
            "size": _bucket(spec["size"], SIZE_EDGES, ("small", "medium", "large")),
            "brightness": _bucket(spec["peak"], PEAK_EDGES, ("faint", "medium", "bright")),
            "kind": spec["kind"],
        }
        for group, key in keys.items():
            groups[group][key] += 1
            found_groups[group][key] += int(hit)
        misses.update(entry["why"])
        objects.append(
            {
                "id": oid,
                "kind": spec["kind"],
                "size": spec["size"],
                "peak": spec["peak"],
                "frames_shown": entry["shown"],
                "frames_found": entry["found"],
                "found": hit,
                "delay_frames": (entry["first_found"] - entry["first_shown"]) if hit else None,
                "missed_because": dict(entry["why"].most_common()),
            }
        )
    shown = sum(o["frames_shown"] for o in objects)
    found = sum(o["frames_found"] for o in objects)
    return {
        "schema_version": SCHEMA_VERSION,
        "objects": len(objects),
        "objects_found": sum(o["found"] for o in objects),
        "object_recall": round(sum(o["found"] for o in objects) / len(objects), 3)
        if objects
        else None,
        "frames_shown": shown,
        "frames_found": found,
        "frame_recall": round(found / shown, 3) if shown else None,
        "recall_by": {
            group: {
                key: f"{found_groups[group][key]} of {groups[group][key]}"
                for key in sorted(groups[group])
            }
            for group in groups
        },
        "missed_frames_because": dict(misses.most_common()),
        # Detections that are on no planted object, and how many tracks they make.
        "other_detections": len(other),
        "other_tracks": len({track for track, _ in other if track is not None}),
        "per_object": objects,
        "report": {
            "pipeline": report["pipeline"].get("name"),
            "config_fingerprint": report["pipeline"].get("config_fingerprint"),
            "commit": (report.get("run") or {}).get("commit"),
        },
        "truth": {"source": truth.get("source"), "seed": truth.get("seed")},
    }
