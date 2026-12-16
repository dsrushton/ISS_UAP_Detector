"""Stills: frames taken out of collected chunks, to be labelled.

``uapd collect`` leaves chunks of the feed in ``<root>/chunks/<date>/``. A person
looks through a chunk, stops on a frame worth labelling, and ``export_still``
writes that frame and its neighbours within about half a second to a new label
folder below ``<root>/frames/``:

    data/collected/frames/20261207-141500_f0150/
        20261207-141500_f0136.jpg ... 20261207-141500_f0164.jpg
        labels.json     every frame listed, no labels yet
        review.json     verdict "draft": left out of training until marked ok
        still.json      which chunk and frame, the crop, versions

The neighbours are why one still is a folder: over half a second the scene
barely moves, so the labels put on the still are put on every frame of its
folder by the same edit (``uapd.labels.edit``, "every frame of this folder"),
and one labelled still becomes a dozen and more training frames.

Frames are cropped as the detector crops them, so a model trained on them sees
what it will see when it runs.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from uapd import __version__
from uapd.labels import LabelError, Sample
from uapd.labels.review import VERDICT_DRAFT, Review, read_review, write_review
from uapd.labels.store import LABELS_FILE, write_folder

CHUNKS_FOLDER = "chunks"  # the same name as uapd.runtime.collect.CHUNKS_FOLDER
FRAMES_FOLDER = "frames"
STILL_FILE = "still.json"
SCHEMA_VERSION = 1
CLIP_SUFFIXES = (".mp4", ".mkv", ".avi", ".ts")
JPEG_QUALITY = 95


@dataclass
class Chunk:
    clip: Path
    # The collector's data file, read; empty when there is none.
    data: dict[str, Any] = field(default_factory=dict)
    # Label folders already made from this chunk.
    stills: list[Path] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.clip.stem

    def describe(self) -> str:
        if not self.data:
            return "no data file"
        started = str(self.data.get("started", "?")).replace("T", " ")[:19]
        return (
            f"{started} UTC, {self.data.get('frames', '?')} frames at "
            f"{self.data.get('fps', '?')} fps, {self.data.get('width', '?')}x"
            f"{self.data.get('height', '?')}"
        )


def frames_root(root: str | Path) -> Path:
    return Path(root) / FRAMES_FOLDER


def list_chunks(root: str | Path) -> list[Chunk]:
    """The chunks below ``root`` (in ``chunks/`` or directly in it), oldest first."""
    root = Path(root)
    base = root / CHUNKS_FOLDER if (root / CHUNKS_FOLDER).is_dir() else root
    if not base.is_dir():
        return []
    stills: dict[str, list[Path]] = {}
    frames = frames_root(root)
    if frames.is_dir():
        for folder in sorted(d for d in frames.iterdir() if d.is_dir()):
            stills.setdefault(folder.name.rsplit("_f", 1)[0], []).append(folder)
    out = []
    for clip in sorted(p for p in base.rglob("*") if p.suffix.lower() in CLIP_SUFFIXES):
        data: dict[str, Any] = {}
        try:
            with open(clip.with_suffix(".json"), encoding="utf-8") as fh:
                loaded = json.load(fh)
            data = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            pass
        out.append(Chunk(clip, data, stills.get(clip.stem, [])))
    return out


def still_folder(root: str | Path, clip: str | Path, frame: int) -> Path:
    """Where the still at ``frame`` of ``clip`` is, or would be, exported to."""
    return frames_root(root) / f"{Path(clip).stem}_f{frame:04d}"


def _commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def spread_indices(frame: int, total: int, fps: float, seconds: float, step: int) -> list[int]:
    """The frames exported for a still at ``frame``: it and every ``step``-th
    frame within ``seconds / 2`` on each side, inside the clip."""
    step = max(int(step), 1)
    reach = int(round(max(seconds, 0.0) * fps / 2)) // step
    wanted = (frame + k * step for k in range(-reach, reach + 1))
    return [i for i in wanted if 0 <= i < total]


def export_still(
    clip: str | Path,
    frame: int,
    root: str | Path,
    spread_seconds: float = 0.5,
    step: int = 2,
    crop: tuple[int, int] = (0, 0),
) -> tuple[Path, int]:
    """Write frame ``frame`` of ``clip`` and its neighbours as a draft label folder.

    ``step`` is 2 because the feed sends every camera frame twice. ``crop`` is
    (left, right) pixels to take off, as the detector does. Returns the folder
    and the position of the still among its frames. A still exported before is
    returned as it is, labels and all.
    """
    import cv2

    clip = Path(clip)
    folder = still_folder(root, clip, frame)
    still_name = f"{clip.stem}_f{frame:04d}.jpg"
    if (folder / LABELS_FILE).is_file():
        names = sorted(p.name for p in folder.glob("*.jpg"))
        return folder, names.index(still_name) if still_name in names else 0

    video = cv2.VideoCapture(str(clip))
    try:
        if not video.isOpened():
            raise LabelError(f"could not open {clip}")
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(video.get(cv2.CAP_PROP_FPS)) or 30.0
        if not 0 <= frame < total:
            raise LabelError(f"{clip.name} has no frame {frame} (it has {total})")
        indices = spread_indices(frame, total, fps, spread_seconds, step)
        # Read from the start instead of seeking: seeking in a copied stream can
        # land a frame or two off, and a chunk is only a few seconds long.
        wanted, images, size = set(indices), {}, None
        for index in range(max(indices) + 1):
            ok, image = video.read()
            if not ok:
                break
            if index in wanted:
                size = (image.shape[1], image.shape[0])
                left, right = crop
                if left + right < image.shape[1]:
                    image = image[:, left : image.shape[1] - right]
                images[index] = image
    finally:
        video.release()
    if frame not in images:
        raise LabelError(f"could not read frame {frame} of {clip.name}")

    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    for index in sorted(images):
        path = folder / f"{clip.stem}_f{index:04d}.jpg"
        if not cv2.imwrite(str(path), images[index], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise LabelError(f"could not write {path}")
        samples.append(Sample(path, (), group=str(folder)))
    record = {
        "schema_version": SCHEMA_VERSION,
        "clip": str(clip),
        "frame": frame,
        "frames": sorted(images),
        "fps": round(fps, 3),
        "spread_seconds": spread_seconds,
        "step": step,
        "source_size": list(size),
        "crop_left": crop[0],
        "crop_right": crop[1],
        "size": [images[frame].shape[1], images[frame].shape[0]],
        "jpeg_quality": JPEG_QUALITY,
        "uapd_version": __version__,
        "commit": _commit(),
    }
    try:
        with open(clip.with_suffix(".json"), encoding="utf-8") as fh:
            record["chunk"] = json.load(fh)
    except (OSError, ValueError):
        pass
    with open(folder / STILL_FILE, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    write_folder(folder, samples)
    if read_review(folder).verdict is None:
        write_review(folder, Review(VERDICT_DRAFT, note="new still: labels not finished"))
    return folder, sorted(images).index(frame)
