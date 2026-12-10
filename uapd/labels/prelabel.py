"""First labels for a folder of frames, from the current region model.

A new still has no labels. ``prelabel_folder`` runs a region model on every
frame of its folder and writes what it finds: outlines where the model gives
them, boxes otherwise, each marked ``source: "model:<hash>"``. A person then
corrects them in Relabel. Labels a person made (source "human...") are kept;
earlier model labels are replaced. With ``only``, just the frames named are
labelled again and the rest are left as they are: Relabel does this for the
frame shown when a threshold slider is moved.

The labels are guesses, so a folder that is not a draft already becomes one
(``uapd.labels.review``) and is left out of training until it is checked.

The model is passed in as a function from a frame to regions, so this module
does not depend on the detector. ``uapd prelabel`` supplies it.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from uapd.labels import KIND_BOX, KIND_POLYGON, Annotation, LabelError, Sample, load_folder
from uapd.labels.review import VERDICT_DRAFT, VERDICT_REJECT, read_review, write_review
from uapd.labels.store import LABELS_FILE, write_folder

UNDO_FILE = "labels.undo.json"  # the same file as uapd.labels.edit.UNDO_FILE
SOURCE_HUMAN = "human"
SOURCE_MODEL = "model"

Detect = Callable[[Any], Sequence[Any]]


def to_annotation(region: Any, source: str) -> Annotation:
    """A detector region (label, box, outline) as a label."""
    outline = tuple((float(x), float(y)) for x, y in getattr(region, "outline", ()) or ())
    box = tuple(float(v) for v in region.box)
    if len(outline) >= 3:
        return Annotation(region.label, box, KIND_POLYGON, outline, source=source)
    return Annotation(region.label, box, KIND_BOX, source=source)


def prelabel_folder(
    folder: str | Path,
    detect: Detect,
    source: str = SOURCE_MODEL,
    progress: Callable[[int, int], None] | None = None,
    only: Sequence[str] | None = None,
) -> dict[str, int]:
    """Label every frame of ``folder`` with ``detect``, or the frames named in ``only``
    (image file names). Returns label counts by class."""
    import cv2

    folder = Path(folder)
    labels = load_folder(folder)
    if labels.format != "labels-json":
        raise LabelError(f"{folder} has no {LABELS_FILE}; only folders of stills are prelabelled")
    if only is not None:
        missing = set(only) - {sample.image.name for sample in labels.samples}
        if missing:
            raise LabelError(f"{folder} has no frame {', '.join(sorted(missing))}")
    counts: dict[str, int] = {}
    out = []
    for number, sample in enumerate(labels.samples, start=1):
        if only is not None and sample.image.name not in only:
            out.append(sample)
            continue
        image = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
        if image is None:
            raise LabelError(f"could not read image {sample.image}")
        kept = [a for a in sample.annotations if a.source.startswith(SOURCE_HUMAN)]
        found = [to_annotation(region, source) for region in detect(image)]
        for annotation in found:
            counts[annotation.label] = counts.get(annotation.label, 0) + 1
        out.append(Sample(sample.image, (*kept, *found), sample.group))
        if progress is not None:
            progress(number, len(labels.samples))
    shutil.copyfile(folder / LABELS_FILE, folder / UNDO_FILE)
    write_folder(folder, out)
    review = read_review(folder)
    if review.verdict not in (VERDICT_DRAFT, VERDICT_REJECT):
        review.verdict = VERDICT_DRAFT
        write_review(folder, review)
    return counts
