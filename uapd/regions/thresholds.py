"""Score thresholds of a region model: one per class, changeable while it runs.

Every region model keeps a table ``{class: threshold}`` and applies it to the
raw predictions of a frame. The table starts from the model's defaults:

* a Faster R-CNN: ``RegionConfig.thresholds`` (0.5 for a class not listed there);
* a YOLO model: ``confidence`` in its manifest's ``model_args`` for every class,
  with ``class_confidence`` there for single classes.

A file beside the weights overrides them: ``best.pth`` has ``best.thresholds.json``.
The Detect page's sliders write it, every command that loads the model reads it,
and a running detector reads it again when it changes (``LiveThresholds.reload``).
Removing the file brings the defaults back.

Scores of the two kinds of model are not on the same scale, which is why the
values belong to a weights file and not to a class.

No PyTorch here: the app reads and writes these files without it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from uapd.config import RegionConfig
from uapd.regions.manifest import KIND_RCNN, LEGACY_MANIFEST, ModelManifest, read_manifest

RCNN_DEFAULT = 0.5
YOLO_DEFAULT = 0.4
# Predictions scoring below this never leave a model, so no threshold can be lower.
# It is torchvision's own floor for the Faster R-CNN; the YOLO models are run at it.
SCORE_FLOOR = 0.05
BACKGROUND = "background"


class ThresholdsError(ValueError):
    """Raised when a thresholds file cannot be used."""


def thresholds_path(weights: str | Path) -> Path:
    return Path(weights).with_suffix(".thresholds.json")


def default_thresholds(manifest: ModelManifest | None, config: RegionConfig) -> dict[str, float]:
    """The threshold of every class of a model before any file is applied."""
    manifest = manifest or LEGACY_MANIFEST
    names = [name for name in manifest.classes if name != BACKGROUND]
    if manifest.kind == KIND_RCNN:
        return {name: float(config.thresholds.get(name, RCNN_DEFAULT)) for name in names}
    everything = float(manifest.model_args.get("confidence", YOLO_DEFAULT))
    single = dict(manifest.model_args.get("class_confidence", {}))
    return {name: float(single.get(name, everything)) for name in names}


def read_thresholds(weights: str | Path) -> dict[str, float] | None:
    """The table in the file beside ``weights``, or None when there is no file."""
    path = thresholds_path(weights)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(name): float(value) for name, value in dict(data["thresholds"]).items()}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ThresholdsError(f"could not read thresholds file {path}: {exc!r}") from exc


def write_thresholds(weights: str | Path, table: dict[str, float]) -> Path:
    """Write the file beside ``weights`` in one step, so a reader never sees half of it."""
    path = thresholds_path(weights)
    partial = path.with_name(path.name + ".part")
    with open(partial, "w", encoding="utf-8") as fh:
        json.dump({"thresholds": {k: round(float(v), 4) for k, v in table.items()}}, fh, indent=2)
        fh.write("\n")
    os.replace(partial, path)
    return path


def clear_thresholds(weights: str | Path) -> None:
    thresholds_path(weights).unlink(missing_ok=True)


class LiveThresholds:
    """The table a model filters with. It is replaced whole, never edited in place:
    the live detector reads it in one thread while another sets it."""

    def __init__(self, weights: str | Path, defaults: dict[str, float]):
        self.weights = Path(weights)
        self.defaults = dict(defaults)
        self.table: dict[str, float] = dict(defaults)
        # Goes up by one on every change; schedules compare it to know when to refilter.
        self.version = 0
        self.from_file = False
        self._seen: tuple[int, int] | None = None

    def set(self, table: dict[str, float]) -> None:
        """Change the thresholds named in ``table``; names the model has not are ignored."""
        changed = {
            name: min(max(float(value), 0.0), 1.0)
            for name, value in table.items()
            if name in self.defaults
        }
        self._replace({**self.table, **changed})

    def reload(self) -> bool:
        """Apply the file beside the weights if it has changed. True when it had."""
        path = thresholds_path(self.weights)
        try:
            stat = path.stat()
            seen: tuple[int, int] | None = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            seen = None
        if seen == self._seen:
            return False
        self._seen = seen
        stored = read_thresholds(self.weights) if seen is not None else None
        self.from_file = stored is not None
        before = self.version
        self._replace(dict(self.defaults))
        if stored:
            self.set(stored)
        return self.version != before

    def _replace(self, table: dict[str, float]) -> None:
        if table != self.table:
            self.table = table
            self.version += 1


@dataclass(frozen=True)
class ModelThresholds:
    """What the sliders of one model show."""

    weights: Path
    # Class -> (threshold now, the model's default).
    classes: dict[str, tuple[float, float]]


def model_thresholds(
    weights: str | Path,
    config: RegionConfig,
    second_weights: str | Path | None = None,
) -> list[ModelThresholds]:
    """The thresholds a detector started on these weights would use, model by model.

    With a second model, each is given only the classes it supplies
    (``uapd.regions.combined``). Reads manifests and thresholds files only.
    """
    from uapd.regions.combined import SECOND_CLASSES

    out = []
    for path, second in ((weights, False), (second_weights, True)):
        if not path:
            continue
        defaults = default_thresholds(read_manifest(path), config)
        live = LiveThresholds(path, defaults)
        live.reload()
        if second_weights:
            names = [n for n in defaults if (n in SECOND_CLASSES) == second]
        else:
            names = list(defaults)
        out.append(ModelThresholds(Path(path), {n: (live.table[n], defaults[n]) for n in names}))
    return out
