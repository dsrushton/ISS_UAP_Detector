"""Two region models used as one: each supplies the classes it is good at.

The first model gives every class except those named for the second. The usual
pairing is an outline model (``yolo-seg``) first, for the large shapes - space,
Earth, the station - and a box model (``rcnn-boxes``) second, for lens flares,
the sun, panels and the two whole-frame states, total darkness and no feed.
Both run on the same frame, so their regions belong to the same moment.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from uapd.pipeline import Region
from uapd.regions import RegionModel
from uapd.timing import Timings, timed_detect

# What the second model supplies unless told otherwise.
SECOND_CLASSES = ("lf", "td", "sun", "nofeed", "panel")


class CombinedRegionModel:
    def __init__(
        self,
        first: RegionModel,
        second: RegionModel,
        second_classes: tuple[str, ...] = SECOND_CLASSES,
    ):
        self.first = first
        self.second = second
        self.second_classes = tuple(second_classes)
        self.timings: Timings | None = None  # set by the pipeline: each model's time

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "combined",
            "first": self.first.describe(),
            "second": self.second.describe(),
            "second_classes": list(self.second_classes),
        }

    def detect(self, frame: np.ndarray) -> list[Region]:
        first = timed_detect(self.first, frame, self.timings)
        second = timed_detect(self.second, frame, self.timings)
        return self._merge(first, second)

    def _merge(self, first: list[Region], second: list[Region]) -> list[Region]:
        regions = [r for r in first if r.label not in self.second_classes]
        regions += [r for r in second if r.label in self.second_classes]
        regions.sort(key=lambda r: r.score, reverse=True)
        return regions

    # --- thresholds: each model has its own table, for the classes it supplies ----------

    @property
    def thresholds_version(self) -> int:
        return self.first.thresholds_version + self.second.thresholds_version

    def thresholds(self) -> dict[str, float]:
        first, second = self.first.thresholds(), self.second.thresholds()
        return {
            **{k: v for k, v in first.items() if k not in self.second_classes},
            **{k: v for k, v in second.items() if k in self.second_classes},
        }

    def set_thresholds(self, table: dict[str, float]) -> None:
        self.first.set_thresholds({k: v for k, v in table.items() if k not in self.second_classes})
        self.second.set_thresholds({k: v for k, v in table.items() if k in self.second_classes})

    def reload_thresholds(self) -> bool:
        first, second = self.first.reload_thresholds(), self.second.reload_thresholds()
        return first or second

    def refilter(self) -> list[Region] | None:
        first, second = self.first.refilter(), self.second.refilter()
        if first is None or second is None:
            return None
        return self._merge(first, second)

    @property
    def max_boxes(self) -> int | None:
        return self.first.max_boxes

    @max_boxes.setter
    def max_boxes(self, value: int | None) -> None:
        self.first.max_boxes = value
        self.second.max_boxes = value

    def close(self) -> None:
        self.first.close()
        self.second.close()
