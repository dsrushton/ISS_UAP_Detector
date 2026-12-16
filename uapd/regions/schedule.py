"""When the region model runs, and which regions a frame uses.

Regions are refreshed every ``cycle_frames`` and reused in between. When the
model's thresholds change in between (``uapd.regions.thresholds``), the regions
in use are made again from the model's last predictions, without running it. A
new set of regions is always a new list, which is how the pipeline knows to
rebuild the search area.

* ``SyncRegions`` runs the model in step with the frames. A run over the same
  footage always gives the same output; used by ``uapd eval``.
* ``BackgroundRegions`` runs the model in a worker thread with a one-frame queue,
  so a live loop never waits for it (except for the very first result).
"""

from __future__ import annotations

import queue
import threading
from typing import Protocol

import numpy as np

from uapd.pipeline import PipelineError, Region
from uapd.regions import RegionModel
from uapd.timing import Timings, timed_detect

FIRST_RESULT_TIMEOUT = 120.0


def _version(model: RegionModel) -> int:
    return getattr(model, "thresholds_version", 0)


def _refilter(model: RegionModel) -> list[Region] | None:
    refilter = getattr(model, "refilter", None)
    return refilter() if refilter is not None else None


class RegionSchedule(Protocol):
    def update(
        self, frame: np.ndarray, count: int, force: bool = False
    ) -> tuple[list[Region], int]:
        """Regions to use for frame number ``count``, and the frame they were computed from.

        ``force`` computes them from this frame before returning.
        """
        ...

    def close(self) -> None: ...


class SyncRegions:
    def __init__(self, model: RegionModel, cycle_frames: int):
        self.model = model
        self.cycle_frames = cycle_frames
        self.timings: Timings | None = None  # set by the pipeline
        self._regions: list[Region] = []
        self._source: int | None = None
        self._version = _version(model)  # thresholds the regions were filtered with

    def update(
        self, frame: np.ndarray, count: int, force: bool = False
    ) -> tuple[list[Region], int]:
        version = _version(self.model)
        if force or self._source is None or count - self._source >= self.cycle_frames:
            self._regions = timed_detect(self.model, frame, self.timings)
            self._source = count
        elif version != self._version:
            regions = _refilter(self.model)
            if regions is not None:
                self._regions = regions
        self._version = version
        return self._regions, self._source

    def close(self) -> None:
        self.model.close()


class BackgroundRegions:
    def __init__(self, model: RegionModel, cycle_frames: int):
        self.model = model
        self.cycle_frames = cycle_frames
        self.timings: Timings | None = None  # set by the pipeline
        self._lock = threading.Lock()
        self._regions: list[Region] = []
        self._source: int | None = None
        self._version = _version(model)  # thresholds the regions were filtered with
        self._submitted: int | None = None
        self._error: BaseException | None = None
        self._first = threading.Event()
        self._queue: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._work, name="uapd-regions", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            frame, count = item
            # Read first: if the thresholds change while the model runs, the result
            # counts as made with the old ones and update() filters it again.
            version = _version(self.model)
            try:
                regions = timed_detect(self.model, frame, self.timings)
            except BaseException as exc:  # reported to the caller on its next update
                self._error = exc
                self._first.set()
                return
            with self._lock:
                # A forced result from a later frame must not be replaced by an older one.
                if self._source is None or count >= self._source:
                    self._regions, self._source = regions, count
                    self._version = version
            self._first.set()

    def update(
        self, frame: np.ndarray, count: int, force: bool = False
    ) -> tuple[list[Region], int]:
        if self._error is not None:
            raise PipelineError(f"region model failed: {self._error}") from self._error
        if force:
            version = _version(self.model)
            regions = timed_detect(self.model, frame, self.timings)
            with self._lock:
                self._regions, self._source = regions, count
                self._version = version
            self._submitted = count
            self._first.set()
        elif self._submitted is None or count - self._submitted >= self.cycle_frames:
            try:
                # The frame buffer is reused by the caller, so the worker gets a copy.
                self._queue.put_nowait((frame.copy(), count))
                self._submitted = count
            except queue.Full:
                pass  # still busy with the previous frame; try again on the next one
        if not self._first.is_set() and not self._first.wait(FIRST_RESULT_TIMEOUT):
            raise PipelineError("region model produced no result")
        if self._error is not None:
            raise PipelineError(f"region model failed: {self._error}") from self._error
        with self._lock:
            version = _version(self.model)
            if version != self._version:
                regions = _refilter(self.model)
                if regions is not None:
                    self._regions = regions
                self._version = version
            return self._regions, self._source

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put(None)
        self._thread.join(timeout=10.0)
        self.model.close()
