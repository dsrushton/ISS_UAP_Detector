"""How long things take.

``Timings`` is a tally the pipeline, the region models and the live loop add to
from their own threads; whoever reports (the live app's performance log, the
eval report) takes it and it starts again. Nothing here decides anything.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

# Names in a tally. A region model's is MODEL followed by ``model_label``.
EVALUATED = "evaluated"  # a frame the detector worked on, seconds
SEARCH = "search"  # the candidate search of an evaluated frame, seconds
MODEL = "model: "  # one run of a region model, seconds
# A whole frame of the live loop (detection, drawing, window, recording), seconds,
# by what the region models were doing meanwhile.
FRAME_ALONE = "frame, no model running"
FRAME_BESIDE = "frame, a model running in the background"
FRAME_INSIDE = "frame, a model run inside it"


class Timings:
    """Name -> how many, the sum and the largest, since it was last taken."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict[str, list[float]] = {}
        # The frame being timed: its thread, and what the models have done during it.
        self._frame_thread: int | None = None
        self._inside = False
        self._beside = False
        self._running = 0  # model runs under way on other threads

    def frame_started(self) -> None:
        """The calling thread begins a frame (``frame_finished`` ends it)."""
        with self._lock:
            self._frame_thread = threading.get_ident()
            self._inside = False
            self._beside = self._running > 0

    def frame_finished(self, seconds: float) -> None:
        """Add the frame's time under the name for what the models did during it."""
        with self._lock:
            name = FRAME_INSIDE if self._inside else FRAME_BESIDE if self._beside else FRAME_ALONE
            self._frame_thread = None
        self.add(name, seconds)

    def run_started(self) -> bool:
        """A model run begins. True when it is on another thread than the frame's,
        which is what ``run_finished`` must be told."""
        with self._lock:
            if threading.get_ident() == self._frame_thread:
                self._inside = True
                return False
            self._running += 1
            self._beside = True
            return True

    def run_finished(self, background: bool) -> None:
        if background:
            with self._lock:
                self._running -= 1

    def add(self, name: str, value: float) -> None:
        with self._lock:
            entry = self._stats.get(name)
            if entry is None:
                entry = self._stats[name] = [0, 0.0, 0.0]
            entry[0] += 1
            entry[1] += value
            if value > entry[2]:
                entry[2] = value

    def take(self) -> dict[str, tuple[int, float, float]]:
        """Everything added since the last take: name -> (count, sum, largest)."""
        with self._lock:
            stats, self._stats = self._stats, {}
        return {name: (int(n), total, worst) for name, (n, total, worst) in stats.items()}


def model_label(model: Any) -> str:
    """A region model as the logs name it: its kind and where its weights are."""
    info = model.describe()
    weights = Path(str(info.get("weights", "")))
    where = f"{weights.parent.name}/{weights.name}" if weights.parent.name else weights.name
    return f"{info.get('kind', 'model')} {where}".strip()


def timed_detect(model: Any, frame: np.ndarray, timings: Timings | None) -> list:
    """``model.detect(frame)``, its time added to ``timings``.

    It is the time from handing the model a frame to having its regions: the
    preparation of the frame, the network and what is made of its output. Two
    models used as one (``uapd.regions.combined``) time themselves, each alone.
    """
    if timings is None or hasattr(model, "second"):
        return model.detect(frame)
    background = timings.run_started()
    start = time.perf_counter()
    try:
        regions = model.detect(frame)
    finally:
        timings.run_finished(background)
    timings.add(MODEL + model_label(model), time.perf_counter() - start)
    return regions


def summary_ms(stats: dict[str, tuple[int, float, float]]) -> dict[str, dict[str, float]]:
    """The timed entries of a tally for a report: runs, mean and worst in ms."""
    out: dict[str, dict[str, float]] = {}
    for name, (count, total, worst) in sorted(stats.items()):
        if not count:
            continue
        out[name] = {
            "count": count,
            "mean": round(1000.0 * total / count, 3),
            "max": round(1000.0 * worst, 3),
        }
    return out


def report_lines(stats: dict[str, tuple[int, float, float]], seconds: float) -> list[str]:
    """The detector's part of the live app's performance report."""

    def count(name: str) -> int:
        return stats.get(name, (0, 0.0, 0.0))[0]

    def mean(name: str) -> float:
        n, total, _ = stats.get(name, (0, 0.0, 0.0))
        return total / n if n else 0.0

    evaluated = count(EVALUATED)
    if not evaluated or seconds <= 0:
        return ["Evaluated: no frames"]
    lines = [f"Evaluated: {evaluated / seconds:.1f} frames a second (every frame handled)"]
    detail = f"Detection: {1000 * mean(EVALUATED):.1f} ms a frame"
    if count(SEARCH):
        detail += f" (the search {1000 * mean(SEARCH):.1f})"
    lines.append(detail)
    models = [name for name in sorted(stats) if name.startswith(MODEL)]
    for position, name in enumerate(models):
        runs, total, worst = stats[name]
        head = "Models:    " if position == 0 else "           "
        lines.append(
            f"{head}{name[len(MODEL):]}: {1000 * total / runs:.1f} ms a run, "
            f"{1000 * worst:.1f} at worst, {runs} runs ({runs / seconds:.2f} a second)"
        )
    if not models:
        lines.append("Models:    no region model ran")
    kinds = [
        (FRAME_ALONE, "no model running"),
        (FRAME_BESIDE, "a model running in the background"),
        (FRAME_INSIDE, "the models run inside the frame"),
    ]
    for position, (name, words) in enumerate(k for k in kinds if count(k[0])):
        runs, total, worst = stats[name]
        head = "By frame:  " if position == 0 else "           "
        lines.append(
            f"{head}{words}: {1000 * total / runs:.1f} ms of work, "
            f"{1000 * worst:.1f} at worst, {runs} frames"
        )
    return lines
