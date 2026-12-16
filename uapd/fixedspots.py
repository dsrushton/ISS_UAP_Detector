"""A memory of pixels that stay bright whatever the camera looks at.

A hot pixel of the camera is a small bright thing on dark sky: it passes every
candidate gate, and on a quiet sky it clears the sky-noise gate too. What gives it
away is that it is still at the same place in the picture a minute later. The
captures of the night of 13 to 14 December 2026 were almost all of six such
places, bright in 85 to 90 of every 100 frames sampled over 14 hours.

Every ``fixed_every`` frames the memory looks at the searched sky and marks each
pixel that stands more than ``fixed_excess`` above its surroundings (the median
of the 15 px around it), or more than ``fixed_excess_sigmas`` times the sky's
noise where that is more. It keeps, per pixel, a running share of the looks in
which the pixel was marked, weighted towards the last ``fixed_frames`` frames. A
pixel whose share is ``fixed_share`` or more is fixed, and so are pixels within
``fixed_radius`` of it. With the gate on (``fixed_gate``), a candidate whose box
touches a fixed pixel fails the ``fixed_spot`` gate.

It is learned from the picture, not from captures and not from a stored map, so
each camera's own bad pixels are learned while it is on screen, and nothing has
to be captured first. At the default values a pixel that is always bright becomes
fixed after about 11 seconds (0.36 x ``fixed_frames``), one bright in three looks
of four after about 15, and they are forgotten in about half a minute. The
values are from the night-side run of 14 December 2026 (captures 01277-01289):
with 15, a share of 0.5 and 3600 frames the memory let all of them through.
A pixel outside the searched sky keeps its share: what is bright behind the
station or the Earth cannot be told from them.

The memory learns whether the gate is on or not, so switching it on works at
once. It is not saved.

What it costs: an object that holds one place in the picture for that long stops
being reported there. It will have been reported before that.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from uapd.candidates import sky_noise
from uapd.config import CandidateConfig

GATE_FIXED_SPOT = "fixed_spot"

Box = tuple[int, int, int, int]

SURROUNDINGS = 15  # px, the side of the square a pixel is compared with


class FixedSpots:
    def __init__(self) -> None:
        self._share: np.ndarray | None = None  # float32 per pixel, 0..1
        self._fixed: np.ndarray | None = None  # uint8, non-zero where fixed
        self._last = -1
        self._radius = 0  # the radius the fixed pixels were last grown by

    def learn(
        self, value: np.ndarray, space: np.ndarray, frame: int, config: CandidateConfig
    ) -> bool:
        """Look at a frame, when one is due. True when it was looked at.

        ``value`` is the frame's brightness (uint8), ``space`` the searched sky
        (non-zero inside) and ``frame`` the count of frames the pipeline has seen.
        """
        every = max(config.fixed_every, 1)
        if self._share is not None and self._share.shape != value.shape:
            self._share = None
        if self._share is None:
            self._share = np.zeros(value.shape, np.float32)
            self._fixed = np.zeros(value.shape, np.uint8)
        elif frame - self._last < every:
            return False
        self._last = frame
        # On a noisy sky single pixels stand that far out by chance, so the mark
        # rises with the sky's noise, as the sky-noise gate's limits do.
        sigma = sky_noise(value, space, config).sigma
        excess = max(float(config.fixed_excess), config.fixed_excess_sigmas * sigma)
        marked = cv2.subtract(value, cv2.medianBlur(value, SURROUNDINGS)) > excess
        weight = min(every / max(config.fixed_frames, 1), 1.0)
        share = self._share
        moved = share + weight * (marked.astype(np.float32) - share)
        np.copyto(share, moved, where=space > 0)
        fixed = (share >= config.fixed_share).astype(np.uint8)
        if config.fixed_radius > 0 and fixed.any():
            side = 2 * config.fixed_radius + 1
            fixed = cv2.dilate(fixed, np.ones((side, side), np.uint8))
        self._fixed = fixed
        self._radius = max(config.fixed_radius, 0)
        return True

    def share(self, box: Box) -> float:
        """The highest share among the pixels of a box and those within the radius
        the fixed pixels were grown by: what decides whether the box touches one."""
        if self._share is None:
            return 0.0
        x, y, w, h = box
        r = self._radius
        patch = self._share[max(y - r, 0) : y + h + r, max(x - r, 0) : x + w + r]
        return float(patch.max()) if patch.size else 0.0

    def check(self, box: Box) -> dict[str, Any] | None:
        """How many fixed pixels a box touches, as a record; None when it touches none."""
        if self._fixed is None:
            return None
        x, y, w, h = box
        if not self._fixed[y : y + h, x : x + w].any():
            return None
        return {
            "pixels": int(np.count_nonzero(self._fixed[y : y + h, x : x + w])),
            "share": round(self.share(box), 3),
        }

    def count(self) -> int:
        """How many pixels are fixed now."""
        return 0 if self._fixed is None else int(np.count_nonzero(self._fixed))
