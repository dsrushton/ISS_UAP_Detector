"""The V2 core pipeline: crop, regions, frame state, candidates, tracks.

Differences from V1 that are visible in the output:

* Accepted candidates are linked into tracks. Only candidates on a track that has
  persisted (``tracking.confirm_frames``) are detections; the rest are pending,
  and a track that ends unconfirmed is reported as a transient. See
  ``uapd.tracking``.

* The region model runs on the first frame and then every ``cycle_frames``. V1 has
  no regions until frame 120. By default it runs in step with the frames, so a run
  is repeatable; with ``background=True`` (the live app) it runs in a worker
  thread. Between runs the regions are reused; ``regions_age`` records how stale
  they are.
* Candidates are measured at full resolution (see ``uapd.candidates``).
* Rejected candidates are returned with the gates they failed.
* Lens flares are counted, not acted on. V1's guard never did anything, and the
  plan decides flare handling from labelled data.
* No limit on accepted candidates per frame (V1 stops at 2).

Boxes are in cropped-frame coordinates.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from uapd.candidates import (
    Box,
    SearchArea,
    _max_channel,
    build_search_area,
    find_candidates,
)
from uapd.config import Config
from uapd.fixedspots import GATE_FIXED_SPOT, FixedSpots
from uapd.framestate import frame_state
from uapd.pipeline import (
    STATE_OK,
    Detection,
    FrameResult,
    PipelineError,
    Rejected,
    TrackSummary,
)
from uapd.regions import RegionModel
from uapd.regions.schedule import BackgroundRegions, SyncRegions
from uapd.timing import (
    EVALUATED,
    SEARCH,
    Timings,
)
from uapd.tracking import Tracker

# Regions whose outline is taken out of the space mask: a space outline is an
# outer edge only, and can enclose part of the station or the Earth's limb.
NOT_SPACE = ("earth", "iss")
# Region settings that can be changed on a running detector, with the candidate
# settings (``CorePipeline.set_candidates``).
REGION_SETTINGS = ("darkness_area_threshold", "max_lens_flares")


class CorePipeline:
    name = "core"

    def __init__(
        self,
        config: Config,
        region_model: RegionModel,
        avoid_boxes: Sequence[Box] = (),
        background: bool = False,
    ):
        if config.regions.cycle_frames < 1:
            raise PipelineError("regions.cycle_frames must be at least 1")
        self.config = config
        self.region_model = region_model
        self.avoid_boxes = tuple(avoid_boxes)
        self.background = background
        schedule = BackgroundRegions if background else SyncRegions
        self._schedule = schedule(region_model, config.regions.cycle_frames)
        # What everything took, for whoever reports it (uapd.timing).
        self.timings = Timings()
        self._schedule.timings = self.timings
        if hasattr(region_model, "timings"):  # two models used as one
            region_model.timings = self.timings
        self._tracker = Tracker(config.tracking)
        self._fixed = FixedSpots()
        self._frames_seen = 0
        self._area_regions: list | None = None  # the regions the search area was built from
        self._small: np.ndarray | None = None  # the frame before, small and grey
        self.search_area: SearchArea | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "coordinates": "cropped frame",
            "config_fingerprint": self.config.fingerprint(),
            "config": self.config.to_dict(),
            "region_model": self.region_model.describe(),
            "regions_in_background": self.background,
            "avoid_boxes": [list(box) for box in self.avoid_boxes],
        }

    def _cut(self, cropped: np.ndarray) -> float | None:
        """How much this frame differs from the one before, when that is a cut."""
        limit = self.config.regions.cut_difference
        if limit <= 0:
            return None
        small = cv2.resize(cropped, (64, 48), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        before, self._small = self._small, small
        if before is None or before.shape != small.shape:
            return None
        difference = float(cv2.absdiff(small, before).mean())
        return round(difference, 1) if difference > limit else None

    def set_candidates(self, changes: dict[str, Any]) -> dict[str, Any]:
        """Change candidate settings (``CandidateConfig`` fields) from the next frame on.

        ``darkness_area_threshold`` of the region settings can be changed the same
        way: the share of the frame a total-darkness region must cover to stop
        the search (1.0 or more: it never does). So can ``max_lens_flares``: the
        number of lens flares that stops it (0: they never do).

        Returns the changes as stored. The config is replaced, not edited, so
        ``describe`` and the fingerprint follow. It is for trying settings on a
        running detector; whoever calls it records the change (``uapd.events``).
        """
        fields = {f.name: f.type for f in dataclasses.fields(self.config.candidates)}
        stored: dict[str, Any] = {}
        for name, value in changes.items():
            if name in REGION_SETTINGS:
                now = getattr(self.config.regions, name)
            elif name in fields:
                now = getattr(self.config.candidates, name)
            else:
                raise PipelineError(f"no candidate setting called {name}")
            stored[name] = type(now)(value)
        if stored.get("morph_kernel_size", 1) < 1:
            raise PipelineError("morph_kernel_size must be at least 1")
        if stored.get("darkness_area_threshold", 0.0) < 0:
            raise PipelineError("darkness_area_threshold must not be negative")
        if stored.get("max_lens_flares", 0) < 0:
            raise PipelineError("max_lens_flares must not be negative")
        of_regions = {k: v for k, v in stored.items() if k in REGION_SETTINGS}
        of_candidates = {k: v for k, v in stored.items() if k not in REGION_SETTINGS}
        self.config = dataclasses.replace(
            self.config,
            candidates=dataclasses.replace(self.config.candidates, **of_candidates),
            regions=dataclasses.replace(self.config.regions, **of_regions),
        )
        return stored

    def thresholds(self) -> dict[str, float]:
        """The region model's score thresholds as they are now."""
        read = getattr(self.region_model, "thresholds", None)
        return read() if read is not None else {}

    def reload_thresholds(self) -> bool:
        """Apply thresholds files that have changed. True when the thresholds did."""
        reload = getattr(self.region_model, "reload_thresholds", None)
        return bool(reload()) if reload is not None else False

    def process(self, frame: np.ndarray, index: int) -> FrameResult:
        crop = self.config.frame
        width = frame.shape[1]
        if width <= crop.crop_left + crop.crop_right:
            raise PipelineError(
                f"frame {index} is {width} px wide; the configured crop removes "
                f"{crop.crop_left}+{crop.crop_right} px"
            )
        return self.process_cropped(frame[:, crop.crop_left : width - crop.crop_right], index)

    def process_cropped(
        self,
        cropped: np.ndarray,
        index: int,
        avoid_boxes: Sequence[Box] | None = None,
        refresh_regions: bool = False,
    ) -> FrameResult:
        """Process a frame that is already cropped.

        ``avoid_boxes`` replaces the pipeline's own for this frame.
        ``refresh_regions`` runs the region model on this frame first.
        """
        started = time.perf_counter()
        shape = cropped.shape[:2]
        count = self._frames_seen
        self._frames_seen += 1

        resized = self.search_area is not None and self.search_area.mask.shape != shape
        # The regions in use are up to cycle_frames old. After a cut (the no-feed
        # card, another camera) they describe a picture that is gone, and whatever
        # is bright in the new one would be searched as if it were in the old sky.
        cut = self._cut(cropped)
        regions, source = self._schedule.update(
            cropped, count, force=refresh_regions or resized or cut is not None
        )
        # A new list means new regions: from a later frame, or the same frame's
        # predictions under changed thresholds (uapd.regions.schedule).
        if self.search_area is None or resized or regions is not self._area_regions:
            space = [r for r in regions if r.label == "space"]
            self.search_area = build_search_area(
                shape,
                [r.box for r in space if not r.outline],
                [r.outline for r in space if r.outline],
                [r.outline for r in regions if r.label in NOT_SPACE and r.outline],
            )
            self._area_regions = regions

        regions = list(regions)
        state, notes = frame_state(regions, shape, self.config.regions)
        notes["regions_age"] = count - source
        if cut is not None:
            notes["scene_cut"] = cut
        notes["lens_flares"] = sum(1 for r in regions if r.label == "lf")
        result = FrameResult(index=index, state=state, regions=regions, notes=notes)

        accepted: list[Detection] = []
        if state == STATE_OK:
            region_boxes: dict[str, list[Box]] = {}
            for region in regions:
                region_boxes.setdefault(region.label, []).append(region.box)
            searching = time.perf_counter()
            found = find_candidates(
                cropped,
                self.search_area,
                self.config.candidates,
                region_boxes,
                self.avoid_boxes if avoid_boxes is None else avoid_boxes,
            )
            self.timings.add(SEARCH, time.perf_counter() - searching)
            settings = self.config.candidates
            # The memory of fixed pixels learns from the sky of every searched
            # frame that is due; it rejects only when its gate is on.
            self._fixed.learn(_max_channel(cropped), self.search_area.mask, count, settings)
            if settings.fixed_gate:
                notes["fixed_pixels"] = self._fixed.count()
            for candidate in found.candidates:
                fixed = (
                    self._fixed.check(candidate.box)
                    if candidate.accepted and settings.fixed_gate
                    else None
                )
                if fixed is not None:
                    result.rejected.append(
                        Rejected(
                            box=candidate.box,
                            gates=(GATE_FIXED_SPOT,),
                            metrics={**candidate.metrics, "fixed_spot": fixed},
                        )
                    )
                elif candidate.accepted:
                    metrics = candidate.metrics
                    if settings.fixed_gate:
                        # How near to fixed it was: the share the gate compared.
                        share = round(self._fixed.share(candidate.box), 3)
                        metrics = {**metrics, "fixed_share": share}
                    accepted.append(Detection(box=candidate.box, metrics=metrics))
                else:
                    result.rejected.append(
                        Rejected(
                            box=candidate.box, gates=candidate.failed, metrics=candidate.metrics
                        )
                    )
            result.faint = found.faint
            if found.noise is not None:
                # The values this frame's dark threshold and sky_noise gate used.
                notes["sky_noise"] = {**found.noise.record(), "below": found.below_noise}
            if found.truncated:
                notes["candidates_found"] = found.found
                notes["candidates_measured"] = len(found.candidates)

        # Frames that are not searched still move the tracker on, so tracks can end.
        tracked = self._tracker.update(accepted, index)
        result.detections = tracked.detections
        result.pending = tracked.pending
        result.confirmed_tracks = tracked.confirmed
        result.ended_tracks = tracked.ended
        self.timings.add(EVALUATED, time.perf_counter() - started)
        return result

    def finish(self) -> list[TrackSummary]:
        """End the open tracks at the end of a clip and return them."""
        return self._tracker.finish()

    def close(self) -> None:
        self._schedule.close()


def build_core_pipeline(
    weights: str | Path = "best_map_model.pth",
    config: Config | None = None,
    background: bool = False,
    second_weights: str | Path | None = None,
) -> CorePipeline:
    """The core pipeline with the region model in ``weights``.

    With ``second_weights``, that model supplies lens flares, the sun, panels,
    total darkness and no feed, and ``weights`` supplies the rest
    (``uapd.regions.combined``).
    """
    from uapd.regions import load_region_model

    config = config or Config()
    model = load_region_model(weights, config.regions)
    if second_weights:
        from uapd.regions.combined import CombinedRegionModel

        model = CombinedRegionModel(model, load_region_model(second_weights, config.regions))
    return CorePipeline(config, model, background=background)
