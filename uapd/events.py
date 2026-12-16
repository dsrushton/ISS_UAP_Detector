"""Event data files: what the detector saw around each recording.

An event is one recording. While the app runs, ``EventLog`` keeps the last few
seconds of frame records; when a recording starts they become the start of the
event, and when it stops the event is written as JSON beside the clip.

Only frames on which something happened are kept: a detection, a pending
detection, a rejected candidate, or a track ending.

The region model's score thresholds can be changed while the app runs. Each
event lists the thresholds in force during it, with the frame each set applied
from; the ``pipeline`` entry of the header has those the run started with.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from collections import Counter, deque
from pathlib import Path
from typing import Any

from uapd.eval.headless import _json_default
from uapd.pipeline import Detection, FrameResult, Region, region_record

EVENT_SCHEMA_VERSION = 1


class EventLog:
    def __init__(self, directory: str | Path, header: dict[str, Any], buffer_frames: int):
        """``header`` is stored in every event: versions, config, source."""
        self.directory = Path(directory)
        self.header = header
        self.buffer_frames = max(int(buffer_frames), 0)
        self._recent: deque[tuple[int, dict[str, Any]]] = deque()
        self._regions: list[Region] | None = None
        self._count = 0
        self._event: dict[str, Any] | None = None
        # Every set of thresholds of the run, with the frame it applied from.
        self._thresholds: list[dict[str, Any]] = []
        # Each start and end of a test clip played in place of the source.
        self._test_clips: list[dict[str, Any]] = []
        # Each change of candidate settings made while running.
        self._candidates: list[dict[str, Any]] = []
        self.written: list[Path] = []

    def set_candidates(self, changes: dict[str, Any]) -> None:
        """Candidate settings changed during the run, from the next frame observed
        on. The header has the settings the run started with; an event lists the
        changes in force during it under ``candidate_settings``.
        """
        record = {"from_frame": self._count, "candidates": dict(changes)}
        self._candidates.append(record)
        if self._event is not None:
            self._event.setdefault("candidate_settings", []).append(record)

    def set_test_clip(self, clip: str | None) -> None:
        """From the next frame observed on, frames are those of the test clip
        ``clip`` and not of the source; None when the source is back. An event
        with any such frames says so under ``test_clip``.
        """
        record = {"from_frame": self._count, "clip": clip}
        self._test_clips.append(record)
        if self._event is not None:
            self._event.setdefault("test_clip", []).append(record)

    def set_thresholds(self, table: dict[str, float]) -> None:
        """The region model's thresholds from the next frame observed on."""
        record = {"from_frame": self._count, "thresholds": dict(table)}
        self._thresholds.append(record)
        if self._event is not None:
            self._event["thresholds"].append(record)

    def observe(self, result: FrameResult, recording: bool, event_id: str | None) -> None:
        """Record one processed frame. ``event_id`` names the recording in progress."""
        count = self._count
        self._count += 1

        if self._event is not None and (not recording or event_id != self._event["event_id"]):
            self._finish()

        regions_changed = result.regions != self._regions
        self._regions = list(result.regions)
        if recording and self._event is None and event_id is not None:
            self._start(event_id, count)  # stores the current regions
        elif self._event is not None and regions_changed:
            self._event["regions"].append(_regions_record(result.regions, count))

        record = _frame_record(result, count)
        if self._event is not None:
            if record is not None:
                self._event["frames"].append(record)
            self._event["last_frame"] = count
        elif record is not None:
            self._recent.append((count, record))
        while self._recent and self._recent[0][0] < count - self.buffer_frames:
            self._recent.popleft()

    def discard(self, event_id: str) -> None:
        """Forget the event of a capture that is being deleted: it is not written,
        and its file is removed if it already was."""
        if self._event is not None and self._event["event_id"] == event_id:
            self._event = None
        path = self.directory / f"{event_id}.json"
        if path in self.written:
            self.written.remove(path)
        path.unlink(missing_ok=True)

    def close(self) -> None:
        """Write the event in progress, if any."""
        if self._event is not None:
            self._finish()

    def _start(self, event_id: str, count: int) -> None:
        first = self._recent[0][0] if self._recent else count
        # The set in force on the event's first frame, and every later one.
        earlier = [t for t in self._thresholds if t["from_frame"] <= first]
        thresholds = earlier[-1:] + [t for t in self._thresholds if t["from_frame"] > first]
        self._event = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "event_id": event_id,
            "started": _now(),
            **self.header,
            "coordinates": "cropped frame",
            # Frame numbers count frames processed since the app started.
            "first_frame": first,
            "recording_started_frame": count,
            "last_frame": count,
            "thresholds": thresholds,
            "regions": [_regions_record(self._regions or [], count)],
            "frames": [record for _, record in self._recent],
        }
        playing = [t for t in self._test_clips if t["from_frame"] <= first][-1:]
        test_clips = [t for t in playing if t["clip"] is not None]
        test_clips += [t for t in self._test_clips if t["from_frame"] > first]
        if test_clips:
            self._event["test_clip"] = test_clips
        # Everything changed before the event as one record, then each later change.
        before: dict[str, Any] = {}
        for change in self._candidates:
            if change["from_frame"] <= first:
                before.update(change["candidates"])
        settings = [{"from_frame": first, "candidates": before}] if before else []
        settings += [c for c in self._candidates if c["from_frame"] > first]
        if settings:
            self._event["candidate_settings"] = settings
        self._recent.clear()

    def _finish(self) -> None:
        event, self._event = self._event, None
        event["ended"] = _now()
        event["summary"] = _summary(event["frames"])
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{event['event_id']}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(event, fh, indent=1, default=_json_default)
            fh.write("\n")
        self.written.append(path)


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def _detection(detection: Detection) -> dict[str, Any]:
    return {"track": detection.track, "box": list(detection.box), "metrics": detection.metrics}


def _regions_record(regions: list[Region], count: int) -> dict[str, Any]:
    return {
        "from_frame": count,
        "regions": [region_record(r) for r in regions],
    }


def _frame_record(result: FrameResult, count: int) -> dict[str, Any] | None:
    if not (result.detections or result.pending or result.rejected or result.ended_tracks):
        return None
    record: dict[str, Any] = {"frame": count, "state": result.state}
    if result.detections:
        record["detections"] = [_detection(d) for d in result.detections]
    if result.pending:
        record["pending"] = [_detection(d) for d in result.pending]
    if result.rejected:
        record["rejected"] = [
            {"box": list(r.box), "gates": list(r.gates), "metrics": r.metrics}
            for r in result.rejected
        ]
    if result.ended_tracks:
        record["ended_tracks"] = [dataclasses.asdict(t) for t in result.ended_tracks]
    if result.faint:
        record["faint"] = result.faint
    if "sky_noise" in result.notes:  # the noise gate's values for this frame
        record["sky_noise"] = result.notes["sky_noise"]
    if "fixed_pixels" in result.notes:  # how many pixels the fixed-spot gate held
        record["fixed_pixels"] = result.notes["fixed_pixels"]
    return record


def _summary(frames: list[dict[str, Any]]) -> dict[str, Any]:
    tracks = {d["track"] for f in frames for d in f.get("detections", [])}
    gates = Counter(r["gates"][0] for f in frames for r in f.get("rejected", []) if r["gates"])
    ended = [t for f in frames for t in f.get("ended_tracks", [])]
    return {
        "frames_with_detections": sum(1 for f in frames if f.get("detections")),
        "detections": sum(len(f.get("detections", [])) for f in frames),
        "tracks": sorted(t for t in tracks if t is not None),
        "transients": sum(1 for t in ended if not t["confirmed"]),
        "rejected": sum(len(f.get("rejected", [])) for f in frames),
        "rejected_by_gate": dict(sorted(gates.items())),
    }
