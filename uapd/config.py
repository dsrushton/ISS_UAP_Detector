"""Typed, immutable configuration for the V2 pipeline.

A Config is built once (from defaults, optionally overridden by a TOML profile)
and passed explicitly to whatever needs it. Nothing reads configuration at import
time, so a changed profile always reaches every component.

All pixel values are in full-resolution pixels of the cropped frame.
Defaults are the values V1 runs with on ``dev`` (legacy/SOD_Constants.py).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a profile contains an unknown key or a value of the wrong type."""


@dataclass(frozen=True)
class SourceConfig:
    # The ISS live feed moves to a new video id from time to time; override in a profile.
    live_url: str = "https://www.youtube.com/watch?v=zY-ep8L9KGQ"
    # Played through the live detector when T is pressed, before the test frames:
    # a full-frame clip, like the feed. Skipped when the file is not there.
    test_clip: str = "footage/synth/test_drift.mp4"
    # Two more tests after it, of the feed's own noise with nothing planted (cut
    # from raw clips of captures): a quiet night sky where the camera's hot pixels
    # show (capture 01256 of 14 December 2026), and a noisy one that also has the
    # object of captures 00367 and 00368 (13 December), which should be found.
    test_clip_quiet: str = "footage/synth/test_noise_quiet.mp4"
    test_clip_noisy: str = "footage/synth/test_noise_noisy.mp4"


@dataclass(frozen=True)
class FrameConfig:
    # The ISS feed is 1280 wide with side bars; V1 crops it to 939 px.
    crop_left: int = 165
    crop_right: int = 176


@dataclass(frozen=True)
class RegionConfig:
    cycle_frames: int = 120
    # A frame that differs from the one before by more than this (mean difference
    # of a 64x48 grey copy, 0 to 255) is a cut to another picture: the region model
    # is run on it at once and not at its next turn. Frames of one scene differ by
    # about 1, a cut to the no-feed card or another camera by 25 or more; 15 is a
    # fair setting. 0 = off.
    cut_difference: float = 0.0
    max_boxes: int = 10
    # A total-darkness region covering more of the frame than this stops the search.
    darkness_area_threshold: float = 0.4
    # This many lens flares or more in a frame stop the search: a storm of flares
    # is too abstract to pick objects out of. 0 = flares never stop it. The count
    # is of the regions kept, so it cannot pass max_boxes. 5 suits the box model
    # of 16 December 2026, which boxes about 5 flares where the 2025 model boxed 2.
    max_lens_flares: int = 5
    # How frames are prepared for the region model: "auto" follows the model's
    # manifest (weights with no manifest are the V1 weights and get V1's input).
    # Naming a mode overrides it: "rgb-normalized" runs the V1 weights on the input
    # they were trained on. Modes are listed in uapd/regions/manifest.py.
    input: str = "auto"
    # Outline models only (uapd/regions/fields.py). Cuts into space, the Earth and
    # the station narrower than this share of the frame width are closed, and
    # holes in them filled; 0 leaves the masks as the model made them.
    field_fill: float = 0.03
    # A hole in space larger than this share of the frame is kept as a hole.
    space_hole_max: float = 0.02
    thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "space": 0.80,
            "earth": 0.75,
            "iss": 0.75,
            "lf": 0.99,
            "td": 0.25,
            "sun": 0.75,
            "nofeed": 0.25,
            "panel": 0.75,
        }
    )


@dataclass(frozen=True)
class CandidateConfig:
    min_dimension: int = 3
    max_width: int = 100
    max_height: int = 100
    min_area: int = 9
    max_aspect_ratio: float = 20.0
    # The four brightness and top-edge values below are the ones the live control
    # panel was left at on 12 December 2026 (V1's were 10, 23, 23; the edge was 10).
    # They were chosen by watching the live feed, not scored on planted clips.
    min_object_brightness: int = 20
    max_object_brightness: int = 200
    max_bg_brightness: int = 18
    min_contrast: int = 10
    dark_region_threshold: int = 10
    morph_kernel_size: int = 1
    # Width of the ring around an object that is measured as its background.
    background_ring: int = 2
    # An object whose box starts fewer than this many pixels below the top edge of
    # the cropped frame is rejected: the camera leaves artifacts along that edge.
    # Nearness to the station, the Earth and the other edges rejects nothing.
    top_margin: int = 7
    # Safety limit on candidates measured per frame (largest first). Hitting it is recorded.
    max_candidates: int = 200
    # Candidates whose brightest pixel is below min_contrast cannot pass the contrast
    # gate. On the live feed there are about 90 of these per frame (1-2 px noise just
    # above the brightness threshold), so they are counted per frame, not measured.
    # Set to true to measure and record each one.
    measure_faint: bool = False
    # The sky-noise gate (uapd.candidates.sky_noise). Off, nothing below is used.
    # On, each frame's sky is measured: its usual pixel (median) and its noise
    # (sigma). An object's brightest pixel must then be noise_peak_sigmas x sigma
    # above the median, and "dark" becomes the median plus noise_dark_sigmas x sigma
    # where that is more than dark_region_threshold. The two values are from the
    # captures of 13 December 2026 (00368 and its neighbours: a point of peak
    # 140-240 on a night-side sky of median 10, sigma 8). At 12 the point was
    # tracked but so were fixed dim points of that camera view (peak about 80,
    # flickering past the floor); at 15 they were not. Not through the gate.
    noise_gate: bool = False
    noise_peak_sigmas: float = 15.0
    noise_dark_sigmas: float = 1.0
    # The least the sky-noise gate's floor can be, whatever the noise. On the quiet
    # night sky of 14 December 2026 (noise about 2) the floor fell to 36 and the
    # camera's hot pixels (40-70) cleared it. 0: the noise alone decides.
    noise_peak_min: int = 0
    # The fixed-spot gate (uapd.fixedspots). Off, nothing is rejected by it. On,
    # a candidate that touches a fixed pixel is rejected. Every fixed_every frames
    # each pixel of the searched sky more than fixed_excess above the 15 px around
    # it (and more than fixed_excess_sigmas x the sky's noise) is marked; a pixel
    # marked in fixed_share of the looks, weighted towards
    # the last fixed_frames frames (half a minute of the live feed), is fixed, with the
    # fixed_radius px around it. From the captures of the night of 13-14 December
    # 2026, nearly all of them the camera's hot pixels. Not through the gate.
    fixed_gate: bool = False
    fixed_excess: int = 8
    fixed_excess_sigmas: float = 2.0
    fixed_every: int = 30
    fixed_frames: int = 1800
    fixed_share: float = 0.3
    fixed_radius: int = 2
    filter_iss: bool = False
    filter_panel: bool = True
    filter_lf: bool = True


@dataclass(frozen=True)
class TrackingConfig:
    # A detection continues a track when its box is within this many pixels of the
    # track's last box (0 = the boxes must touch or overlap).
    match_distance: float = 20.0
    # Frames a track must be seen on before it counts as a detection. 1 turns the
    # persistence gate off. The live feed is 30 fps camera footage sent at 60 fps, so
    # each camera frame arrives twice: a one-camera-frame flash (cosmic ray) is seen
    # on 2 frames and never reaches 3.
    confirm_frames: int = 3
    # Frames a track may go unseen before it ends (2 = one camera frame on the live feed).
    max_missed_frames: int = 2


@dataclass(frozen=True)
class CaptureConfig:
    buffer_seconds: float = 3.0
    post_detection_seconds: float = 2.1
    save_interval_seconds: float = 2.0
    # When the region model first says "no feed", a capture that started within
    # this many seconds is deleted: the model looks every regions.cycle_frames
    # (2 s), so for that long the no-feed card was being searched as sky and
    # whatever started a capture on it is not an object. 0 keeps every capture.
    nofeed_discard_seconds: float = 2.2
    # The feed's own frames of each capture, nothing drawn on them, are saved as a
    # clip in this folder (the collector's chunks, so the Collected tab of Relabel
    # lists them). Empty = not saved. Needs ffmpeg; keeps buffer_seconds of whole
    # feed frames in memory (about 500 MB at 1280x720, 60 a second).
    raw_clips_dir: str = "data/collected/chunks"


@dataclass(frozen=True)
class Config:
    source: SourceConfig = field(default_factory=SourceConfig)
    frame: FrameConfig = field(default_factory=FrameConfig)
    regions: RegionConfig = field(default_factory=RegionConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Build a Config from a nested dict; missing keys keep their defaults."""
        return _build(cls, data, path="")

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Load a TOML profile."""
        with open(path, "rb") as fh:
            return cls.from_dict(tomllib.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def fingerprint(self) -> str:
        """Short stable id of the values, recorded with everything this config produced."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'profile'}: expected a table, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        where = f" in [{path}]" if path else ""
        raise ConfigError(f"unknown key(s){where}: {', '.join(unknown)}")

    defaults = cls()
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        key = f"{path}.{name}" if path else name
        default = getattr(defaults, name)
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value, key)
        elif isinstance(default, dict):
            kwargs[name] = _merge_float_table(default, value, key)
        else:
            kwargs[name] = _coerce(value, type(default), key)
    return cls(**kwargs)


def _merge_float_table(default: dict[str, float], value: Any, key: str) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ConfigError(f"{key}: expected a table, got {type(value).__name__}")
    unknown = sorted(set(value) - set(default))
    if unknown:
        raise ConfigError(f"unknown key(s) in [{key}]: {', '.join(unknown)}")
    merged = dict(default)
    for name, item in value.items():
        merged[name] = _coerce(item, float, f"{key}.{name}")
    return merged


def _coerce(value: Any, expected: type, key: str) -> Any:
    # bool is a subclass of int, so it has to be checked first in both directions.
    if expected is bool:
        if isinstance(value, bool):
            return value
    elif isinstance(value, bool):
        pass
    elif expected is float and isinstance(value, (int, float)):
        return float(value)
    elif isinstance(value, expected):
        return value
    raise ConfigError(f"{key}: expected {expected.__name__}, got {value!r}")
