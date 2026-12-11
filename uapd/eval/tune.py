"""Try settings of the candidate gates against clips with planted objects.

``uapd tune`` runs the core pipeline over each planted clip (``uapd synth clip``)
once per setting, with the region models loaded once, and scores every run with
``uapd.synth.score``. Two numbers decide: how many planted objects were found,
and how many tracks were on something that was not planted. Finding more
planted objects by letting more of everything through is not an improvement, so
a setting is only better when it finds more objects without making more than
``allow_other`` extra tracks of other things than the settings it started from.

The search goes one setting at a time: each value of the first is tried with the
others as they are, the best is kept, then the next, and round again until a
whole round changes nothing. The result is a challenger: it is written as a
profile for a person to compare and choose, and changes no default.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uapd.config import Config
from uapd.eval.headless import run_eval
from uapd.pipelines.core import CorePipeline
from uapd.regions import RegionModel
from uapd.sources import open_source
from uapd.synth import score

# The brightness gates of uapd.candidates, and the values tried for each.
BRIGHTNESS_GRID: dict[str, tuple[int, ...]] = {
    "min_contrast": (8, 10, 12, 15, 18, 23),
    "max_bg_brightness": (23, 30, 40, 60),
    "min_object_brightness": (6, 8, 10, 14),
    "max_object_brightness": (200, 225, 250),
}


def with_candidates(config: Config, values: dict[str, Any]) -> Config:
    return dataclasses.replace(config, candidates=dataclasses.replace(config.candidates, **values))


def measure(
    config: Config, model: RegionModel, clips: list[tuple[Path, dict[str, Any]]]
) -> dict[str, Any]:
    """Run every clip with ``config`` and add up the scores."""
    total = {"objects": 0, "objects_found": 0, "frames_shown": 0, "frames_found": 0}
    total.update(other_tracks=0, other_detections=0)
    per_clip = {}
    for clip, truth in clips:
        report = run_eval(CorePipeline(config, model), open_source(clip), frame_mode="all")
        result = score(report, truth)
        for key in total:
            total[key] += result[key]
        per_clip[clip.name] = {
            "objects_found": f"{result['objects_found']} of {result['objects']}",
            "other_tracks": result["other_tracks"],
            "missed_frames_because": result["missed_frames_because"],
        }
    total["per_clip"] = per_clip
    return total


def better(new: dict[str, Any], best: dict[str, Any], most_other: int) -> bool:
    """Whether ``new`` beats ``best`` without too many tracks of other things."""
    if new["other_tracks"] > most_other:
        return False
    key = (new["objects_found"], new["frames_found"], -new["other_tracks"])
    return key > (best["objects_found"], best["frames_found"], -best["other_tracks"])


def tune(
    clips: list[str | Path],
    model: RegionModel,
    config: Config | None = None,
    grid: dict[str, tuple[int, ...]] | None = None,
    allow_other: int = 0,
    rounds: int = 3,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Search ``grid`` for candidate settings that find more planted objects."""
    config = config or Config()
    grid = grid or BRIGHTNESS_GRID
    loaded = []
    for clip in clips:
        clip = Path(clip)
        with open(clip.with_name(clip.name + ".truth.json"), encoding="utf-8") as fh:
            loaded.append((clip, json.load(fh)))

    def short(result: dict[str, Any]) -> str:
        return (
            f"{result['objects_found']} of {result['objects']} objects, "
            f"{result['frames_found']} of {result['frames_shown']} frames, "
            f"{result['other_tracks']} other tracks"
        )

    start = {name: getattr(config.candidates, name) for name in grid}
    baseline = measure(config, model, loaded)
    say(f"start    {start}: {short(baseline)}")
    most_other = baseline["other_tracks"] + allow_other
    chosen, best = dict(start), baseline
    tried = [{"settings": dict(start), **{k: v for k, v in baseline.items() if k != "per_clip"}}]
    seen = {tuple(sorted(start.items()))}
    for _ in range(rounds):
        changed = False
        for name, values in grid.items():
            for value in values:
                settings = {**chosen, name: value}
                key = tuple(sorted(settings.items()))
                if key in seen:
                    continue
                seen.add(key)
                result = measure(with_candidates(config, settings), model, loaded)
                tried.append(
                    {"settings": settings, **{k: v for k, v in result.items() if k != "per_clip"}}
                )
                keep = better(result, best, most_other)
                say(f"{'better  ' if keep else '        '} {name}={value}: {short(result)}")
                if keep:
                    chosen, best, changed = settings, result, True
        if not changed:
            break
    return {
        "clips": [str(clip) for clip, _ in loaded],
        "start": {"settings": start, **baseline},
        "best": {"settings": chosen, **best},
        "allow_other": allow_other,
        "tried": tried,
        "base_config_fingerprint": config.fingerprint(),
        "region_model": model.describe(),
    }


def profile_text(result: dict[str, Any], note: str = "") -> str:
    """A TOML profile holding the settings ``tune`` chose, with how they scored."""
    start, best = result["start"], result["best"]
    lines = [
        "# A detector profile made by uapd tune: a challenger, not a default.",
        "# Chosen on clips with planted objects (uapd synth clip):",
        *[f"#   {clip}" for clip in result["clips"]],
        f"# Before: {start['objects_found']} of {start['objects']} planted objects found, "
        f"{start['other_tracks']} tracks of other things.",
        f"# After:  {best['objects_found']} of {best['objects']} planted objects found, "
        f"{best['other_tracks']} tracks of other things.",
        *[f"# {line}" for line in note.splitlines()],
        "[candidates]",
        *[f"{name} = {value}" for name, value in best["settings"].items()],
        "",
    ]
    return "\n".join(lines)
