from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from uapd.candidates import build_search_area, find_candidates
from uapd.config import CandidateConfig

SHAPE = (200, 300)  # height, width
WHOLE_FRAME = [(0.0, 0.0, 300.0, 200.0)]


# The gate values these tests were written against, so that a change of the
# defaults does not change what they test.
GATES = CandidateConfig(
    min_object_brightness=10, max_bg_brightness=23, min_contrast=23, top_margin=10
)


def _frame(*squares: tuple[int, int, int, int, int]) -> np.ndarray:
    """A black frame with filled rectangles (x, y, w, h, brightness)."""
    frame = np.zeros((*SHAPE, 3), np.uint8)
    for x, y, w, h, value in squares:
        frame[y : y + h, x : x + w] = value
    return frame


def _find(frame, config=None, space=WHOLE_FRAME, **kwargs):
    area = build_search_area(SHAPE, space)
    return find_candidates(frame, area, config or GATES, **kwargs)


def test_measurements_are_full_resolution_and_exact():
    found = _find(_frame((100, 80, 12, 8, 150)))
    (candidate,) = found.candidates
    assert candidate.accepted
    assert candidate.box == (100, 80, 12, 8)
    assert candidate.metrics == {
        "width": 12,
        "height": 8,
        "area": 96,
        "bbox_area": 96,
        "aspect_ratio": 1.5,
        "obj_brightness": 150.0,
        "peak_brightness": 150,
        "bg_brightness": 0.0,
        "contrast": 150.0,
        "top_distance": 80,
        "distance_lf": None,
        "distance_iss": None,
        "distance_panel": None,
    }


def test_smallest_configured_object_is_accepted():
    # 3x3 px is the configured minimum (min_dimension 3, min_area 9). V1 rejects it.
    (candidate,) = _find(_frame((100, 80, 3, 3, 150))).candidates
    assert candidate.accepted
    assert candidate.metrics["area"] == 9


def test_too_small_object_is_recorded_with_its_gates():
    (candidate,) = _find(_frame((100, 80, 2, 2, 150))).candidates
    assert candidate.failed == ("min_dimension", "min_area")
    assert candidate.metrics["width"] == 2
    assert candidate.metrics["obj_brightness"] == 150.0


def test_single_pixel_is_a_candidate():
    (candidate,) = _find(_frame((100, 80, 1, 1, 150))).candidates
    assert candidate.box == (100, 80, 1, 1)
    assert candidate.metrics["area"] == 1
    assert "min_dimension" in candidate.failed


def test_background_is_measured_around_the_object():
    # A faint glow (below the bright threshold) surrounds the object.
    frame = _frame((96, 76, 18, 18, 9), (100, 80, 10, 10, 30))
    (candidate,) = _find(frame).candidates
    assert candidate.metrics["bg_brightness"] == 9.0
    assert candidate.metrics["contrast"] == 21.0
    assert candidate.failed == ("contrast",)


@pytest.mark.parametrize(
    ("square", "gate"),
    [
        ((100, 80, 120, 10, 150), "max_size"),
        ((100, 80, 10, 10, 230), "max_brightness"),
    ],
)
def test_gates(square, gate):
    (candidate,) = _find(_frame(square)).candidates
    assert candidate.failed == (gate,)


def test_aspect_ratio_gate():
    config = dataclasses.replace(GATES, max_aspect_ratio=3.0)
    (candidate,) = _find(_frame((100, 80, 40, 8, 150)), config).candidates
    assert candidate.failed == ("aspect_ratio",)


def test_nearness_to_the_edge_of_space_rejects_nothing():
    space = [(50.0, 50.0, 250.0, 150.0)]
    near = _find(_frame((52, 90, 10, 10, 150)), space=space).candidates[0]
    assert near.accepted and "border_distance" not in near.metrics
    # Nor nearness to the left edge of the frame.
    assert _find(_frame((1, 90, 10, 10, 150))).candidates[0].accepted


def test_only_the_top_edge_of_the_frame_rejects():
    top = _find(_frame((100, 9, 10, 10, 150))).candidates[0]
    assert top.metrics["top_distance"] == 9
    assert top.failed == ("top_edge",)

    below = _find(_frame((100, 10, 10, 10, 150))).candidates[0]
    assert below.metrics["top_distance"] == 10
    assert below.accepted

    off = dataclasses.replace(GATES, top_margin=0)
    assert _find(_frame((100, 1, 10, 10, 150)), off).candidates[0].accepted


def test_objects_outside_space_are_not_candidates():
    space = [(0.0, 0.0, 140.0, 199.0)]
    assert _find(_frame((200, 80, 10, 10, 150)), space=space).candidates == []


def test_bright_area_reaching_the_edge_of_space_is_not_enclosed():
    # Like the Earth limb: bright from inside the space box to its boundary.
    space = [(0.0, 0.0, 140.0, 199.0)]
    assert _find(_frame((100, 0, 200, 200, 150)), space=space).candidates == []


def test_region_distances_and_overlap_gates():
    frame = _frame((100, 80, 10, 10, 150))
    regions = {
        "lf": [(105.0, 85.0, 130.0, 100.0)],
        "iss": [(105.0, 85.0, 130.0, 100.0)],
        "panel": [(120.0, 80.0, 140.0, 90.0)],
    }
    (candidate,) = _find(frame, region_boxes=regions).candidates
    assert candidate.metrics["distance_lf"] == 0.0
    assert candidate.metrics["distance_iss"] == 0.0
    assert candidate.metrics["distance_panel"] == 10.0
    # filter_iss is off by default, so the ISS overlap is measured but not a gate.
    assert candidate.failed == ("overlap_lf",)


def test_avoid_boxes():
    frame = _frame((100, 80, 10, 10, 150))
    hit = _find(frame, avoid_boxes=[(90.0, 70.0, 101.0, 81.0)]).candidates[0]
    assert hit.failed == ("avoid_box",)
    # Sharing an edge is not an overlap.
    miss = _find(frame, avoid_boxes=[(90.0, 70.0, 100.0, 80.0)]).candidates[0]
    assert miss.accepted


MEASURE_FAINT = dataclasses.replace(GATES, measure_faint=True)


def test_every_failed_gate_is_listed():
    (candidate,) = _find(_frame((90, 1, 2, 2, 20)), MEASURE_FAINT).candidates
    assert candidate.failed == ("min_dimension", "min_area", "contrast", "top_edge")


def test_faint_candidates_are_counted_not_measured():
    # Peak brightness 20 is below min_contrast (23), so the contrast gate must fail.
    frame = _frame((100, 80, 10, 10, 20), (150, 80, 1, 1, 12), (200, 80, 10, 10, 150))
    found = _find(frame)
    assert found.found == 3
    assert found.faint == 2
    assert [c.box for c in found.candidates] == [(200, 80, 10, 10)]
    assert not found.truncated

    measured = _find(frame, MEASURE_FAINT)
    assert measured.faint == 0
    assert [c.failed for c in measured.candidates] == [
        ("contrast",),
        ("min_dimension", "min_area", "contrast"),
        (),
    ]


def test_bright_enough_candidates_are_never_set_aside():
    # Peak 23 could still pass, so it is measured even though it then fails.
    found = _find(_frame((96, 76, 18, 18, 9), (100, 80, 10, 10, 23)))
    assert found.faint == 0
    assert found.candidates[0].failed == ("contrast",)


def test_candidate_limit_keeps_the_largest_and_reports_the_total():
    squares = [(20 + 30 * i, 80, 6 + i, 6 + i, 150) for i in range(6)]
    config = dataclasses.replace(GATES, max_candidates=4)
    found = _find(_frame(*squares), config)
    assert found.found == 6
    assert found.truncated
    assert [c.metrics["width"] for c in found.candidates] == [8, 9, 10, 11]


def test_order_is_stable_top_to_bottom():
    found = _find(_frame((200, 150, 8, 8, 150), (50, 20, 8, 8, 150), (20, 150, 8, 8, 150)))
    assert [c.box[:2] for c in found.candidates] == [(50, 20), (20, 150), (200, 150)]
    assert not found.truncated


def test_no_space_no_candidates():
    assert _find(_frame((100, 80, 10, 10, 150)), space=[]).candidates == []


def test_frame_must_match_the_search_area():
    area = build_search_area(SHAPE, WHOLE_FRAME)
    with pytest.raises(ValueError, match="search area"):
        find_candidates(np.zeros((100, 100, 3), np.uint8), area, GATES)


def test_search_area_follows_outlines_and_leaves_out_other_regions():
    triangle = [(0, 0), (100, 0), (0, 100)]
    area = build_search_area(
        (120, 160), [(120, 0, 160, 40)], [triangle], [[(0, 0), (30, 0), (0, 30)]]
    )
    assert area.mask[10, 130] == 255  # the box
    assert area.mask[50, 20] == 255  # inside the outline
    assert area.mask[90, 90] == 0  # inside the outline's bounding box, outside the outline
    assert area.mask[5, 5] == 0  # another region's shape, taken out of space


# --- the sky-noise gate -----------------------------------------------------------


def _noisy_frame(seed: int = 1) -> np.ndarray:
    """A night-side sky: every pixel 0 to 30, so few are "dark" at a threshold of 4."""
    rng = np.random.default_rng(seed)
    sky = rng.integers(0, 31, SHAPE, dtype=np.uint8)
    return np.repeat(sky[:, :, None], 3, axis=2)


def _with_point(frame: np.ndarray, x: int = 150, y: int = 100) -> np.ndarray:
    frame = frame.copy()
    frame[y : y + 5, x : x + 5] = 90
    frame[y + 1 : y + 4, x + 1 : x + 4] = 220
    return frame


NIGHT = dataclasses.replace(
    CandidateConfig(), dark_region_threshold=4, min_dimension=4, min_area=16
)
NIGHT_GATED = dataclasses.replace(NIGHT, noise_gate=True)


def test_sky_noise_is_measured_on_the_searched_sky_only():
    frame = _noisy_frame()
    frame[:, 150:] = 255  # not sky: outside the space box
    area = build_search_area(SHAPE, [(0.0, 0.0, 149.0, 200.0)])
    found = find_candidates(frame, area, NIGHT_GATED)
    noise = found.noise
    assert 14.5 < noise.median < 15.5
    assert 10 < noise.sigma < 13  # uniform 0..30: median distance 8, x 1.4826
    assert noise.dark_threshold == int(noise.median + noise.sigma)
    assert noise.peak_floor == noise.median + 15 * noise.sigma


def test_clean_sky_keeps_the_configured_dark_threshold():
    found = _find(_frame((100, 80, 10, 10, 150)), dataclasses.replace(GATES, noise_gate=True))
    assert found.noise.median < 0.01 and found.noise.sigma == 1.0
    assert found.noise.dark_threshold == GATES.dark_region_threshold
    assert [c.accepted for c in found.candidates] == [True]


def test_noise_gate_finds_the_point_a_fixed_dark_threshold_loses():
    frame = _with_point(_noisy_frame())
    near = lambda c: abs(c.box[0] - 150) < 6 and abs(c.box[1] - 100) < 6  # noqa: E731

    off = _find(frame, NIGHT)
    assert not [c for c in off.candidates if c.accepted and near(c)]
    assert off.noise is None and off.below_noise == 0

    on = _find(frame, NIGHT_GATED)
    accepted = [c for c in on.candidates if c.accepted]
    assert len(accepted) == 1 and near(accepted[0])
    assert accepted[0].metrics["peak_brightness"] == 220
    assert on.below_noise > 0  # the noise blobs, counted
    assert not on.truncated


def test_noise_gate_off_changes_nothing():
    frame = _with_point(_noisy_frame())
    plain = _find(frame, NIGHT)
    same = _find(frame, dataclasses.replace(NIGHT, noise_peak_sigmas=50.0, noise_dark_sigmas=9.0))
    assert [(c.box, c.failed) for c in plain.candidates] == [
        (c.box, c.failed) for c in same.candidates
    ]


def test_candidates_under_the_noise_floor_fail_the_sky_noise_gate_when_measured():
    config = dataclasses.replace(NIGHT_GATED, measure_faint=True)
    found = _find(_noisy_frame(), config)
    assert found.below_noise == 0
    assert found.candidates
    assert all("sky_noise" in c.failed for c in found.candidates)


def test_the_noise_floor_is_never_under_its_least_value():
    from uapd.candidates import sky_noise

    value = np.full((100, 200), 5, np.uint8)
    space = np.full((100, 200), 255, np.uint8)
    quiet = dataclasses.replace(CandidateConfig(), noise_gate=True)
    assert sky_noise(value, space, quiet).peak_floor == 5 + 15.0 * 1.0
    held = dataclasses.replace(quiet, noise_peak_min=80)
    assert sky_noise(value, space, held).peak_floor == 80
