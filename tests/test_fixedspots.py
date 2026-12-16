"""The memory of pixels that stay bright (uapd.fixedspots)."""

import dataclasses

import numpy as np

from uapd.config import CandidateConfig
from uapd.fixedspots import FixedSpots

CONFIG = dataclasses.replace(
    CandidateConfig(), fixed_every=30, fixed_frames=3600, fixed_share=0.5, fixed_excess=15
)


def sky(hot=(), shape=(120, 200)):
    value = np.full(shape, 6, np.uint8)
    for x, y in hot:
        value[y : y + 2, x : x + 2] = 70
    return value


def looks(memory, value, space, first, count, config=CONFIG):
    for i in range(count):
        memory.learn(value, space, first + i * config.fixed_every, config)


def test_a_pixel_bright_for_a_minute_becomes_fixed_and_one_bright_for_seconds_does_not():
    memory, space = FixedSpots(), np.full((120, 200), 255, np.uint8)
    looks(memory, sky([(50, 40)]), space, 0, 10)  # 5 seconds
    assert memory.check((50, 40, 2, 2)) is None
    looks(memory, sky([(50, 40)]), space, 300, 110)  # a minute in all
    assert memory.check((50, 40, 2, 2)) is not None
    assert memory.check((49, 38, 2, 2)) is not None  # within the radius
    assert memory.check((120, 80, 3, 3)) is None


def test_a_fixed_pixel_is_forgotten_when_it_goes_dark():
    memory, space = FixedSpots(), np.full((120, 200), 255, np.uint8)
    looks(memory, sky([(50, 40)]), space, 0, 120)
    assert memory.check((50, 40, 2, 2)) is not None
    looks(memory, sky(), space, 3600, 120)
    assert memory.check((50, 40, 2, 2)) is None
    assert memory.count() == 0


def test_only_the_searched_sky_is_learned_and_what_is_outside_keeps_its_share():
    memory = FixedSpots()
    space = np.zeros((120, 200), np.uint8)
    space[:, :100] = 255
    looks(memory, sky([(50, 40), (150, 40)]), space, 0, 120)
    assert memory.check((50, 40, 2, 2)) is not None
    assert memory.check((150, 40, 2, 2)) is None  # never in the searched sky
    space[:] = 0  # the station moves over everything
    looks(memory, sky(), space, 3600, 120)
    assert memory.check((50, 40, 2, 2)) is not None


def test_a_frame_is_looked_at_only_when_one_is_due():
    memory, space = FixedSpots(), np.full((120, 200), 255, np.uint8)
    assert memory.learn(sky(), space, 0, CONFIG)
    assert not memory.learn(sky(), space, 29, CONFIG)
    assert memory.learn(sky(), space, 30, CONFIG)


def test_a_wide_bright_area_is_not_fixed():
    # The limb of the Earth or a module is not above its own surroundings.
    memory, space = FixedSpots(), np.full((120, 200), 255, np.uint8)
    value = sky()
    value[60:, :] = 120
    looks(memory, value, space, 0, 120)
    assert memory.check((80, 90, 4, 4)) is None


def test_on_a_noisy_sky_a_pixel_must_stand_further_out_to_be_marked():
    rng = np.random.default_rng(1)
    space = np.full((120, 200), 255, np.uint8)
    quiet, noisy = FixedSpots(), FixedSpots()
    for i in range(120):
        calm = sky([(50, 40)])
        calm[40:42, 50:52] = 20  # 14 above a flat sky
        rough = np.clip(rng.normal(10, 8, (120, 200)), 0, 255).astype(np.uint8)
        rough[40:42, 50:52] = 24  # 14 above a sky whose noise is 8
        quiet.learn(calm, space, i * 30, dataclasses.replace(CONFIG, fixed_excess=8))
        noisy.learn(rough, space, i * 30, dataclasses.replace(CONFIG, fixed_excess=8))
    assert quiet.check((50, 40, 2, 2)) is not None
    assert noisy.check((50, 40, 2, 2)) is None
    assert noisy.count() == 0
