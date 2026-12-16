import numpy as np

from uapd.regions.fields import fill_fields


def _field(height=200, width=300):
    mask = np.zeros((height, width), bool)
    mask[20:180, 20:280] = True
    return mask


def test_a_hole_in_a_field_is_filled():
    earth = _field()
    earth[80:110, 100:140] = False  # a white cloud the model left out
    (out,) = fill_fields([earth], ["earth"], gap=9, space_hole_max=0.02)
    assert out[80:110, 100:140].all()
    assert out.sum() == _field().sum()


def test_a_narrow_cut_from_the_edge_is_closed_and_a_wide_bay_is_not():
    space = _field()
    space[20:120, 150:154] = False  # 4 px cut
    space[20:100, 200:260] = False  # 60 px bay
    (out,) = fill_fields([space], ["space"], gap=9, space_hole_max=0.02)
    assert out[22:120, 150:154].all()  # all but the rounded mouth
    assert not out[30:90, 210:250].any()


def test_a_small_hole_in_space_is_filled_and_a_large_one_kept():
    space = _field()
    space[50:62, 50:62] = False  # an object
    space[80:160, 100:220] = False  # 16 % of the frame
    (out,) = fill_fields([space], ["space"], gap=0, space_hole_max=0.02)
    assert out[50:62, 50:62].all()
    assert not out[80:160, 100:220].any()


def test_what_another_mask_covers_is_left_alone():
    iss = _field()
    iss[90:100, 60:240] = False  # space seen through the truss
    space = np.zeros_like(iss)
    space[90:100, 60:240] = True
    out = fill_fields([iss, space], ["iss", "space"], gap=15, space_hole_max=0.02)
    assert not out[0][90:100, 60:240].any()
    assert (out[1] == space).all()


def test_other_classes_and_empty_input_pass_through():
    flare = _field()
    flare[80:110, 100:140] = False
    (out,) = fill_fields([flare], ["lf"], gap=9, space_hole_max=0.02)
    assert (out == flare).all()
    assert fill_fields([], [], gap=9, space_hole_max=0.02) == []
