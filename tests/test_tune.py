"""Choosing between settings on planted clips: more objects, not more of everything."""

from uapd.config import Config
from uapd.eval.tune import better, profile_text, with_candidates


def _result(objects_found, other_tracks, frames_found=100):
    return {
        "objects": 20,
        "objects_found": objects_found,
        "frames_found": frames_found,
        "other_tracks": other_tracks,
    }


def test_a_setting_is_better_only_without_more_tracks_of_other_things():
    best = _result(10, 1)
    assert better(_result(12, 1), best, most_other=1)
    assert not better(_result(15, 2), best, most_other=1)
    assert better(_result(15, 2), best, most_other=3)
    assert not better(_result(10, 1), best, most_other=1)
    assert better(_result(10, 0), best, most_other=1)  # as many objects, fewer other tracks


def test_settings_are_applied_to_a_copy_of_the_config():
    config = Config()
    changed = with_candidates(config, {"min_contrast": 15})
    assert changed.candidates.min_contrast == 15 and config.candidates.min_contrast == 10
    assert changed.fingerprint() != config.fingerprint()


def test_the_profile_says_how_the_settings_scored_and_loads(tmp_path):
    result = {
        "clips": ["a.mp4"],
        "start": {**_result(10, 1), "settings": {"min_contrast": 23}},
        "best": {**_result(12, 1), "settings": {"min_contrast": 18}},
    }
    path = tmp_path / "p.toml"
    path.write_text(profile_text(result))
    assert "10 of 20" in path.read_text() and "12 of 20" in path.read_text()
    assert Config.load(path).candidates.min_contrast == 18
