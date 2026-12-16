"""The pilot's parts that need no window: naming what is on show, and the client."""

import pytest

from uapd.app import pilot
from uapd.app.pilot import Item, PilotError, find


def _items():
    return [
        Item("Load", "button", None),
        Item("Folder OK (o)", "button", None),
        Item("lf", "slider", None),
        Item("frame", "slider", None),
        Item("Labelled frames", "tab", None, tab=0),
        Item("", "label", None),
    ]


def test_a_target_is_a_name_a_kind_and_name_or_part_of_a_name():
    listed = _items()
    assert find(listed, "load").name == "Load"
    assert find(listed, "slider:lf").name == "lf"
    assert find(listed, "Labelled").kind == "tab"
    # "frame" is a slider's whole name, though it is also part of the tab's.
    assert find(listed, "frame").kind == "slider"


def test_a_target_that_fits_nothing_or_several_things_is_refused():
    listed = [*_items(), Item("Load #2", "button", None)]
    with pytest.raises(PilotError, match="more than one"):
        find(listed, "loa")
    with pytest.raises(PilotError, match="nothing on show"):
        find(listed, "retrain")


def test_marking_a_folder_ok_is_left_to_the_person():
    assert "Folder OK (o)" in pilot.PERSON_ONLY_BUTTONS
    assert "o" in pilot.PERSON_ONLY_KEYS


def test_the_client_says_so_when_no_app_is_listening(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    answer = pilot.send({"action": "see"})
    assert answer["ok"] is False
    assert "uapd app --pilot" in answer["error"]
