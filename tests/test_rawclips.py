"""The feed's own frames of a capture, saved as a clip beside the collector's chunks."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np

from uapd.labels.stills import list_chunks
from uapd.runtime.rawclips import RawClips


class FakeWriter:
    made: list[FakeWriter] = []

    def __init__(self, path, width, height, fps):
        self.path, self.size, self.frames = path, (width, height), []
        FakeWriter.made.append(self)

    def write(self, frame):
        self.frames.append(int(frame[0, 0, 0]))

    def close(self):
        self.path.write_bytes(b"video")
        return True


def frame(value):
    return np.full((720, 1280, 3), value, np.uint8)


def clips(tmp_path):
    FakeWriter.made = []
    return RawClips(
        tmp_path / "chunks",
        60.0,
        buffer_frames=3,
        header={"source": "feed"},
        open_writer=FakeWriter,
        clock=lambda: datetime(2026, 12, 11, 15, 30, 5, tzinfo=UTC),
    )


def test_a_clip_has_the_frames_before_the_capture_and_those_during_it(tmp_path):
    raw = clips(tmp_path)
    for value in range(5):  # only the last three are kept
        picture = frame(value)
        raw.add(picture)
        picture[:] = 255  # the loop draws on its own frame afterwards
    target = raw.start(7)
    raw.add(frame(5))
    raw.add(frame(6))
    raw.stop()
    raw.add(frame(7))  # after the capture: not in the clip
    raw.close()

    assert target == tmp_path / "chunks" / "2026-12-11" / "20261211-153005-capture00007.mp4"
    assert FakeWriter.made[0].frames == [2, 3, 4, 5, 6]
    assert FakeWriter.made[0].size == (1280, 720)
    record = json.loads(target.with_suffix(".json").read_text())
    assert record["capture"] == "00007" and record["frames"] == 5
    assert record["source"] == "feed" and record["copied_without_reencoding"] is False
    # The Collected tab finds it with the collector's chunks.
    (chunk,) = list_chunks(tmp_path)
    assert chunk.clip == target and chunk.data["capture"] == "00007"


def test_a_discarded_capture_takes_its_clip_with_it(tmp_path):
    raw = clips(tmp_path)
    raw.add(frame(1))
    target = raw.start(8)
    raw.add(frame(2))
    raw.discard(8)
    assert not target.exists() and not target.with_suffix(".json").exists()
    assert raw.written == []
    raw.add(frame(3))
    assert raw.start(9) is not None  # the next capture gets its clip
    raw.close()
    assert len(raw.written) == 1
