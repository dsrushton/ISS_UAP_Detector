"""The feed's own frames of each capture, saved where the collector's chunks are.

A capture in ``Detections/AVI`` is the detector's window: boxes, outlines and the
detector's view drawn in. To label what set a capture off, and train on it, the
picture is needed as it came: this keeps the last few seconds of feed frames and,
while a capture is recording, writes them and the frames that follow to
``data/collected/chunks/<date>/<time>-capture<number>.mp4`` with a data file
beside it, as ``uapd collect`` does for its chunks. The Collected tab of Relabel
lists them with the rest.

The frames are the whole feed frame, not cropped, so stills are cut from them as
from any chunk. They are encoded again (H.264, near lossless), unlike the
collector's chunks, and the data file says so. Encoding runs in its own thread:
the live loop only copies a frame and hands it over.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

SCHEMA_VERSION = 1


class Writer(Protocol):
    def write(self, frame: np.ndarray) -> None: ...

    def close(self) -> bool:
        """Finish the file. False when it could not be written."""
        ...


class FfmpegWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        self._process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps:.5f}", "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
                "-f", "mp4", str(path),
            ],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    def write(self, frame: np.ndarray) -> None:
        self._process.stdin.write(frame.tobytes())

    def close(self) -> bool:
        try:
            self._process.stdin.close()
        except OSError:
            pass
        return self._process.wait() == 0


def ffmpeg_writer(path: Path, width: int, height: int, fps: float) -> Writer:
    return FfmpegWriter(path, width, height, fps)


class RawClips:
    def __init__(
        self,
        folder: str | Path,
        fps: float,
        buffer_frames: int,
        header: dict[str, Any] | None = None,
        open_writer: Callable[[Path, int, int, float], Writer] = ffmpeg_writer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        """``folder`` is the chunks folder; ``header`` goes into every data file."""
        self.folder = Path(folder)
        self.fps = fps
        self.header = dict(header or {})
        self._open_writer = open_writer
        self._clock = clock
        self._recent: deque[np.ndarray] = deque(maxlen=max(int(buffer_frames), 1))
        self._queue: queue.SimpleQueue[np.ndarray | None] | None = None
        self._thread: threading.Thread | None = None
        self._clips: dict[int, Path] = {}  # capture number -> its clip
        self._threads: dict[int, threading.Thread] = {}
        self.written: list[Path] = []
        # Clips cut short when a run was force-stopped.
        for part in self.folder.glob("*/*-capture*.mp4.part"):
            part.unlink(missing_ok=True)

    def add(self, frame: np.ndarray) -> None:
        """One feed frame, as it came. It is copied: the caller may draw on its own."""
        kept = frame.copy()
        self._recent.append(kept)
        if self._queue is not None:
            self._queue.put(kept)

    def start(self, number: int) -> Path | None:
        """Begin the clip of capture ``number`` with the frames kept so far."""
        if self._queue is not None or not self._recent:
            return None
        started = self._clock()
        day = self.folder / started.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        target = day / f"{started.strftime('%Y%m%d-%H%M%S')}-capture{number:05d}.mp4"
        frames: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        for frame in self._recent:
            frames.put(frame)
        height, width = self._recent[-1].shape[:2]
        thread = threading.Thread(
            target=self._write,
            args=(frames, target, number, started, width, height),
            name="uapd-raw-clip",
            daemon=True,
        )
        self._queue, self._thread = frames, thread
        self._clips[number], self._threads[number] = target, thread
        thread.start()
        return target

    def stop(self) -> None:
        """End the clip being written, if any. The thread finishes the file."""
        if self._queue is not None:
            self._queue.put(None)
        self._queue = self._thread = None

    def discard(self, number: int) -> None:
        """Delete the clip of capture ``number`` (the capture was deleted too)."""
        target = self._clips.pop(number, None)
        thread = self._threads.pop(number, None)
        if target is None:
            return
        if self._thread is thread:
            self.stop()
        if thread is not None:
            thread.join(timeout=10)
        for path in (target, target.with_suffix(".json"), target.with_suffix(".mp4.part")):
            path.unlink(missing_ok=True)
        if target in self.written:
            self.written.remove(target)

    def close(self) -> None:
        self.stop()
        for thread in list(self._threads.values()):
            thread.join(timeout=10)

    def _write(
        self,
        frames: queue.SimpleQueue[np.ndarray | None],
        target: Path,
        number: int,
        started: datetime,
        width: int,
        height: int,
    ) -> None:
        part = target.with_suffix(".mp4.part")
        count = 0
        try:
            writer = self._open_writer(part, width, height, self.fps)
            while (frame := frames.get()) is not None:
                if frame.shape[:2] == (height, width):
                    writer.write(frame)
                    count += 1
            done = writer.close()
        except OSError as exc:
            print(f"Raw frames of capture {number:05d} not saved: {exc}")
            part.unlink(missing_ok=True)
            return
        if not done or not count:
            print(f"Raw frames of capture {number:05d} not saved")
            part.unlink(missing_ok=True)
            return
        part.replace(target)
        record = {
            "schema_version": SCHEMA_VERSION,
            **self.header,
            "started": started.isoformat(timespec="seconds"),
            "capture": f"{number:05d}",
            "frames": count,
            "fps": round(self.fps, 2),
            "width": width,
            "height": height,
            "seconds": round(count / self.fps, 2) if self.fps else None,
            "copied_without_reencoding": False,
        }
        with open(target.with_suffix(".json"), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)
            fh.write("\n")
        self.written.append(target)
        print(f"Saved raw frames of capture {number:05d} to {target}")


def available() -> bool:
    return shutil.which("ffmpeg") is not None
