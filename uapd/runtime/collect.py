"""Data collection: short chunks of the feed, saved at intervals for labelling.

``uapd collect`` saves a few seconds of the feed every so often (5 seconds once
a minute unless told otherwise) below ``data/collected/chunks/<date>/``. Each
chunk is the feed's own video, copied without decoding or re-encoding (ffmpeg
``-c copy``), so nothing is lost and the collector costs almost no CPU beside a
running detector. A small data file beside each chunk says where and when it
came from.

It runs no model and makes no decisions. Choosing stills from the chunks and
labelling them is the Relabel page's work (``uapd.labels.stills``).

A video file can be given in place of the feed, for trying it out: chunk *n*
then starts ``n * every_seconds`` into the file.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uapd import __version__
from uapd.pipeline import PipelineError

CHUNKS_FOLDER = "chunks"
EVENT_PREFIX = "@uapd "  # the same marker as uapd.train.EVENT_PREFIX
SCHEMA_VERSION = 1
# The format the legacy app asks yt-dlp for, so chunks are what the detector sees.
STREAM_FORMAT = "bestvideo[height<=720]/best"
# How long ffmpeg may take beyond the chunk's own length before it is stopped.
GRACE_SECONDS = 45.0
# After this many chunks in a row have failed, give up.
MAX_FAILURES = 10


class CollectError(PipelineError):
    """Collection could not start or continue."""


@dataclass(frozen=True)
class CollectSettings:
    source: str
    out: Path
    chunk_seconds: float = 5.0
    every_seconds: float = 60.0
    # Stop after this many chunks (None = until stopped).
    max_chunks: int | None = None

    def validated(self) -> CollectSettings:
        if self.chunk_seconds <= 0:
            raise CollectError("chunk-seconds: must be above 0")
        if self.every_seconds < self.chunk_seconds:
            raise CollectError("every-seconds: must be at least chunk-seconds")
        if self.max_chunks is not None and self.max_chunks < 1:
            raise CollectError("max-chunks: at least 1")
        return self


def resolve_stream(source: str) -> str:
    """The address ffmpeg can read: a file as it is, a YouTube page through yt-dlp."""
    if Path(source).is_file():
        return source
    if shutil.which("yt-dlp") is None:
        raise CollectError("yt-dlp is not installed; it is needed to open the live feed")
    command = ["yt-dlp", "-f", STREAM_FORMAT, "-g", "--quiet", "--no-warnings", source]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise CollectError(f"yt-dlp took too long to open {source}") from None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        reason = done.stderr.strip().splitlines()[-1:] or ["no stream address returned"]
        raise CollectError(f"yt-dlp could not open {source}: {reason[0]}")
    return lines[0]


def chunk_command(
    stream: str, target: Path, seconds: float, start: float | None = None
) -> list[str]:
    """The ffmpeg command that copies ``seconds`` of ``stream`` into ``target``."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if start is not None:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", stream, "-t", f"{seconds:.3f}", "-an", "-c:v", "copy"]
    return [*command, "-movflags", "+faststart", "-f", "mp4", str(target)]


def probe(path: Path) -> dict[str, Any] | None:
    """Frame count, rate and size of a video file, or None if it cannot be read."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            return None
        frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames < 1 or not video.read()[0]:
            return None
        return {
            "frames": frames,
            "fps": round(float(video.get(cv2.CAP_PROP_FPS)), 3),
            "width": int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        video.release()


def _run_ffmpeg(command: list[str], timeout: float) -> str | None:
    """Run ffmpeg; returns None when it worked, otherwise why it did not."""
    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    try:
        _, errors = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return "ffmpeg did not finish in time"
    except BaseException:  # stopped by the person: do not leave ffmpeg running
        process.kill()
        process.communicate()
        raise
    if process.returncode != 0:
        return (errors.strip().splitlines() or [f"ffmpeg exit code {process.returncode}"])[-1]
    return None


def _commit() -> str | None:
    from uapd.eval.headless import _git_commit

    return _git_commit()


class Collector:
    """Saves one chunk at a time. ``run`` is the loop; the rest can be driven by tests."""

    def __init__(
        self,
        settings: CollectSettings,
        log: Callable[[str], None] = print,
        event: Callable[[dict[str, Any]], None] | None = None,
        resolve: Callable[[str], str] = resolve_stream,
        run_ffmpeg: Callable[[list[str], float], str | None] = _run_ffmpeg,
        clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    ):
        self.settings = settings.validated()
        self.log = log
        self.event = event or (lambda _data: None)
        self._resolve = resolve
        self._run_ffmpeg = run_ffmpeg
        self._clock = clock
        self._stream: str | None = None
        self.is_file = Path(settings.source).is_file()
        self.saved: list[Path] = []
        self._commit = _commit()

    def save_chunk(self, number: int) -> Path | None:
        """Save chunk ``number`` (from 0). Returns its path, or None if it failed."""
        s = self.settings
        started = self._clock()
        folder = s.out / CHUNKS_FOLDER / started.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stamp, copy = started.strftime("%Y%m%d-%H%M%S"), 1
        target = folder / f"{stamp}.mp4"
        while target.exists():  # two chunks in one second: only when reading a file
            copy += 1
            target = folder / f"{stamp}-{copy}.mp4"
        part = target.with_suffix(".mp4.part")
        # The address of a live stream stops working after some hours: ask again
        # once when a chunk fails.
        for attempt in (1, 2):
            if self._stream is None:
                self._stream = self._resolve(s.source)
            start = number * s.every_seconds if self.is_file else None
            command = chunk_command(self._stream, part, s.chunk_seconds, start)
            problem = self._run_ffmpeg(command, s.chunk_seconds + GRACE_SECONDS)
            found = probe(part) if problem is None and part.is_file() else None
            if found is not None:
                break
            part.unlink(missing_ok=True)
            problem = problem or "no video came through"
            if self.is_file:
                self.log("No more video in the file.")
                return None
            if attempt == 2:
                self.log(f"Chunk not saved: {problem}")
                return None
            self._stream = None
        part.replace(target)
        record = {
            "schema_version": SCHEMA_VERSION,
            "source": s.source,
            "started": started.isoformat(timespec="seconds"),
            "seconds_asked": s.chunk_seconds,
            "every_seconds": s.every_seconds,
            **found,
            "seconds": round(found["frames"] / found["fps"], 2) if found["fps"] else None,
            "copied_without_reencoding": True,
            "uapd_version": __version__,
            "commit": self._commit,
        }
        if start is not None:
            record["offset_in_source"] = start
        with open(target.with_suffix(".json"), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)
            fh.write("\n")
        self.saved.append(target)
        self.log(
            f"Chunk saved: {target} ({found['frames']} frames, {record['seconds']} s, "
            f"{found['width']}x{found['height']})"
        )
        self.event({"event": "chunk", "path": str(target), "count": len(self.saved), **found})
        return target

    def run(self, sleep: Callable[[float], None] = time.sleep) -> int:
        """Collect until stopped, the file ends or ``max_chunks`` is reached."""
        s = self.settings
        if shutil.which("ffmpeg") is None:
            raise CollectError("ffmpeg is not installed; it is needed to save chunks")
        self._stream = self._resolve(s.source)  # fail now if the source cannot be opened
        self.log(
            f"Collecting {s.chunk_seconds:g} s every {s.every_seconds:g} s from {s.source} "
            f"into {s.out / CHUNKS_FOLDER}"
        )
        failures, number = 0, 0
        due = time.monotonic()
        while s.max_chunks is None or len(self.saved) < s.max_chunks:
            saved = self.save_chunk(number)
            number += 1
            if saved is None:
                if self.is_file:
                    break  # past the end of the file
                failures += 1
                if failures >= MAX_FAILURES:
                    raise CollectError(f"{failures} chunks in a row failed; giving up")
            else:
                failures = 0
            if s.max_chunks is not None and len(self.saved) >= s.max_chunks:
                break
            due += s.every_seconds
            if self.is_file:
                continue  # a file is not live: no need to wait for it
            while (wait := due - time.monotonic()) > 0:
                sleep(min(wait, 0.5))
        self.log(f"Collected {len(self.saved)} chunk(s).")
        return len(self.saved)


def run_collect(settings: CollectSettings, machine: bool = False) -> int:
    """The ``uapd collect`` command. Returns the number of chunks saved."""

    def log(text: str) -> None:
        print(text, flush=True)

    def event(data: dict[str, Any]) -> None:
        if machine:
            print(EVENT_PREFIX + json.dumps(data, default=str), flush=True)

    def stop(_signal: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    # The app stops its jobs with a terminate signal; end the same way as ctrl-c,
    # so ffmpeg is stopped and no half-written chunk is left behind.
    previous = signal.signal(signal.SIGTERM, stop)
    collector = Collector(settings, log, event)
    try:
        return collector.run()
    except KeyboardInterrupt:
        log(f"Stopped. Collected {len(collector.saved)} chunk(s).")
        return len(collector.saved)
    finally:
        signal.signal(signal.SIGTERM, previous)
        for part in (settings.out / CHUNKS_FOLDER).glob("*/*.mp4.part"):
            part.unlink(missing_ok=True)
