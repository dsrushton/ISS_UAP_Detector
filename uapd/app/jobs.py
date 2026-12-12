"""What the app runs: command lines, saved settings and background processes.

No Tk here, so this is tested without a display. The app starts each branch as
its own ``python -m uapd ...`` process and only reads its output, so the window
never imports the detector or the trainer and one cannot break the other.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = Path.home() / ".uapd" / "app.json"
EVENT_PREFIX = "@uapd "  # the same marker as uapd.train.EVENT_PREFIX


@dataclass
class Settings:
    """What the forms held last time."""

    # Detect / broadcast
    source: str = ""  # empty = the live feed in the config
    weights: str = "best_map_model.pth"
    # Optional second model for lens flares, sun, panels, total darkness and no feed.
    second_weights: str = ""
    profile: str = ""
    restream: bool = False  # start the YouTube restream with the detector
    # Retrain
    data: list[str] = field(default_factory=list)
    train_out: str = "models"
    init: str = "coco"
    epochs: str = "12"
    batch_size: str = "8"
    learning_rate: str = "0.0001"
    compare: bool = True
    # "rcnn-boxes", "yolo-seg" or "yolo-boxes"; and an optional TOML file of training
    # settings (held-out folders, patience, image size), which the form's fields override.
    train_kind: str = "rcnn-boxes"
    train_config: str = ""
    # Relabel
    review_root: str = "data/masks-jan"
    captures_dir: str = "Detections/AVI"
    # Collecting chunks of the feed and taking stills from them (Relabel, Collected tab)
    collect_dir: str = "data/collected"
    collect_source: str = ""  # empty = the live feed in the config
    collect_chunk_seconds: str = "5"
    collect_every_seconds: str = "60"
    still_spread_seconds: str = "0.5"
    prelabel: bool = True

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> Settings:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        try:
            return cls(**known)
        except TypeError:
            return cls()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2)
        except OSError:
            pass  # remembering the form is a convenience


def _base() -> list[str]:
    return [sys.executable, "-m", "uapd"]


def detect_command(settings: Settings) -> list[str]:
    command = [*_base(), "run"]
    if settings.source.strip():
        command.append(settings.source.strip())
    command += ["--weights", settings.weights.strip()]
    if settings.second_weights.strip():
        command += ["--second-weights", settings.second_weights.strip()]
    if settings.profile.strip():
        command += ["--profile", settings.profile.strip()]
    if settings.restream:
        command.append("--restream")
    return command


def collect_command(settings: Settings) -> list[str]:
    """Raises ValueError with a message for the user when the form is not usable."""
    command = [*_base(), "collect"]
    if settings.collect_source.strip():
        command.append(settings.collect_source.strip())
    command += ["--out", settings.collect_dir.strip() or "data/collected"]
    for flag, text in (
        ("--chunk-seconds", settings.collect_chunk_seconds),
        ("--every-seconds", settings.collect_every_seconds),
    ):
        try:
            if float(text) <= 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{flag[2:]} is not a number above 0: {text!r}") from None
        command += [flag, text.strip()]
    return [*command, "--progress-json"]


def prelabel_command(
    settings: Settings,
    folder: str | Path,
    frames: list[str] | None = None,
    thresholds: dict[str, float] | None = None,
) -> list[str] | None:
    """The command that gives a folder of stills its first labels from the Detect
    page's model, or None when that model's weights are not there.

    ``frames`` labels only those frames; ``thresholds`` sets score thresholds by
    class for this pass.
    """
    weights = settings.weights.strip()
    if not weights or not (REPO_ROOT / weights).is_file():
        return None
    command = [*_base(), "prelabel", str(folder), "--weights", weights]
    second = settings.second_weights.strip()
    if second and (REPO_ROOT / second).is_file():
        command += ["--second-weights", second]
    if settings.profile.strip():
        command += ["--profile", settings.profile.strip()]
    for name in frames or ():
        command += ["--frame", name]
    for name, value in (thresholds or {}).items():
        command += ["--threshold", f"{name}={value:.2f}"]
    return command


def train_command(settings: Settings, check: bool = False) -> list[str]:
    """Raises ValueError with a message for the user when the form is not usable."""
    if not settings.data:
        raise ValueError("Add at least one folder of labelled frames.")
    command = [*_base(), "train", "--progress-json"]
    if settings.train_config.strip():
        command += ["--config", settings.train_config.strip()]
    if settings.train_kind.strip() not in ("", "rcnn-boxes"):
        # The box trainer is the default and is started exactly as before.
        command += ["--kind", settings.train_kind.strip()]
    for folder in settings.data:
        command += ["--data", folder]
    for flag, text, kind in (
        ("--epochs", settings.epochs, int),
        ("--batch-size", settings.batch_size, int),
        ("--lr", settings.learning_rate, float),
    ):
        try:
            kind(text)
        except ValueError:
            raise ValueError(f"{flag[2:]} is not a number: {text!r}") from None
        command += [flag, text.strip()]
    command += ["--init", settings.init.strip() or "coco"]
    if check:
        return [*command, "--check"]
    command += ["--out", settings.train_out.strip() or "models"]
    boxes = settings.train_kind.strip() in ("", "rcnn-boxes")
    if boxes and settings.compare and settings.weights.strip():
        if (REPO_ROOT / settings.weights.strip()).is_file():
            command += ["--baseline", settings.weights.strip()]
    return command


def parse_line(line: str) -> tuple[str, Any]:
    """("event", dict) for a progress line, otherwise ("text", the line)."""
    line = line.rstrip("\r\n")
    if line.startswith(EVENT_PREFIX):
        try:
            return "event", json.loads(line[len(EVENT_PREFIX) :])
        except ValueError:
            pass
    return "text", line


class Job:
    """A child process whose output lines are collected for the window to poll."""

    def __init__(self, command: list[str], cwd: Path = REPO_ROOT):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self.command = command
        self.lines: queue.Queue[str] = queue.Queue()
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._exit_code: int | None = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self._exit_code = self.process.wait()  # set only after every line is queued

    def poll(self) -> tuple[list[str], int | None]:
        """Lines printed since the last call, and the exit code once it has ended."""
        code = self._exit_code  # read before draining so no line is missed
        lines = []
        while True:
            try:
                lines.append(self.lines.get_nowait())
            except queue.Empty:
                break
        return lines, code

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
