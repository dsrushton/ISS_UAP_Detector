"""The Collected tab of the Relabel page: gather new footage and pick stills from it.

* Start and stop the collector (``uapd collect``, a child process like the other
  branches): it saves a few seconds of the feed every so often.
* Play a chunk, stop on a frame worth labelling and press Enter. That frame and
  its neighbours within about half a second become a new folder of stills
  (``uapd.labels.stills``). If the Detect page's model is there, it gives the
  stills their first labels (``uapd prelabel``, also a child process).
* The folder then opens in the Labelled frames tab, with "every frame of this
  folder" ticked: outlines are touched up by click, boxes are drawn by dragging,
  and each edit lands on the still and its neighbours alike.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

import cv2

from uapd.app.jobs import Job, collect_command, parse_line, prelabel_command
from uapd.app.relabel import PAD, PLAY_MS, Picture, resolve
from uapd.config import Config, ConfigError
from uapd.labels import LabelError
from uapd.labels.stills import Chunk, export_still, list_chunks, still_folder
from uapd.labels.store import LABELS_FILE

POLL_MS = 150
# The feed sends every camera frame twice, so every second frame is a new picture.
STILL_STEP = 2


class CollectedTab(ttk.Frame):
    def __init__(
        self, parent: tk.Misc, page: Any, frames_tab: Any, show_frames: Callable[[], None]
    ):
        super().__init__(parent, padding=PAD)
        self.page = page
        self.settings = page.settings
        self.frames_tab = frames_tab
        self.show_frames = show_frames
        self.chunks: list[Chunk] = []
        self.shown: list[Chunk] = []
        self.chunk: Chunk | None = None
        self.video: cv2.VideoCapture | None = None
        self.frames = 0
        self.position = 0
        self.playing = False
        self._timer: str | None = None
        self.job: Job | None = None  # the collector
        self.label_job: Job | None = None  # first labels for a new still
        self._pending: tuple[Path, int] | None = None
        self._label_lines: list[str] = []
        s = self.settings

        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Collected folder").pack(side="left")
        self.dir_var = tk.StringVar(value=s.collect_dir)
        entry = ttk.Entry(top, textvariable=self.dir_var)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<Return>", lambda _event: self.load_dir())
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(top, text="Load", command=self.load_dir).pack(side="left", padx=(6, 0))
        self.only_new = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Only without stills", variable=self.only_new, command=self.fill
        ).pack(side="left", padx=(12, 0))

        collect = ttk.Frame(self)
        collect.pack(fill="x", pady=(6, 0))
        ttk.Label(collect, text="Collect from").pack(side="left")
        self.source = tk.StringVar(value=s.collect_source)
        ttk.Entry(collect, textvariable=self.source).pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.chunk_seconds = tk.StringVar(value=s.collect_chunk_seconds)
        ttk.Entry(collect, textvariable=self.chunk_seconds, width=4).pack(side="left")
        ttk.Label(collect, text="seconds every").pack(side="left", padx=4)
        self.every_seconds = tk.StringVar(value=s.collect_every_seconds)
        ttk.Entry(collect, textvariable=self.every_seconds, width=5).pack(side="left")
        ttk.Label(collect, text="seconds").pack(side="left", padx=4)
        self.start_button = ttk.Button(collect, text="Start collecting", command=self.start)
        self.start_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(collect, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=4)
        self.collect_status = tk.StringVar(
            value="Not collecting. Leave the source empty for the live feed."
        )
        ttk.Label(self, textvariable=self.collect_status, style="Hint.TLabel").pack(anchor="w")

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(PAD, 0))
        left = ttk.Frame(body)
        self.listbox = tk.Listbox(left, width=30, exportselection=False, font="TkFixedFont")
        scroll = ttk.Scrollbar(left, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda _event: self.select())
        body.add(left, weight=0)

        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.picture = Picture(right)
        self.picture.pack(fill="both", expand=True)
        self.info = tk.StringVar(value="Load a folder of collected chunks.")
        ttk.Label(right, textvariable=self.info, wraplength=900, justify="left").pack(
            anchor="w", pady=(4, 0)
        )
        self.slider = ttk.Scale(right, from_=0, to=0, command=self._slide)
        self.slider.pack(fill="x", pady=4)
        controls = ttk.Frame(right)
        controls.pack(fill="x")
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle_play, width=8)
        self.play_button.pack(side="left")
        ttk.Button(controls, text="Restart", command=lambda: self.seek(0)).pack(side="left", padx=4)
        self.label_button = ttk.Button(
            controls, text="Label this still (Enter)", command=self.label_still
        )
        self.label_button.pack(side="right")
        ttk.Label(controls, text="seconds of frames").pack(side="right", padx=4)
        self.spread = tk.StringVar(value=s.still_spread_seconds)
        ttk.Entry(controls, textvariable=self.spread, width=5).pack(side="right")
        ttk.Label(controls, text="spread over").pack(side="right", padx=4)
        self.prelabel = tk.BooleanVar(value=s.prelabel)
        ttk.Checkbutton(
            controls, text="First labels from the Detect model", variable=self.prelabel
        ).pack(side="right", padx=(0, 12))

        self.summary = tk.StringVar()
        ttk.Label(self, textvariable=self.summary, style="Hint.TLabel").pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(
            self,
            text="Keys: space = play or pause, left/right = step a frame (shift = 10), "
            "up/down = chunk, Enter = label the frame shown. The frame and its neighbours "
            "become a folder of stills, which opens in Labelled frames for touching up.",
            style="Hint.TLabel",
            wraplength=1000,
            justify="left",
        ).pack(anchor="w")

    # --- settings and folders -----------------------------------------------------------

    def collect(self) -> None:
        """Copy the form into the settings."""
        s = self.settings
        s.collect_dir = self.dir_var.get()
        s.collect_source = self.source.get()
        s.collect_chunk_seconds = self.chunk_seconds.get()
        s.collect_every_seconds = self.every_seconds.get()
        s.still_spread_seconds = self.spread.get()
        s.prelabel = bool(self.prelabel.get())

    def root_folder(self) -> Path:
        return resolve(self.dir_var.get())

    def browse(self) -> None:
        chosen = filedialog.askdirectory(initialdir=str(self.root_folder()))
        if chosen:
            self.dir_var.set(chosen)
            self.load_dir()

    def load_dir(self) -> None:
        self.collect()
        self.chunks = list_chunks(self.root_folder())
        self.fill()

    def fill(self, keep: bool = False) -> None:
        """Fill the list. With ``keep`` the chunk being shown stays as it is."""
        current = self.chunk.clip if (keep and self.chunk is not None) else None
        self.shown = [c for c in self.chunks if not (self.only_new.get() and c.stills)]
        self.listbox.delete(0, "end")
        for chunk in self.shown:
            self.listbox.insert("end", self._row(chunk))
        stills = sum(len(c.stills) for c in self.chunks)
        self.summary.set(f"{len(self.chunks)} chunks, {stills} stills taken from them.")
        row = next((i for i, c in enumerate(self.shown) if c.clip == current), None)
        if row is not None:
            self.chunk = self.shown[row]
            self.listbox.selection_set(row)
        elif self.shown:
            self.listbox.selection_set(0)
            self.select()
        else:
            self.close_video()
            self.picture.show(None)
            self.info.set(
                "No chunks here yet. Start collecting above; the first chunk arrives in a "
                "few seconds."
            )

    def _row(self, chunk: Chunk) -> str:
        count = len(chunk.stills)
        return f"{chunk.name:<16} {f'{count} still' + ('s' if count > 1 else '') if count else ''}"

    def select(self) -> None:
        chosen = self.listbox.curselection()
        if not chosen:
            return
        chunk = self.shown[chosen[0]]
        if self.chunk is not None and chunk.clip == self.chunk.clip and self.video is not None:
            return
        self.close_video()
        self.chunk = chunk
        self.video = cv2.VideoCapture(str(chunk.clip))
        self.frames = max(int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.slider.configure(to=self.frames - 1)
        self.seek(0)
        self.set_playing(True)

    def _describe(self) -> None:
        if self.chunk is None:
            return
        self.info.set(
            f"{self.chunk.clip.name}: {self.chunk.describe()}   "
            f"frame {self.position + 1} of {self.frames}"
        )

    def move(self, delta: int) -> None:
        if not self.shown:
            return
        chosen = self.listbox.curselection()
        row = min(max((chosen[0] if chosen else 0) + delta, 0), len(self.shown) - 1)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(row)
        self.listbox.see(row)
        self.select()

    # --- playback -----------------------------------------------------------------------

    def close_video(self) -> None:
        self.set_playing(False)
        if self.video is not None:
            self.video.release()
        self.video, self.chunk = None, None

    def read(self) -> bool:
        if self.video is None:
            return False
        ok, frame = self.video.read()
        if not ok:
            return False
        self.position = int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.picture.show(frame)
        self.slider.set(self.position)
        self._describe()
        return True

    def seek(self, frame: int) -> None:
        if self.video is None:
            return
        self.video.set(cv2.CAP_PROP_POS_FRAMES, min(max(frame, 0), self.frames - 1))
        self.read()

    def _slide(self, value: str) -> None:
        if self.video is not None and abs(float(value) - self.position) >= 1:
            self.seek(round(float(value)))

    def set_playing(self, playing: bool) -> None:
        self.playing = playing
        self.play_button.configure(text="Pause" if playing else "Play")
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        if playing:
            self._timer = self.after(PLAY_MS, self._tick)

    def toggle_play(self) -> None:
        if self.video is None:
            return
        if not self.playing and self.position >= self.frames - 1:
            self.seek(0)
        self.set_playing(not self.playing)

    def _tick(self) -> None:
        self._timer = None
        if not self.playing or not self.winfo_viewable() or not self.read():
            self.set_playing(False)
            return
        self._timer = self.after(PLAY_MS, self._tick)

    # --- the collector ------------------------------------------------------------------

    def start(self) -> None:
        if self.job is not None:
            return
        self.collect()
        self.settings.save()
        try:
            self.job = Job(collect_command(self.settings))
        except (OSError, ValueError) as exc:
            self.collect_status.set(f"Could not start: {exc}")
            return
        self.page.job = self.job  # so that closing the window asks first, and stops it
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.collect_status.set("Starting the collector...")
        self.after(POLL_MS, self._poll)

    def stop(self) -> None:
        if self.job is not None:
            self.job.stop()

    def _poll(self) -> None:
        if self.job is None:
            return
        lines, code = self.job.poll()
        arrived = False
        for line in lines:
            kind, value = parse_line(line)
            if kind == "event":
                arrived = arrived or value.get("event") == "chunk"
            elif value.strip():
                self.collect_status.set(value.strip())
        if arrived:
            self.chunks = list_chunks(self.root_folder())
            self.fill(keep=True)
        if code is None:
            self.after(POLL_MS, self._poll)
            return
        self.job = None
        self.page.job = None
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if code != 0:
            self.collect_status.set(f"Collector ended: {self.collect_status.get()}")

    # --- stills -------------------------------------------------------------------------

    def label_still(self) -> None:
        if self.chunk is None or self.label_job is not None:
            return
        self.set_playing(False)
        self.collect()
        try:
            spread = float(self.spread.get())
            if spread < 0:
                raise ValueError
        except ValueError:
            self.info.set(f"The spread is not a number of seconds: {self.spread.get()!r}")
            return
        try:
            profile = self.settings.profile.strip()
            frame_config = (Config.load(resolve(profile)) if profile else Config()).frame
        except (ConfigError, OSError) as exc:
            self.info.set(f"Could not read the Detect page's settings profile: {exc}")
            return
        root, clip, frame = self.root_folder(), self.chunk.clip, self.position
        existed = (still_folder(root, clip, frame) / LABELS_FILE).is_file()
        self.info.set(f"Taking frame {frame + 1} of {clip.name} and its neighbours...")
        self.update_idletasks()
        try:
            folder, index = export_still(
                clip,
                frame,
                root,
                spread,
                STILL_STEP,
                (frame_config.crop_left, frame_config.crop_right),
            )
        except (LabelError, OSError) as exc:
            self.info.set(f"Could not take that still: {exc}")
            return
        self.chunks = list_chunks(root)
        self.fill(keep=True)
        command = None
        if not existed and self.prelabel.get():
            command = prelabel_command(self.settings, folder)
        if command is None:
            note = (
                "This still was taken before; here it is as it was left."
                if existed
                else "No first labels: the Detect page's model weights are not there."
                if self.prelabel.get()
                else ""
            )
            self._open(folder, index, note)
            return
        try:
            self.label_job = Job(command)
        except OSError as exc:
            self._open(folder, index, f"Could not start the model for first labels: {exc}")
            return
        self._pending, self._label_lines = (folder, index), []
        self.label_button.configure(state="disabled")
        self.info.set(f"{folder.name}: the Detect model is making the first labels...")
        self.after(POLL_MS, self._poll_label)

    def _poll_label(self) -> None:
        if self.label_job is None or self._pending is None:
            return
        lines, code = self.label_job.poll()
        self._label_lines += [line.strip() for line in lines if line.strip()]
        if code is None:
            self.after(POLL_MS, self._poll_label)
            return
        (folder, index), self.label_job, self._pending = self._pending, None, None
        self.label_button.configure(state="normal")
        last = self._label_lines[-1] if self._label_lines else ""
        note = last if code == 0 else f"No first labels, the model did not run: {last}"
        self._describe()
        self._open(folder, index, note)

    def _open(self, folder: Path, index: int, note: str) -> None:
        self.frames_tab.open_folder(folder, index, whole_folder=True)
        if note:
            self.frames_tab.summary.set(note)
        self.show_frames()

    def key(self, name: str, shift: bool) -> None:
        if name == "space":
            self.toggle_play()
        elif name in ("Return", "KP_Enter"):
            self.label_still()
        elif name in ("Left", "Right"):
            self.set_playing(False)
            self.seek(self.position + (1 if name == "Right" else -1) * (10 if shift else 1))
        elif name in ("Up", "Down"):
            self.move(-1 if name == "Up" else 1)
