"""The Relabel page: look through labelled frames, saved captures and collected chunks.

Three tabs:

* Labelled frames - step through the frames of a label folder with its boxes and
  outlines drawn, mark the folder ok or rejected and flag single bad frames.
  The marks go to ``review.json`` in the folder (``uapd.labels.review``) and
  Retrain leaves rejected folders and flagged frames out. In an outlined folder
  (made by ``uapd masks``) a click outlines what is under the pointer and a
  right-click removes an outline, on one frame or the whole folder
  (``uapd.labels.edit``). The mask model for that is loaded on the first click.
  Dragging draws a box instead (lens flares and the like).
* Captures - play each saved capture and give the event one verdict, written
  beside the clip (``uapd.app.captures``).
* Collected - start and stop the collector, play the chunks it saves, and turn a
  frame into a folder of stills to label (``uapd.app.collected``).

Unlike the other pages this one works in the window's own process: it only reads
images and writes small JSON files. Pictures are handed to Tk as PPM data, so it
needs nothing beyond OpenCV.
"""

from __future__ import annotations

import subprocess
import threading
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

import cv2
import numpy as np

from uapd.app.captures import VERDICT_KEYS, VERDICTS, Capture, list_captures, write_verdict
from uapd.app.jobs import REPO_ROOT, prelabel_command
from uapd.app.thresholds import ThresholdSliders
from uapd.labels import (
    IMAGE_SUFFIXES,
    FolderLabels,
    LabelError,
    Sample,
    edit,
    find_label_folders,
    load_folder,
)
from uapd.labels.automask import REVIEW_FOLDER, draw_annotations, sam_point_masker
from uapd.labels.follow import carry_forward, extend_still
from uapd.labels.review import (
    VERDICT_DRAFT,
    VERDICT_OK,
    VERDICT_REJECT,
    Review,
    read_review,
    write_review,
)
from uapd.labels.stills import STILL_FILE

PAD = 8
MARK = {VERDICT_OK: "ok ", VERDICT_REJECT: "REJ", VERDICT_DRAFT: "new", None: "   "}
PLAY_MS = 33
EDIT_POLL_MS = 100
CLICK_CLASSES = ("earth", "space", "iss", "lf", "sun", "panel", "td", "nofeed")
# Classes that describe the whole frame: a click labels all of it, with no mask model.
WHOLE_FRAME_CLASSES = ("td", "nofeed")
# The pointer must move this far (screen pixels) with the button down to draw a box.
DRAG_PIXELS = 6
# The mask model for click edits; downloaded here the first time if it is missing.
SAM_WEIGHTS = REPO_ROOT / "data" / "sam2.1_s.pt"


def resolve(path: str) -> Path:
    """A path from a form: relative paths are relative to the repository."""
    chosen = Path(path.strip()).expanduser()
    return chosen if chosen.is_absolute() else REPO_ROOT / chosen


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """``image`` scaled to fit inside ``width`` x ``height``, keeping its shape."""
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(int(image.shape[1] * scale), 1), max(int(image.shape[0] * scale), 1))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def to_ppm(image: np.ndarray) -> bytes:
    """A BGR image as PPM bytes, which ``tk.PhotoImage`` reads without Pillow."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes()


def render_sample(sample: Any, outlines: bool, boxes: bool) -> np.ndarray:
    """A labelled frame as the viewer shows it."""
    image = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
    if image is None:
        image = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(image, "could not read image", (20, 180), 0, 0.8, (0, 0, 255), 2)
        return image
    shown = [
        a
        for a in sample.annotations
        if (outlines and a.kind == "polygon") or (boxes and a.kind != "polygon")
    ]
    return draw_annotations(image, shown) if shown else image


def label_folders(root: Path) -> list[Path]:
    """Label folders in or below ``root``, without the contact-sheet folder."""
    return [f for f in find_label_folders(root) if REVIEW_FOLDER not in f.parts]


PICTURES = "pictures only"


def has_pictures(folder: Path) -> bool:
    return folder.is_dir() and any(
        p.suffix.lower() in IMAGE_SUFFIXES for p in folder.iterdir() if p.is_file()
    )


def picture_folders(root: Path, labelled: list[Path]) -> list[Path]:
    """Folders of plain pictures worth listing: ``root`` itself when it holds
    pictures and no labels, and the contact-sheet folders directly below it."""
    found = []
    if root not in labelled and has_pictures(root):
        found.append(root)
    if root.is_dir():
        found += sorted(
            d
            for d in root.iterdir()
            if d.is_dir() and d.name.startswith(REVIEW_FOLDER) and has_pictures(d)
        )
    return found


def load_pictures(folder: Path) -> FolderLabels:
    """A folder of pictures as samples with no labels, so the viewer can show them."""
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return FolderLabels([Sample(p, (), group=str(folder)) for p in images], format=PICTURES)


class Picture(ttk.Frame):
    """A canvas that shows one image scaled to its own size."""

    def __init__(self, parent: tk.Misc):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, background="#111111", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._photo: tk.PhotoImage | None = None
        self._image: np.ndarray | None = None
        self._placed: tuple[float, int, int] | None = None  # scale, left, top
        self.canvas.bind("<Configure>", lambda _event: self.redraw())

    def image_point(self, x: int, y: int, clamp: bool = False) -> tuple[float, float] | None:
        """A canvas position as a position in the image shown, or None outside it.

        With ``clamp`` a position outside is moved to the nearest edge instead.
        """
        if self._image is None or self._placed is None:
            return None
        scale, left, top = self._placed
        px, py = (x - left) / scale, (y - top) / scale
        width, height = self._image.shape[1], self._image.shape[0]
        if clamp:
            return min(max(px, 0.0), width), min(max(py, 0.0), height)
        if not (0 <= px < width and 0 <= py < height):
            return None
        return px, py

    def canvas_point(self, px: float, py: float) -> tuple[int, int] | None:
        """A position in the image shown as a canvas position, or None outside it."""
        if self._image is None or self._placed is None:
            return None
        if not (0 <= px <= self._image.shape[1] and 0 <= py <= self._image.shape[0]):
            return None
        scale, left, top = self._placed
        return round(left + px * scale), round(top + py * scale)

    def rubber_band(self, start: tuple[int, int] | None, end: tuple[int, int] | None) -> None:
        """Show the box being drawn, in canvas positions; None takes it away."""
        self.canvas.delete("band")
        if start is not None and end is not None:
            self.canvas.create_rectangle(*start, *end, outline="#ffffff", dash=(4, 3), tags="band")

    def show(self, image: np.ndarray | None) -> None:
        self._image = image
        self.redraw()

    def redraw(self) -> None:
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self._image is None or width < 8 or height < 8:
            return
        shown = fit(self._image, width, height)
        left, top = (width - shown.shape[1]) // 2, (height - shown.shape[0]) // 2
        self._placed = (shown.shape[1] / self._image.shape[1], left, top)
        self._photo = tk.PhotoImage(data=to_ppm(shown), format="PPM")
        self.canvas.create_image(left, top, image=self._photo, anchor="nw")


class FramesTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, page: Any):
        super().__init__(parent, padding=PAD)
        self.page = page
        self.folders: list[Path] = []
        self.reviews: dict[Path, Review] = {}
        self._keep: str | None = None  # the frame to stay on when labels are reloaded
        self.labels: FolderLabels | None = None
        self.folder: Path | None = None
        self.index = 0
        self.busy = False
        self.plain: set[Path] = set()
        self._masker: Any = None
        self._work: dict[str, Any] = {}
        self._pressed: tuple[int, int] | None = None
        self._dragging = False
        self._relabel_again = False  # a slider was moved while an edit was running

        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Frames folder").pack(side="left")
        self.root_var = tk.StringVar(value=page.settings.review_root)
        entry = ttk.Entry(top, textvariable=self.root_var)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<Return>", lambda _event: self.load_root())
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(top, text="Load", command=self.load_root).pack(side="left", padx=(6, 0))

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(PAD, 0))
        left = ttk.Frame(body)
        self.listbox = tk.Listbox(left, width=44, exportselection=False, font="TkFixedFont")
        scroll = ttk.Scrollbar(left, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda _event: self.select_folder())
        self.listbox.pilot_name = "folders"  # names for uapd.app.pilot
        body.add(left, weight=0)

        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.picture = Picture(right)
        self.picture.pack(fill="both", expand=True)
        self.picture.canvas.pilot_name = "picture"
        self.picture.canvas.bind("<ButtonPress-1>", self.press)
        self.picture.canvas.bind("<B1-Motion>", self.drag)
        self.picture.canvas.bind("<ButtonRelease-1>", self.release)
        self.picture.canvas.bind("<Button-3>", lambda event: self.click(event, add=False))
        self.info = tk.StringVar(value="Load a folder of labelled frames.")
        info = ttk.Label(right, textvariable=self.info, wraplength=900, justify="left")
        info.pack(anchor="w", pady=(4, 0))
        info.pilot_name = "info"
        self.slider = ttk.Scale(right, from_=0, to=0, command=self._slide)
        self.slider.pack(fill="x", pady=4)
        self.slider.pilot_name = "frame"

        controls = ttk.Frame(right)
        controls.pack(fill="x")
        ttk.Button(controls, text="< Prev", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(controls, text="Next >", command=lambda: self.step(1)).pack(side="left", padx=4)
        self.outlines = tk.BooleanVar(value=True)
        self.boxes = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls, text="Outlines", variable=self.outlines, command=self.show_frame
        ).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(controls, text="Boxes", variable=self.boxes, command=self.show_frame).pack(
            side="left", padx=4
        )
        ttk.Button(
            controls, text="Reject folder (x)", command=lambda: self.mark(VERDICT_REJECT)
        ).pack(side="right")
        ttk.Button(controls, text="Folder OK (o)", command=lambda: self.mark(VERDICT_OK)).pack(
            side="right", padx=4
        )
        ttk.Button(controls, text="Flag frame (f)", command=self.flag_frame).pack(side="right")

        editing = ttk.Frame(right)
        editing.pack(fill="x", pady=(6, 0))
        ttk.Label(editing, text="Click to outline, or drag to box, what is there as").pack(
            side="left"
        )
        self.click_class = tk.StringVar(value=CLICK_CLASSES[0])
        choice = ttk.Combobox(
            editing, textvariable=self.click_class, values=CLICK_CLASSES, width=7, state="readonly"
        )
        choice.pack(side="left", padx=4)
        choice.pilot_name = "class"
        self.whole_folder = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            editing, text="on every frame of this folder", variable=self.whole_folder
        ).pack(side="left", padx=4)
        self.undo_button = ttk.Button(editing, text="Undo last edit (u)", command=self.undo_edit)
        self.undo_button.pack(side="right")
        ttk.Button(
            editing, text="Extend to following frames (e)", command=self.extend_forward
        ).pack(side="right", padx=4)
        ttk.Button(editing, text="Add the rest of the chunk (a)", command=self.add_chunk).pack(
            side="right"
        )
        auto = ttk.LabelFrame(right, text="Automatic labels for the frame shown", padding=4)
        auto.pack(fill="x", pady=(6, 0))
        self.sliders = ThresholdSliders(auto, lambda _number: self.relabel_frame(), columns=5)
        self.sliders.pack(side="left", anchor="nw")
        ttk.Label(
            auto,
            text="Sensitivity by class: higher and the Detect page's model labels more "
            "of it. Letting go of a slider labels this frame "
            "again (a few seconds); your "
            "own outlines and boxes are kept. Extend then puts the result on the frames "
            "after it.",
            style="Hint.TLabel",
            wraplength=250,
            justify="left",
        ).pack(side="right", anchor="ne")
        self.bind("<Map>", lambda _event: self.load_sliders(), add="+")
        ttk.Label(
            right,
            text="Right-click removes the outline or box under the pointer. In folders made "
            "by uapd masks the station (green) is whatever is left of its box after space and "
            "Earth: add the Earth or space it wrongly covers, or right-click a piece of it to "
            "erase that piece for good. "
            "td and nofeed label the whole frame with one click. "
            "Extend puts this frame's outlines on every frame after it, moved to follow the "
            "station; boxes on those frames stay as they are, and u undoes it. "
            "A new folder of stills holds half a second of its chunk: once the still is "
            "labelled, Add the rest of the chunk brings in the other frames of the five "
            "seconds, labelled from the still. "
            "Number keys 1 to 8 choose the class.",
            style="Hint.TLabel",
            wraplength=900,
            justify="left",
        ).pack(anchor="w")
        self.summary = tk.StringVar()
        ttk.Label(self, textvariable=self.summary, style="Hint.TLabel").pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(
            self,
            text="Keys: left/right = frame, shift+left/right = 10 frames, up/down = folder, "
            "space = hide or show the labels, o = folder ok, x = reject folder, f = flag frame, "
            "u = undo the last edit, e = extend this frame's outlines to the following frames, "
            "a = add the rest of the chunk to a folder of stills. "
            "Folders marked new are fresh stills: they are left out of "
            "training until marked ok.",
            style="Hint.TLabel",
            wraplength=1000,
            justify="left",
        ).pack(anchor="w")

    # --- folders ------------------------------------------------------------------------

    def browse(self) -> None:
        chosen = filedialog.askdirectory(initialdir=str(resolve(self.root_var.get())))
        if chosen:
            self.root_var.set(chosen)
            self.load_root()

    def load_root(self) -> None:
        root = resolve(self.root_var.get())
        note = ""
        # A contact-sheet folder was chosen: the frames themselves, which are what
        # can be marked and edited, are in the folder above it.
        if root.name.startswith(REVIEW_FOLDER) and root.parent.is_dir():
            try:
                above = label_folders(root.parent)
            except LabelError:
                above = []
            if above:
                note = (
                    f"{root.name} only holds contact sheets (12 sample frames of each clip "
                    "side by side). Showing the frames themselves instead; the sheets are at "
                    "the bottom of the list."
                )
                root = root.parent
                self.root_var.set(str(root))
        self.page.settings.review_root = self.root_var.get()
        try:
            self.folders = label_folders(root)
        except LabelError as exc:
            self.folders = []
            self.info.set(str(exc))
        # Folders of plain pictures (contact sheets, or a folder with no labels at
        # all) are listed too, so they can be looked through here.
        self.plain = set(picture_folders(root, self.folders))
        self.folders += sorted(self.plain)
        self.root = root
        self.reviews = {folder: read_review(folder) for folder in self.folders}
        self.listbox.delete(0, "end")
        for folder in self.folders:
            self.listbox.insert("end", self._row(folder))
        self.labels, self.folder = None, None
        self.picture.show(None)
        if self.folders:
            self.listbox.selection_set(0)
            self.select_folder()
        elif root.is_dir():
            self.info.set(f"No labelled frames or pictures in {root}.")
        else:
            self.info.set(f"There is no folder {root}.")
        if note:
            self.summary.set(note)
            return
        self._summarise()

    def _row(self, folder: Path) -> str:
        review = self.reviews[folder]
        try:
            name = str(folder.relative_to(self.root))
        except ValueError:
            name = folder.name
        if folder in self.plain:
            return f"    {name if name != '.' else folder.name}  (pictures)"
        flagged = f" ({len(review.bad_frames)} flagged)" if review.bad_frames else ""
        return f"{MARK[review.verdict]} {name}{flagged}"

    def _refresh_row(self, folder: Path) -> None:
        row = self.folders.index(folder)
        self.listbox.delete(row)
        self.listbox.insert(row, self._row(folder))
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(row)
        self._summarise()

    def _summarise(self) -> None:
        verdicts = [r.verdict for f, r in self.reviews.items() if f not in self.plain]
        self.summary.set(
            f"{len(verdicts)} folders: {verdicts.count(VERDICT_OK)} ok, "
            f"{verdicts.count(VERDICT_REJECT)} rejected, {verdicts.count(VERDICT_DRAFT)} new, "
            f"{verdicts.count(None)} not looked at. "
            "Retrain leaves out rejected and new folders and flagged frames."
        )

    def select_folder(self) -> None:
        chosen = self.listbox.curselection()
        if not chosen:
            return
        folder = self.folders[chosen[0]]
        if folder == self.folder:
            return
        if self.busy:  # an edit is running on the folder shown; stay on it
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(self.folders.index(self.folder))
            return
        try:
            self.labels = load_pictures(folder) if folder in self.plain else load_folder(folder)
        except (LabelError, OSError) as exc:
            self.labels = None
            self.info.set(str(exc))
            self.picture.show(None)
            return
        self.folder, self.index = folder, 0
        self.slider.configure(to=max(len(self.labels.samples) - 1, 0))
        self.show_frame()

    def open_folder(self, folder: Path, index: int = 0, whole_folder: bool = True) -> None:
        """Show ``folder`` (a folder of stills just made) at frame ``index``."""
        self.root_var.set(str(folder.parent))
        self.load_root()
        if folder not in self.folders:
            return
        row = self.folders.index(folder)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(row)
        self.listbox.see(row)
        self.select_folder()
        if self.labels is not None and self.labels.samples:
            self.index = min(max(index, 0), len(self.labels.samples) - 1)
            self.whole_folder.set(whole_folder)
            self.show_frame()

    def move_folder(self, delta: int) -> None:
        if not self.folders:
            return
        chosen = self.listbox.curselection()
        row = min(max((chosen[0] if chosen else 0) + delta, 0), len(self.folders) - 1)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(row)
        self.listbox.see(row)
        self.select_folder()

    # --- frames -------------------------------------------------------------------------

    def step(self, delta: int) -> None:
        if self.labels is None or not self.labels.samples:
            return
        self.index = min(max(self.index + delta, 0), len(self.labels.samples) - 1)
        self.show_frame()

    def _slide(self, value: str) -> None:
        if self.labels is None:
            return
        index = round(float(value))
        if index != self.index:
            self.index = index
            self.show_frame(move_slider=False)

    def toggle_labels(self) -> None:
        on = not (self.outlines.get() or self.boxes.get())
        self.outlines.set(on)
        self.boxes.set(on)
        self.show_frame()

    def show_frame(self, move_slider: bool = True) -> None:
        if self.labels is None or self.folder is None or not self.labels.samples:
            return
        sample = self.labels.samples[self.index]
        self.picture.show(render_sample(sample, self.outlines.get(), self.boxes.get()))
        if move_slider:
            self.slider.set(self.index)
        counts: dict[str, int] = {}
        for a in sample.annotations:
            key = f"{a.label} {'outline' if a.kind == 'polygon' else 'box'}"
            counts[key] = counts.get(key, 0) + 1
        listed = ", ".join(f"{n} {name}" for name, n in sorted(counts.items())) or "no labels"
        flagged = (
            "  FLAGGED AS BAD" if sample.image.name in self.reviews[self.folder].bad_frames else ""
        )
        self.info.set(
            f"{sample.image.name}   frame {self.index + 1} of {len(self.labels.samples)}   "
            f"({self.labels.format}){flagged}\n{listed}"
        )

    # --- click edits --------------------------------------------------------------------

    def press(self, event: Any) -> None:
        self._pressed, self._dragging = (event.x, event.y), False

    def drag(self, event: Any) -> None:
        if self._pressed is None or self.busy:
            return
        far = max(abs(event.x - self._pressed[0]), abs(event.y - self._pressed[1]))
        if far >= DRAG_PIXELS:
            self._dragging = True
        if self._dragging:
            self.picture.rubber_band(self._pressed, (event.x, event.y))

    def release(self, event: Any) -> None:
        start, dragged = self._pressed, self._dragging
        self._pressed, self._dragging = None, False
        self.picture.rubber_band(None, None)
        if start is None:
            return
        if not dragged:
            self.click(event, add=True)
            return
        first = self.picture.image_point(*start, clamp=True)
        second = self.picture.image_point(event.x, event.y, clamp=True)
        if first is not None and second is not None:
            self.draw_box((*first, *second))

    def editable(self) -> bool:
        """Whether the folder shown can be edited; says why not when it cannot."""
        if self.busy or self.labels is None or self.folder is None or not self.labels.samples:
            return False
        if self.labels.format != "labels-json":
            self.info.set(
                "This folder holds pictures only (contact sheets), so there is nothing to "
                "edit here. Choose one of the clip folders higher in the list."
                if self.labels.format == PICTURES
                else "These labels are the originals and are not edited here. "
                "Make an outlined copy with uapd masks, and edit that."
            )
            return False
        return True

    def draw_box(self, box: tuple[float, float, float, float] | None) -> None:
        """Label ``box`` (None = the whole frame) with the chosen class."""
        if not self.editable():
            return
        sample = self.labels.samples[self.index]
        label = self.click_class.get()
        frames = None if self.whole_folder.get() else [sample.image.name]
        where = "every frame of this folder" if frames is None else sample.image.name
        folder = self.folder
        self.info.set(f"Adding a {label} box on {where}...")

        def work(progress: Any) -> str:
            done = edit.add_box(folder, label, box, frames, progress)
            what = f"{label} for the whole frame" if box is None else f"a {label} box"
            return f"Added {what} on {done} frame(s)." if done else "That box is too small."

        self.run_edit(work)

    def click(self, event: Any, add: bool) -> None:
        if self.busy or self.labels is None or self.folder is None or not self.labels.samples:
            return
        point = self.picture.image_point(event.x, event.y)
        if point is None or not self.editable():
            return
        sample = self.labels.samples[self.index]
        label = self.click_class.get()
        frames = None if self.whole_folder.get() else [sample.image.name]
        where = "every frame of this folder" if frames is None else sample.image.name
        folder = self.folder

        if add and label in WHOLE_FRAME_CLASSES:
            self.draw_box(None)
            return
        if add:
            self.info.set(f"Outlining {label} at {point[0]:.0f}, {point[1]:.0f} on {where}...")

            def work(progress: Any) -> str:
                if self._masker is None:
                    SAM_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
                    self._masker = sam_point_masker(str(SAM_WEIGHTS))
                done = edit.add_outline(folder, label, point, self._masker, frames, progress)
                return f"Added {label} on {done} frame(s)." if done else "Nothing was found there."

        else:
            found = edit.annotation_at(sample, point)
            if found is None:
                self.info.set("Nothing to remove there: no outline or box is under the pointer.")
                return
            what = "outline" if found.kind == "polygon" else "box"
            self.info.set(f"Removing the {found.label} {what} on {where}...")

            def work(progress: Any) -> str:
                done = edit.remove_at(folder, point, found.label, found.kind, frames, progress)
                return f"Removed the {found.label} {what} on {done} frame(s)."

        self.run_edit(work)

    def add_chunk(self) -> None:
        """Bring the rest of the chunk into a folder of stills, labelled from the still."""
        if not self.editable():
            return
        folder = self.folder
        if not (folder / STILL_FILE).is_file():
            self.info.set(
                "This folder was not made from a collected chunk, so there are no more "
                "frames to add. Use Extend to following frames to carry labels along it."
            )
            return
        self._keep = self.labels.samples[self.index].image.name
        self.info.set(f"Adding the rest of the chunk to {folder.name}...")

        def work(progress: Any) -> str:
            done = extend_still(folder)
            if not done["frames_added"] and not done["frames_left_out"]:
                return "The whole chunk is already here."
            total = done["frames_before"] + done["frames_added"]
            note = (
                f"Added {done['frames_added']} frames labelled from the still; the folder "
                f"now holds {total}. Look through them, then mark the folder ok."
            )
            if done["frames_left_out"]:
                reasons = Counter(item["reason"].split(" (")[0] for item in done["left_out"])
                why = "; ".join(f"{n}: {reason}" for reason, n in reasons.items())
                note += f" {done['frames_left_out']} frames were left out ({why})."
            return note

        self.run_edit(work)

    def extend_forward(self) -> None:
        """Put the outlines of the frame shown on every frame after it."""
        if not self.editable():
            return
        name = self.labels.samples[self.index].image.name
        folder = self.folder
        self.info.set(f"Extending the outlines of {name} to the frames after it...")

        def work(progress: Any) -> str:
            done = carry_forward(folder, name, progress)
            if not done["changed"] and not done["kept"]:
                return "Nothing to extend: this is the last frame, or it has no outlines."
            note = f"Put the outlines of {name} on {done['changed']} following frame(s)."
            if done["kept"]:
                why = "; ".join(f"{n}: {reason}" for reason, n in done["reasons"].items())
                note += f" {done['kept']} kept their own labels ({why})."
            return note

        self.run_edit(work)

    def load_sliders(self) -> None:
        """Sliders for the Detect page's model as that page stands now."""
        detect = getattr(self.page.app, "pages", {}).get("detect")
        if detect is not None:
            detect.collect()
        self.sliders.load(self.page.settings, keep=True)

    def relabel_frame(self) -> None:
        """Label the frame shown again with the model, at the sliders' thresholds."""
        if self.busy:
            self._relabel_again = True
            return
        if not self.editable():
            return
        name = self.labels.samples[self.index].image.name
        command = prelabel_command(
            self.page.settings, self.folder, frames=[name], thresholds=self.sliders.values()
        )
        if command is None:
            self.info.set("The Detect page's model weights are not there.")
            return
        self.info.set(f"Labelling {name} again with the model...")

        def work(_progress: Any) -> str:
            # A child process, as for a new still: no model is loaded in the window.
            done = subprocess.run(
                command, cwd=REPO_ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL
            )
            lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
            last = lines[-1] if lines else f"exit code {done.returncode}"
            if done.returncode != 0:
                raise RuntimeError(last)
            return last

        self.run_edit(work)

    def run_edit(self, work: Any) -> None:
        """Run an edit in a thread, so the window stays alive while the mask model works."""
        self.busy = True
        self._work = {"done": 0, "total": 0, "result": None, "error": None}

        def progress(done: int, total: int) -> None:
            self._work.update(done=done, total=total)

        def target() -> None:
            try:
                self._work["result"] = work(progress)
            except Exception as exc:  # shown to the person; the window must survive
                self._work["error"] = str(exc) or repr(exc)

        threading.Thread(target=target, name="uapd-edit", daemon=True).start()
        self.after(EDIT_POLL_MS, self._poll_edit)

    def _poll_edit(self) -> None:
        state = self._work
        if state["result"] is None and state["error"] is None:
            if state["total"] > 1:
                self.info.set(f"Working: frame {state['done']} of {state['total']}...")
            self.after(EDIT_POLL_MS, self._poll_edit)
            return
        self.busy = False
        self.reload_labels()
        self.info.set(
            self.info.get().split("\n")[0]
            + "\n"
            + (f"Could not do that: {state['error']}" if state["error"] else state["result"])
        )
        if self._relabel_again:
            self._relabel_again = False
            self.relabel_frame()

    def reload_labels(self) -> None:
        if self.folder is None:
            return
        try:
            self.labels = (
                load_pictures(self.folder)
                if self.folder in self.plain
                else load_folder(self.folder)
            )
        except (LabelError, OSError) as exc:
            self.info.set(str(exc))
            return
        # Frames may have been added: stay on the frame that was shown.
        names = [sample.image.name for sample in self.labels.samples]
        keep, self._keep = self._keep, None
        if keep in names:
            self.index = names.index(keep)
        self.index = min(self.index, max(len(names) - 1, 0))
        self.slider.configure(to=max(len(names) - 1, 0))
        if self.folder in self.reviews and self.folder not in self.plain:
            self.reviews[self.folder] = read_review(self.folder)
            self._refresh_row(self.folder)
        self.show_frame()

    def undo_edit(self) -> None:
        if self.busy or self.folder is None:
            return
        undone = edit.undo(self.folder)
        self.reload_labels()
        note = "Last edit undone." if undone else "Nothing to undo in this folder."
        self.info.set(self.info.get().split("\n")[0] + "\n" + note)

    # --- marks --------------------------------------------------------------------------

    def mark(self, verdict: str) -> None:
        if self.folder is None or self.folder in self.plain:
            return
        review = self.reviews[self.folder]
        review.verdict = None if review.verdict == verdict else verdict
        write_review(self.folder, review)
        self._refresh_row(self.folder)

    def flag_frame(self) -> None:
        if self.folder is None or self.labels is None or not self.labels.samples:
            return
        if self.folder in self.plain:
            return
        review = self.reviews[self.folder]
        review.bad_frames ^= {self.labels.samples[self.index].image.name}
        write_review(self.folder, review)
        self._refresh_row(self.folder)
        self.show_frame()

    def pilot_state(self) -> dict[str, Any]:
        """What this tab shows, for ``uapd.app.pilot``: the frame and its labels."""
        state: dict[str, Any] = {
            "tab": "Labelled frames",
            "folder": None if self.folder is None else str(self.folder),
            "thresholds": self.sliders.values(),
            "click_class": self.click_class.get(),
            "every_frame": bool(self.whole_folder.get()),
        }
        if self.labels is None or self.folder is None or not self.labels.samples:
            return state
        sample = self.labels.samples[self.index]
        review = self.reviews.get(self.folder)
        state.update(
            frame=sample.image.name,
            image=str(sample.image),
            index=self.index,
            frames=len(self.labels.samples),
            format=self.labels.format,
            verdict=None if review is None else review.verdict,
            flagged=review is not None and sample.image.name in review.bad_frames,
            labels=[
                {
                    "label": a.label,
                    "kind": "outline" if a.kind == "polygon" else "box",
                    "box": [round(v) for v in a.box],
                    "source": a.source,
                }
                for a in sample.annotations
            ],
        )
        return state

    def key(self, name: str, shift: bool) -> None:
        actions = {
            "Left": lambda: self.step(-10 if shift else -1),
            "Right": lambda: self.step(10 if shift else 1),
            "Up": lambda: self.move_folder(-1),
            "Down": lambda: self.move_folder(1),
            "space": self.toggle_labels,
            "o": lambda: self.mark(VERDICT_OK),
            "x": lambda: self.mark(VERDICT_REJECT),
            "f": self.flag_frame,
            "u": self.undo_edit,
            "e": self.extend_forward,
            "a": self.add_chunk,
        }
        if self.busy:
            return
        if name in actions:
            actions[name]()
        elif name.isdigit() and 1 <= int(name) <= len(CLICK_CLASSES):
            self.click_class.set(CLICK_CLASSES[int(name) - 1])


class CapturesTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, page: Any):
        super().__init__(parent, padding=PAD)
        self.page = page
        self.captures: list[Capture] = []
        self.shown: list[Capture] = []
        self.capture: Capture | None = None
        self.video: cv2.VideoCapture | None = None
        self.frames = 0
        self.position = 0
        self.playing = False
        self._timer: str | None = None

        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Captures folder").pack(side="left")
        self.dir_var = tk.StringVar(value=page.settings.captures_dir)
        entry = ttk.Entry(top, textvariable=self.dir_var)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<Return>", lambda _event: self.load_dir())
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(top, text="Load", command=self.load_dir).pack(side="left", padx=(6, 0))
        self.only_open = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Only without a verdict", variable=self.only_open, command=self.fill
        ).pack(side="left", padx=(12, 0))

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(PAD, 0))
        left = ttk.Frame(body)
        self.listbox = tk.Listbox(left, width=34, exportselection=False, font="TkFixedFont")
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
        self.info = tk.StringVar(value="Load a folder of captures.")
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
        ttk.Button(controls, text="Clear verdict", command=lambda: self.decide(None)).pack(
            side="right"
        )

        verdicts = ttk.Frame(right)
        verdicts.pack(fill="x", pady=(6, 0))
        for number, name in enumerate(VERDICTS):
            key = VERDICT_KEYS[number].replace("minus", "-")
            ttk.Button(
                verdicts, text=f"{key}  {name}", command=lambda name=name: self.decide(name)
            ).grid(row=number // 4, column=number % 4, sticky="ew", padx=2, pady=2)
        for column in range(4):
            verdicts.columnconfigure(column, weight=1)
        self.summary = tk.StringVar()
        ttk.Label(self, textvariable=self.summary, style="Hint.TLabel").pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(
            self,
            text="Keys: space = play or pause, left/right = step a frame, up/down = capture, "
            "1 to 9, 0 and - = verdict (moves on to the next capture). "
            "The clip is what was recorded, with the detector's boxes already drawn in it.",
            style="Hint.TLabel",
            wraplength=1000,
            justify="left",
        ).pack(anchor="w")

    def browse(self) -> None:
        chosen = filedialog.askdirectory(initialdir=str(resolve(self.dir_var.get())))
        if chosen:
            self.dir_var.set(chosen)
            self.load_dir()

    def load_dir(self) -> None:
        self.page.settings.captures_dir = self.dir_var.get()
        self.captures = list_captures(resolve(self.dir_var.get()))
        self.fill()

    def fill(self) -> None:
        self.shown = [c for c in self.captures if not (self.only_open.get() and c.verdict)]
        self.listbox.delete(0, "end")
        for capture in self.shown:
            self.listbox.insert("end", self._row(capture))
        self._summarise()
        if self.shown:
            self.listbox.selection_set(0)
            self.select()
        else:
            self.close_video()
            self.picture.show(None)
            self.info.set("No captures to show.")

    def _row(self, capture: Capture) -> str:
        return f"{capture.event_id:<8} {capture.verdict or '-'}"

    def _summarise(self) -> None:
        done = sum(1 for c in self.captures if c.verdict)
        self.summary.set(f"{len(self.captures)} captures, {done} with a verdict.")

    def select(self) -> None:
        chosen = self.listbox.curselection()
        if not chosen:
            return
        capture = self.shown[chosen[0]]
        if capture is self.capture and self.video is not None:
            return
        self.close_video()
        self.capture = capture
        self.video = cv2.VideoCapture(str(capture.clip))
        self.frames = max(int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.slider.configure(to=self.frames - 1)
        self._describe()
        self.seek(0)
        self.set_playing(True)

    def _describe(self) -> None:
        if self.capture is None:
            return
        note = (
            f"   verdict: {self.capture.verdict}" if self.capture.verdict else "   no verdict yet"
        )
        self.info.set(f"{self.capture.clip.name}: {self.capture.describe()}{note}")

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
        self.video, self.capture = None, None

    def read(self) -> bool:
        if self.video is None:
            return False
        ok, frame = self.video.read()
        if not ok:
            return False
        self.position = int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.picture.show(frame)
        self.slider.set(self.position)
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
        if not self.playing or not self.winfo_viewable():
            self.set_playing(False)
            return
        if not self.read():
            self.set_playing(False)
            return
        self._timer = self.after(PLAY_MS, self._tick)

    # --- verdicts -----------------------------------------------------------------------

    def decide(self, verdict: str | None) -> None:
        if self.capture is None:
            return
        capture = self.capture
        write_verdict(capture, verdict)
        row = self.shown.index(capture)
        self.listbox.delete(row)
        self.listbox.insert(row, self._row(capture))
        self.listbox.selection_set(row)
        self._summarise()
        self._describe()
        if verdict is not None and row + 1 < len(self.shown):
            self.move(1)

    def key(self, name: str, shift: bool) -> None:
        if name in VERDICT_KEYS:
            self.decide(VERDICTS[VERDICT_KEYS.index(name)])
        elif name == "space":
            self.toggle_play()
        elif name in ("Left", "Right"):
            self.set_playing(False)
            self.seek(self.position + (1 if name == "Right" else -1) * (10 if shift else 1))
        elif name in ("Up", "Down"):
            self.move(-1 if name == "Up" else 1)


def build(page: Any) -> ttk.Notebook:
    """Fill a ``Page`` with the three tabs and wire up its keys."""
    from uapd.app.collected import CollectedTab

    notebook = ttk.Notebook(page)
    notebook.pack(fill="both", expand=True)
    frames, captures = FramesTab(notebook, page), CapturesTab(notebook, page)
    collected = CollectedTab(notebook, page, frames, lambda: notebook.select(frames))
    notebook.add(frames, text="Labelled frames")
    notebook.add(captures, text="Captures")
    notebook.add(collected, text="Collected")
    page.tabs = (frames, captures, collected)
    loaded: set[int] = set()
    # The Collected tab may already have opened a folder of stills in the first tab.
    loaders = (
        lambda: frames.folder or frames.load_root(),
        captures.load_dir,
        collected.load_dir,
    )

    def on_tab(_event: Any = None) -> None:
        current = notebook.index("current")
        if current != 1:
            captures.set_playing(False)
        if current != 2:
            collected.set_playing(False)
        if current not in loaded and page.winfo_viewable():
            loaded.add(current)
            loaders[current]()

    def on_key(event: Any) -> str | None:
        if not page.winfo_viewable():
            return None
        if isinstance(event.widget, (tk.Entry, ttk.Entry)) and not isinstance(
            event.widget, ttk.Combobox
        ):
            return None
        page.tabs[notebook.index("current")].key(event.keysym, bool(event.state & 0x1))
        return "break"

    notebook.bind("<<NotebookTabChanged>>", on_tab)
    page.bind("<Map>", on_tab)
    page.winfo_toplevel().bind("<Key>", on_key)
    # The list boxes move their own selection on arrow keys; the page handles those.
    for tab in page.tabs:
        for key in ("<Up>", "<Down>", "<Left>", "<Right>", "<space>"):
            tab.listbox.bind(key, on_key)
    return notebook
