"""The live app's control panel: a small floating window beside the detector's.

Three sections:

* Sensitivity: one slider per class of each region model, the same sensitivity
  the Detect page shows (0 to 0.95, higher finds more; the score a region needs
  is 1 minus it). Letting a slider go writes the thresholds file beside the
  weights (``uapd.regions.thresholds``), which the running detector reads again
  within a few frames. The file is looked at once a second, so sliders moved on
  the Detect page show here too.
* What counts as an object: the candidate gates (``CandidateConfig``). A change
  is handed to the detector through ``PanelLink.settings`` and used from the
  next frame. It is for trying things: nothing is saved, and a restart goes back
  to the profile's values. Each event file lists the changes in force.
* Test: holds the first test frame on screen for as long as the box is ticked,
  so a setting can be changed and its effect on one picture seen.

The window is the legacy console's (``legacy/SOD_Console.py``: its thread, start
and stop), with none of its V1 fields: those changed ``SOD_Constants``, which
the V2 detector does not read.

The window floats, so it can be moved about. A tiling window manager would
otherwise tile it: on Hyprland it is asked to float once it is up
(``float_window``); elsewhere it calls itself a dialog, which most window
managers float.
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import shutil
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from uapd.config import Config
from uapd.regions.thresholds import (
    SCORE_FLOOR,
    ModelThresholds,
    clear_thresholds,
    model_thresholds,
    write_thresholds,
)

RELOAD_MS = 1000
COLUMNS = 2
TITLE = "UAP Detector Controls"

# Candidate settings shown as numbers: (CandidateConfig field, what it says, least, most).
NUMBERS = (
    ("min_dimension", "Smallest object, width and height (px)", 1, 100),
    ("min_area", "Smallest object, area (px)", 1, 10000),
    ("min_contrast", "Object brighter than its surroundings by at least", 0, 255),
    ("min_object_brightness", "Object brightness, least", 0, 255),
    ("max_object_brightness", "Object brightness, most", 0, 255),
    ("max_bg_brightness", "Brightness just around the object, most", 0, 255),
    ("dark_region_threshold", "Dark sky detection maximum", 0, 255),
    ("border_margin", "Distance from station, Earth and picture edge, least (px)", 0, 200),
    ("morph_kernel_size", "Clean-up brush (px)", 1, 15),
)
# And as tick boxes. The panel and station filters (filter_panel, filter_iss) are
# left to the profile: with an outline model those are already outside the space
# that is searched.
SWITCHES = (("filter_lf", "Ban objects on lens flares"),)


@dataclasses.dataclass
class PanelLink:
    """What the panel (its own thread) and the live loop share."""

    # Changes of candidate settings, each a dict, for the detector to apply.
    settings: queue.SimpleQueue = dataclasses.field(default_factory=queue.SimpleQueue)
    # While true the live loop shows the first test frame in the feed's place.
    hold_test_frame: bool = False


def changed(shown: dict[str, Any], applied: dict[str, Any]) -> dict[str, Any]:
    """The settings whose shown value differs from the one last applied."""
    return {name: value for name, value in shown.items() if applied.get(name) != value}


def float_window(title: str, pid: int) -> bool | None:
    """Ask Hyprland to float this process's window called ``title``.

    True when it floats now, False when it is not up yet, None when there is no
    Hyprland to ask.
    """
    if not os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") or shutil.which("hyprctl") is None:
        return None
    try:
        listed = subprocess.run(
            ["hyprctl", "clients", "-j"], capture_output=True, text=True, timeout=2
        )
        windows = [
            w for w in json.loads(listed.stdout) if w["title"] == title and w["pid"] == pid
        ]
        if not windows:
            return False
        if not windows[0]["floating"]:
            where = f"address:{windows[0]['address']}"
            ask = f"hl.dsp.window.float({{ action = 'enable', window = '{where}' }})"
            subprocess.run(
                ["hyprctl", "dispatch", ask],
                capture_output=True,
                timeout=2,
            )
        return True
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def sensitivity(threshold: float) -> float:
    return round(1.0 - threshold, 2)


def threshold(sensitivity_shown: float) -> float:
    return round(1.0 - sensitivity_shown, 2)


def shown_table(models: list[ModelThresholds]) -> list[dict[str, float]]:
    """The sensitivity each slider should show, model by model."""
    return [{name: sensitivity(now) for name, (now, _) in m.classes.items()} for m in models]


def live_panel(
    console_class: type,
    weights: str | Path,
    second_weights: str | Path | None,
    config: Config,
    link: PanelLink | None = None,
) -> type:
    """The panel as a class to stand in for ``console_class`` (the legacy
    ``ParameterConsole``), whose thread, ``start`` and ``stop`` it keeps."""
    link = link or PanelLink()
    start_values = dataclasses.asdict(config.candidates)

    def read() -> list[ModelThresholds]:
        return model_thresholds(weights, config.regions, second_weights or None)

    class LivePanel(console_class):
        def initialize(self) -> None:
            if self.root is not None:
                return
            self.root = tk.Tk()
            self.root.title(TITLE)
            self.root.attributes("-topmost", True)
            try:  # before the window is first shown: most window managers float a dialog
                self.root.attributes("-type", "dialog")
            except tk.TclError:
                pass  # not X11
            self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
            self.root.resizable(False, False)
            self._held = False
            self._models: list[ModelThresholds] = []
            self._vars: list[dict[str, tk.DoubleVar]] = []
            self._texts: list[dict[str, tk.StringVar]] = []
            self._sliders = ttk.LabelFrame(self.root, text="Sensitivity", padding=8)
            self._sliders.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 0))
            self._build()
            self._build_settings()
            self._build_test()
            self.root.after(RELOAD_MS, self._follow_file)
            self._float_tries = 20
            self.root.after(200, self._float)

        # --- what counts as an object ---------------------------------------------

        def _build_settings(self) -> None:
            frame = ttk.LabelFrame(self.root, text="What counts as an object", padding=8)
            frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(10, 0))
            self._applied = dict(start_values)
            self._numbers: dict[str, tk.StringVar] = {}
            self._switches: dict[str, tk.BooleanVar] = {}
            for row, (name, says, least, most) in enumerate(NUMBERS):
                ttk.Label(frame, text=says).grid(row=row, column=0, sticky="w")
                var = tk.StringVar(value=str(start_values[name]))
                box = ttk.Spinbox(
                    frame, from_=least, to=most, textvariable=var, width=6,
                    command=self._apply_settings,
                )  # fmt: skip
                box.grid(row=row, column=1, sticky="e", padx=(8, 0), pady=1)
                box.bind("<Return>", lambda _e: self._apply_settings())
                box.bind("<FocusOut>", lambda _e: self._apply_settings())
                self._numbers[name] = var
            row = len(NUMBERS)
            for name, says in SWITCHES:
                var = tk.BooleanVar(value=bool(start_values[name]))
                ttk.Checkbutton(frame, text=says, variable=var, command=self._apply_settings).grid(
                    row=row, column=0, columnspan=2, sticky="w"
                )
                self._switches[name] = var
                row += 1
            foot = ttk.Frame(frame)
            foot.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 0))
            note = "Pixels are the feed's own. Brightness is 0 to 255.\nUsed at once, not saved."
            ttk.Label(foot, text=note).pack(side="left")
            ttk.Button(foot, text="Back to start values", command=self._start_values).pack(
                side="right"
            )

        def _shown_settings(self) -> dict[str, Any]:
            """What the fields say, as the right kinds of value; a field that is
            not a number in range is put back to the value last applied."""
            shown: dict[str, Any] = {}
            for name, _, least, most in NUMBERS:
                try:
                    value = int(float(self._numbers[name].get()))
                except ValueError:
                    value = None
                if value is None or not least <= value <= most:
                    value = self._applied[name]
                self._numbers[name].set(str(value))
                shown[name] = value
            for name, _ in SWITCHES:
                shown[name] = bool(self._switches[name].get())
            return shown

        def _apply_settings(self) -> None:
            changes = changed(self._shown_settings(), self._applied)
            if changes:
                self._applied.update(changes)
                link.settings.put(changes)

        def _start_values(self) -> None:
            for name, _, _, _ in NUMBERS:
                self._numbers[name].set(str(start_values[name]))
            for name, _ in SWITCHES:
                self._switches[name].set(bool(start_values[name]))
            self._apply_settings()

        # --- test -----------------------------------------------------------------

        def _build_test(self) -> None:
            frame = ttk.LabelFrame(self.root, text="Test", padding=8)
            frame.grid(row=2, column=0, sticky="ew", padx=10, pady=10)
            self._hold = tk.BooleanVar(value=False)

            def hold() -> None:
                link.hold_test_frame = bool(self._hold.get())

            def flip(_event: Any) -> None:
                self._hold.set(not self._hold.get())
                hold()

            ttk.Checkbutton(
                frame,
                text="Hold the first test frame on screen (F8)",
                variable=self._hold,
                command=hold,
            ).grid(sticky="w")
            self.root.bind("<F8>", flip)

        # --- the window -----------------------------------------------------------

        def _float(self) -> None:
            if self.root is None:
                return
            done = float_window(TITLE, os.getpid())
            if done:
                # Floated, it is given some small size: back to its own, top left.
                width, height = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
                self.root.geometry(f"{width}x{height}+60+60")
            elif done is False and self._float_tries > 0:
                self._float_tries -= 1
                self.root.after(200, self._float)

        def _build(self) -> None:
            for child in self._sliders.winfo_children():
                child.destroy()
            self._vars, self._texts = [], []
            try:
                self._models = read()
            except (ValueError, OSError) as exc:
                self._models = []
                ttk.Label(self._sliders, text=f"No sliders: {exc}", wraplength=320).grid()
                return
            row = 0
            for number, model in enumerate(self._models):
                name = f"{model.weights.parent.name}/{model.weights.name}"
                ttk.Label(self._sliders, text=name).grid(
                    row=row, column=0, columnspan=3 * COLUMNS, sticky="w", pady=(4, 0)
                )
                row += 1
                variables: dict[str, tk.DoubleVar] = {}
                texts: dict[str, tk.StringVar] = {}
                for place, (label, value) in enumerate(shown_table([model])[0].items()):
                    at, column = row + place // COLUMNS, 3 * (place % COLUMNS)
                    var, text = tk.DoubleVar(value=value), tk.StringVar(value=f"{value:.2f}")
                    ttk.Label(self._sliders, text=label).grid(
                        row=at, column=column, sticky="e", padx=(8, 2)
                    )
                    scale = ttk.Scale(
                        self._sliders,
                        from_=0.0,
                        to=1.0 - SCORE_FLOOR,  # no model returns a score under the floor
                        length=130,
                        variable=var,
                        takefocus=0,
                        command=lambda v, text=text: text.set(f"{float(v):.2f}"),
                    )
                    scale.grid(row=at, column=column + 1)
                    scale.bind("<ButtonPress-1>", self._press)
                    scale.bind("<ButtonRelease-1>", lambda _e, n=number: self._release(n))
                    ttk.Label(self._sliders, textvariable=text, width=4).grid(
                        row=at, column=column + 2, sticky="w"
                    )
                    variables[label], texts[label] = var, text
                self._vars.append(variables)
                self._texts.append(texts)
                row += (len(model.classes) + COLUMNS - 1) // COLUMNS
            foot = ttk.Frame(self._sliders)
            foot.grid(row=row, column=0, columnspan=3 * COLUMNS, sticky="ew", pady=(6, 0))
            ttk.Label(foot, text="Higher finds more. Saved beside the weights.").pack(side="left")
            ttk.Button(foot, text="Reset to defaults", command=self._reset).pack(side="right")

        def _press(self, _event: Any) -> None:
            self._held = True

        def _release(self, number: int) -> None:
            self._held = False
            table = {name: threshold(var.get()) for name, var in self._vars[number].items()}
            try:
                write_thresholds(self._models[number].weights, table)
            except OSError as exc:
                print(f"Could not save the thresholds: {exc}")

        def _reset(self) -> None:
            for model in self._models:
                clear_thresholds(model.weights)
            self._show(read())

        def _show(self, models: list[ModelThresholds]) -> None:
            """Move the sliders to what the files say now."""
            if [list(m.classes) for m in models] != [list(v) for v in self._vars]:
                self._build()
                return
            self._models = models
            shown = shown_table(models)
            for variables, texts, table in zip(self._vars, self._texts, shown, strict=True):
                for name, value in table.items():
                    if abs(variables[name].get() - value) >= 0.005:
                        variables[name].set(value)
                        texts[name].set(f"{value:.2f}")

        def _follow_file(self) -> None:
            if self.root is None:
                return
            if not self._held:
                try:
                    self._show(read())
                except (ValueError, OSError):
                    pass  # a file half written: the next look will do
            self.root.after(RELOAD_MS, self._follow_file)

    return LivePanel
