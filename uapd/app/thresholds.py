"""Sliders for the score thresholds of the Detect page's model or models.

One slider per class, grouped by model; with two models each shows the classes
it supplies. A slider is a sensitivity, 0 to 0.95: turned up (to the right, the
number rising) the class is found more readily. The score a region then needs
is 1 minus the sensitivity, and that score is what ``table`` and ``values``
return and what is stored.

The values shown are the ones a detector started now would use: the
model's defaults with the file beside its weights applied
(``uapd.regions.thresholds``). What a moved slider does is the owner's business:
the Detect page writes that file, Relabel labels the frame shown again.

Reads manifests and thresholds files only; no model is loaded here.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

from uapd.app.jobs import REPO_ROOT, Settings
from uapd.config import Config, ConfigError
from uapd.regions.manifest import ManifestError
from uapd.regions.thresholds import SCORE_FLOOR, ModelThresholds, model_thresholds


def _resolve(path: str) -> Path:
    given = Path(path.strip()).expanduser()
    return given if given.is_absolute() else REPO_ROOT / given


class ThresholdSliders(ttk.Frame):
    def __init__(
        self,
        parent: tk.Misc,
        on_change: Callable[[int], None],
        columns: int = 4,
        length: int = 110,
    ):
        """``on_change`` is called with the model's number (0 or 1) when one of its
        sliders is let go."""
        super().__init__(parent)
        self.on_change = on_change
        self.columns = columns
        self.length = length
        self.models: list[ModelThresholds] = []
        self._vars: list[dict[str, tk.DoubleVar]] = []
        self._loaded: tuple[str, str, str] | None = None

    def load(self, settings: Settings, keep: bool = False) -> None:
        """Build the sliders for the models named in ``settings``.

        With ``keep``, sliders already built for the same models are left as they
        stand.
        """
        named = (
            settings.weights.strip(),
            settings.second_weights.strip(),
            settings.profile.strip(),
        )
        if keep and named == self._loaded and self._vars:
            return
        self._loaded = named
        for child in self.winfo_children():
            child.destroy()
        self.models, self._vars = [], []
        weights, second, profile = named
        if not weights or not _resolve(weights).is_file():
            self._note("No sliders: the Detect page's model weights are not there.")
            return
        try:
            config = Config.load(_resolve(profile)) if profile else Config()
            self.models = model_thresholds(
                _resolve(weights),
                config.regions,
                _resolve(second) if second and _resolve(second).is_file() else None,
            )
        except (ConfigError, ManifestError, ValueError, OSError) as exc:
            self._note(f"No sliders: {exc}")
            return
        row = 0
        for number, model in enumerate(self.models):
            ttk.Label(self, text=model.weights.name, style="Hint.TLabel").grid(
                row=row, column=0, columnspan=3 * self.columns, sticky="w"
            )
            row += 1
            variables: dict[str, tk.DoubleVar] = {}
            for place, (name, (value, default)) in enumerate(model.classes.items()):
                at, column = row + place // self.columns, 3 * (place % self.columns)
                var = tk.DoubleVar(value=1.0 - value)
                shown = tk.StringVar(value=f"{1.0 - value:.2f}")
                ttk.Label(self, text=name).grid(row=at, column=column, sticky="e", padx=(8, 2))
                scale = ttk.Scale(
                    self,
                    from_=0.0,
                    to=1.0 - SCORE_FLOOR,  # no model returns a score under the floor
                    length=self.length,
                    variable=var,
                    takefocus=0,
                    command=lambda v, shown=shown: shown.set(f"{float(v):.2f}"),
                )
                scale.grid(row=at, column=column + 1)
                scale.pilot_name = name  # the name uapd.app.pilot knows this slider by
                scale.bind("<ButtonRelease-1>", lambda _e, number=number: self.on_change(number))
                label = ttk.Label(self, textvariable=shown, width=4)
                label.grid(row=at, column=column + 2, sticky="w")
                variables[name] = var
                del default
            self._vars.append(variables)
            row += (len(model.classes) + self.columns - 1) // self.columns

    def _note(self, text: str) -> None:
        ttk.Label(self, text=text, style="Hint.TLabel").grid(row=0, column=0, sticky="w")

    def table(self, number: int) -> dict[str, float]:
        """The scores one model's sliders ask for."""
        return {name: round(1.0 - var.get(), 2) for name, var in self._vars[number].items()}

    def values(self) -> dict[str, float]:
        """The score every slider asks for, by class."""
        return {
            name: value
            for number in range(len(self._vars))
            for name, value in self.table(number).items()
        }
