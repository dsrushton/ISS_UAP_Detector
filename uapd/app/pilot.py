"""The pilot: lets another program work the app's window as a person would.

``uapd app --pilot`` opens the app with a local socket beside it, and
``uapd pilot <action>`` sends one request to it. It is how an assistant (or a
script) looks at what the app shows, moves the threshold sliders, steps through
frames and edits labels, while the person watches the pointer do it.

How an action is carried out:

* The real pointer is moved across the screen to the widget (Hyprland's
  ``hyprctl dispatch movecursor``; elsewhere Tk warps it).
* The button presses, drags and keys are Tk events made inside the app and
  delivered to the widget under the pointer. They run the same bindings a real
  mouse or keyboard would: nothing calls the pages' functions directly. (A
  slider is dragged by its handle and then set to the exact value asked for,
  which a drag can only reach to the nearest pixel.)
* The answer waits until the page has finished what the action started (an
  edit, labelling a frame again), so what is read next is the result.

Looking is ``see`` (the widgets on show and their values), ``state`` (what the
page says about itself, for example the labels of the frame shown), ``picture``
(the image a page shows, at its own resolution) and ``look`` (a screenshot of a
window as it is on the screen; needs grim). ``wait --job`` waits for the page's
running command (a data check, a training run), and ``dismiss`` answers a
dialog.

Marking a label folder ok and switching the detector to a new model stay with
the person: the pilot refuses those buttons, the key and that dialog's OK. It
works from widgets, so it needs nothing from the pages beyond an
optional ``pilot_name`` on a widget and an optional ``pilot_state()`` method.
"""

from __future__ import annotations

import json
import math
import os
import queue
import socket
import subprocess
import threading
import tkinter as tk
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import Any

POLL_MS = 30
GLIDE_STEP_MS = 12
REPLY_TIMEOUT_S = 600.0
# Buttons and keys that record a person's judgement that labels are right.
PERSON_ONLY_BUTTONS = ("Folder OK (o)", "Use best model in Detect")
PERSON_ONLY_KEYS = ("o",)

KINDS = {
    "TButton": "button",
    "TCheckbutton": "check",
    "TRadiobutton": "radio",
    "TCombobox": "choice",
    "TEntry": "entry",
    "Entry": "entry",
    "TScale": "slider",
    "Listbox": "list",
    "Canvas": "picture",
    "Text": "text",
    "TLabel": "label",
}

Steps = Generator[int, None, dict[str, Any] | None]


class PilotError(Exception):
    """A request that cannot be done; the message goes back to the caller."""


def socket_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or str(Path.home() / ".uapd")
    return Path(base) / "uapd-pilot.sock"


def default_shot_dir() -> Path:
    return socket_path().parent / "uapd-pilot"


# --- the client ---------------------------------------------------------------------------


def send(request: dict[str, Any], timeout: float = REPLY_TIMEOUT_S) -> dict[str, Any]:
    """Send one request to a running ``uapd app --pilot`` and return its answer."""
    path = socket_path()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(str(path))
            conn.sendall(json.dumps(request).encode() + b"\n")
            data = b""
            while not data.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
    except OSError as exc:
        return {
            "ok": False,
            "error": f"no app is listening at {path} ({exc}); start it with uapd app --pilot",
        }
    try:
        return json.loads(data)
    except ValueError:
        return {"ok": False, "error": "the app closed the connection without an answer"}


# --- the screen ---------------------------------------------------------------------------


def _hyprctl(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["hyprctl", *args], capture_output=True, text=True, timeout=2, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def hypr_clients() -> list[dict[str, Any]]:
    try:
        return json.loads(_hyprctl("clients", "-j") or "[]")
    except ValueError:
        return []


class Screen:
    """Where the app's window is on the screen, and the real pointer."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self._place: tuple[float, float, float, float] | None = None

    def client(self) -> dict[str, Any] | None:
        mine = [c for c in hypr_clients() if c.get("pid") == os.getpid() and c.get("mapped")]
        titled = [c for c in mine if c.get("title") == self.root.title()]
        return (titled or mine or [None])[0]

    def locate(self) -> None:
        """Find the window again; called once at the start of each action."""
        self._place = None
        client = self.client()
        if client is None:
            return
        width = max(self.root.winfo_width(), 1)
        # Tk may count physical pixels where the compositor counts scaled ones.
        scale = client["size"][0] / width
        self._place = (
            client["at"][0],
            client["at"][1],
            scale,
            scale,
        )

    def point(self, rootx: float, rooty: float) -> tuple[float, float] | None:
        """A position in Tk's screen coordinates as a compositor position."""
        if self._place is None:
            return None
        left, top, sx, sy = self._place
        return (
            left + (rootx - self.root.winfo_rootx()) * sx,
            top + (rooty - self.root.winfo_rooty()) * sy,
        )

    def pointer(self) -> tuple[float, float] | None:
        text = _hyprctl("cursorpos")
        try:
            x, y = (float(part) for part in (text or "").split(","))
        except ValueError:
            return None
        return x, y

    def move(self, x: float, y: float) -> None:
        _hyprctl("dispatch", "movecursor", str(round(x)), str(round(y)))

    def raise_window(self) -> bool:
        return _hyprctl("dispatch", "focuswindow", f"pid:{os.getpid()}") is not None


def screenshot(client: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    (x, y), (w, h) = client["at"], client["size"]
    try:
        done = subprocess.run(
            ["grim", "-g", f"{x},{y} {w}x{h}", str(out)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PilotError(f"could not take a screenshot (grim): {exc}") from None
    if done.returncode != 0:
        raise PilotError(f"could not take a screenshot: {done.stderr.strip()}")


# --- widgets ------------------------------------------------------------------------------


@dataclass
class Item:
    """One thing on show that can be read or worked."""

    name: str
    kind: str
    widget: tk.Misc
    tab: int | None = None  # for a notebook tab: its number

    def disabled(self) -> bool:
        if self.tab is not None:
            return False
        try:
            if isinstance(self.widget, ttk.Widget):
                return bool(self.widget.instate(["disabled"]))
            return str(self.widget.cget("state")) == "disabled" and self.kind != "text"
        except tk.TclError:
            return False


def _label_for(widget: tk.Misc) -> str:
    """The text of the label that names an entry, slider or choice."""
    parent = widget.master
    siblings = parent.winfo_children()
    try:
        info = widget.grid_info()
    except tk.TclError:
        info = {}
    if info:
        for other in siblings:
            if other.winfo_class() != "TLabel":
                continue
            at = other.grid_info()
            if at and at["row"] == info["row"] and at["column"] == info["column"] - 1:
                return str(other.cget("text"))
    place = siblings.index(widget)
    if place and siblings[place - 1].winfo_class() == "TLabel":
        before = siblings[place - 1]
        if not str(before.cget("textvariable")):
            return str(before.cget("text"))
    return ""


def _tab_spans(notebook: ttk.Notebook) -> dict[int, tuple[int, int]]:
    """Each tab's centre, found by asking the notebook what is at each position."""
    found: dict[int, list[int]] = {}
    for y in (6, 12, 18, 24):
        for x in range(2, notebook.winfo_width(), 3):
            try:
                index = notebook.tk.call(notebook, "identify", "tab", x, y)
            except tk.TclError:
                continue
            if index != "":
                found.setdefault(int(index), []).append(x)
        if found:
            return {i: ((min(xs) + max(xs)) // 2, y) for i, xs in found.items()}
    return {}


def items(root: tk.Misc, everything: bool = False) -> list[Item]:
    """The widgets on show, named. Fixed hint texts are listed only with ``everything``."""
    listed: list[Item] = []

    def walk(widget: tk.Misc) -> None:
        try:
            children = widget.winfo_children()
        except (KeyError, tk.TclError):  # a dialog Tk made itself
            return
        for child in children:
            if not child.winfo_viewable():
                continue
            cls = child.winfo_class()
            kind = KINDS.get(cls)
            given = getattr(child, "pilot_name", None)
            if cls == "TNotebook":
                for index in range(child.index("end")):
                    listed.append(Item(str(child.tab(index, "text")), "tab", child, index))
            elif kind in ("button", "check", "radio"):
                listed.append(Item(given or str(child.cget("text")), kind, child))
            elif kind == "label":
                if given or everything or str(child.cget("textvariable")):
                    listed.append(Item(given or "", kind, child))
            elif kind in ("entry", "slider", "choice"):
                listed.append(Item(given or _label_for(child) or child.winfo_name(), kind, child))
            elif kind:
                listed.append(Item(given or kind, kind, child))
            walk(child)

    walk(root)
    seen: dict[tuple[str, str], int] = {}
    for item in listed:
        if not item.name:
            continue
        key = (item.kind, item.name.lower())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            item.name = f"{item.name} #{seen[key]}"
    return listed


def describe(item: Item, top: tk.Misc) -> dict[str, Any]:
    w = item.widget
    out: dict[str, Any] = {"kind": item.kind}
    if item.name:
        out["name"] = item.name
    if item.tab is not None:
        out["selected"] = w.index("current") == item.tab
        return out
    if item.kind == "check":
        out["on"] = bool(w.instate(["selected"]))
    elif item.kind in ("entry", "choice"):
        out["value"] = w.get()
        if item.kind == "choice":
            out["choices"] = list(w.cget("values"))
    elif item.kind == "slider":
        out["value"] = round(float(w.get()), 3)
        out["range"] = [float(w.cget("from")), float(w.cget("to"))]
    elif item.kind == "list":
        rows = list(w.get(0, "end"))
        chosen = w.curselection()
        out["rows"] = rows if len(rows) <= 80 else [*rows[:80], f"... {len(rows) - 80} more"]
        out["selected"] = rows[chosen[0]] if chosen else None
    elif item.kind == "text":
        out["text"] = "\n".join(w.get("1.0", "end").strip().splitlines()[-15:])
    elif item.kind == "label":
        out["text"] = str(w.cget("text"))
    elif item.kind == "picture":
        owner = w.master
        image = getattr(owner, "_image", None)
        out["image_size"] = None if image is None else [image.shape[1], image.shape[0]]
    if item.disabled():
        out["disabled"] = True
    out["box"] = [
        w.winfo_rootx() - top.winfo_rootx(),
        w.winfo_rooty() - top.winfo_rooty(),
        w.winfo_width(),
        w.winfo_height(),
    ]
    return out


def find(listed: list[Item], target: str) -> Item:
    """The item a request names: ``name``, ``kind:name`` or a part of a name."""
    kind, _, rest = target.partition(":")
    pool = listed
    if rest and kind in {*KINDS.values(), "tab"}:
        pool, target = [i for i in listed if i.kind == kind], rest
    wanted = target.strip().lower()
    named = [i for i in pool if i.name]
    exact = [i for i in named if i.name.lower() == wanted]
    if len(exact) == 1:
        return exact[0]
    partial = exact or [i for i in named if wanted in i.name.lower()]
    if len(partial) == 1:
        return partial[0]
    if partial:
        names = ", ".join(f"{i.kind}:{i.name}" for i in partial)
        raise PilotError(f"{target!r} fits more than one thing on show: {names}")
    raise PilotError(f"nothing on show is called {target!r}; ask for 'see' to list what is")


# --- the server ---------------------------------------------------------------------------


class Pilot:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.screen = Screen(root)
        self._requests: queue.Queue[tuple[dict[str, Any], queue.Queue]] = queue.Queue()
        self._running = False
        self._server: socket.socket | None = None
        self.path = socket_path()

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.path))
        os.chmod(self.path, 0o600)
        server.listen(4)
        self._server = server
        threading.Thread(target=self._accept, name="uapd-pilot", daemon=True).start()
        self.root.after(POLL_MS, self._poll)

    def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
            try:
                self.path.unlink()
            except OSError:
                pass

    def _accept(self) -> None:
        while self._server is not None:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            try:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    data += chunk
                request = json.loads(data)
                reply: queue.Queue = queue.Queue()
                self._requests.put((request, reply))
                answer = reply.get(timeout=REPLY_TIMEOUT_S)
            except (ValueError, queue.Empty) as exc:
                answer = {"ok": False, "error": f"bad request or no answer: {exc!r}"}
            except OSError:
                return
            try:
                conn.sendall(json.dumps(answer).encode() + b"\n")
            except OSError:
                pass

    # --- running one action at a time, in steps, so the window stays alive ----------------

    def _poll(self) -> None:
        if not self._running:
            try:
                request, reply = self._requests.get_nowait()
            except queue.Empty:
                pass
            else:
                self._running = True
                self._advance(self._run(request), reply)
        self.root.after(POLL_MS, self._poll)

    def _advance(self, steps: Steps, reply: queue.Queue) -> None:
        try:
            delay = next(steps)
        except StopIteration as done:
            reply.put({"ok": True, **(done.value or {})})
            self._running = False
        except (PilotError, tk.TclError, OSError, ValueError) as exc:
            reply.put({"ok": False, "error": str(exc)})
            self._running = False
        else:
            self.root.after(delay, lambda: self._advance(steps, reply))

    def _run(self, request: dict[str, Any]) -> Steps:
        action = str(request.get("action", "")).replace("-", "_")
        method = getattr(self, f"do_{action}", None)
        if method is None:
            raise PilotError(f"there is no action {action!r}")
        self.screen.locate()
        result = yield from method(request)
        if request.get("wait", True) and action not in ("see", "state", "picture", "look"):
            yield from self._settle(float(request.get("timeout", 180.0)))
            result = {**(result or {}), **self._page_note()}
            if self._dialog_paths():
                result["dialogs"] = self._dialogs()
        return result

    # --- helpers --------------------------------------------------------------------------

    def _viewable(self) -> list[tk.Misc]:
        found: list[tk.Misc] = []

        def walk(widget: tk.Misc) -> None:
            try:
                children = widget.winfo_children()
            except (KeyError, tk.TclError):
                return
            for child in children:
                if child.winfo_viewable():
                    found.append(child)
                    walk(child)

        walk(self.root)
        return found

    def _busy(self) -> bool:
        return any(getattr(w, "busy", False) is True for w in self._viewable())

    def _job_running(self) -> bool:
        return any(getattr(w, "job", None) is not None for w in self._viewable())

    def _settle(self, timeout: float) -> Steps:
        yield 150
        waited = 0.15
        while self._busy():
            if waited >= timeout:
                raise PilotError(f"the page was still working after {timeout:.0f} s")
            yield 100
            waited += 0.1
        yield 80
        return None

    def _page_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for widget in self._viewable():
            tell = getattr(widget, "pilot_state", None)
            if callable(tell):
                state.update(tell())
        return state

    def _page_note(self) -> dict[str, Any]:
        """The line or two a page shows about what just happened."""
        for item in items(self.root):
            if item.kind == "label" and item.name == "info":
                note = {"info": str(item.widget.cget("text"))}
                folder = self._page_state().get("folder")
                return {**note, "folder": folder} if folder else note
        return {}

    def _dialog_paths(self) -> list[str]:
        paths = self.root.tk.splitlist(self.root.tk.call("winfo", "children", "."))
        return [str(p) for p in paths if str(p).startswith(".__tk")]

    def _dialog_parts(self, path: str) -> tuple[list[str], dict[str, str]]:
        """The texts of a dialog Tk made itself, and its buttons by their text."""
        call = self.root.tk.call
        texts: list[str] = []
        buttons: dict[str, str] = {}

        def walk(at: str) -> None:
            for child in self.root.tk.splitlist(call("winfo", "children", at)):
                child = str(child)
                cls = str(call("winfo", "class", child))
                try:
                    text = str(call(child, "cget", "-text"))
                except tk.TclError:
                    text = ""
                if cls in ("TButton", "Button") and text:
                    buttons[text] = child
                elif cls in ("TLabel", "Label", "Message") and text:
                    texts.append(text)
                walk(child)

        walk(path)
        return texts, buttons

    def _dialogs(self) -> list[dict[str, Any]]:
        """Dialogs in front of the window: a question or an error waiting for an answer."""
        found = []
        for path in self._dialog_paths():
            try:
                texts, buttons = self._dialog_parts(path)
            except tk.TclError:
                continue
            found.append({"text": " ".join(texts), "buttons": list(buttons)})
        return found

    def _item(self, request: dict[str, Any]) -> Item:
        target = request.get("target")
        if not target:
            raise PilotError("this action needs a target: the name of something on show")
        item = find(items(self.root), str(target))
        if item.disabled():
            raise PilotError(f"{item.name!r} is greyed out just now")
        return item

    def _glide(self, rootx: float, rooty: float, fallback: tk.Misc | None = None) -> Steps:
        """Move the real pointer to a position given in Tk's screen coordinates."""
        target = self.screen.point(rootx, rooty)
        if target is None:
            if fallback is not None:
                fallback.event_generate(
                    "<Motion>",
                    x=int(rootx - fallback.winfo_rootx()),
                    y=int(rooty - fallback.winfo_rooty()),
                    warp=True,
                )
            yield 120
            return None
        start = self.screen.pointer() or target
        distance = math.hypot(target[0] - start[0], target[1] - start[1])
        steps = min(max(int(distance / 22), 5), 32)
        for i in range(1, steps + 1):
            t = i / steps
            eased = t * t * (3 - 2 * t)
            self.screen.move(
                start[0] + (target[0] - start[0]) * eased,
                start[1] + (target[1] - start[1]) * eased,
            )
            yield GLIDE_STEP_MS
        yield 140
        return None

    def _glide_in(self, widget: tk.Misc, x: float, y: float) -> Steps:
        yield from self._glide(widget.winfo_rootx() + x, widget.winfo_rooty() + y, widget)
        return None

    def _spot(self, item: Item, request: dict[str, Any]) -> tuple[int, int]:
        """Where in the item's widget a request points."""
        w = item.widget
        if item.tab is not None:
            spans = _tab_spans(w)
            if item.tab not in spans:
                raise PilotError(f"could not find the tab {item.name!r} on the screen")
            return spans[item.tab]
        if request.get("image") is not None:
            owner = w.master
            place = getattr(owner, "canvas_point", None)
            if place is None:
                raise PilotError(f"{item.name!r} is not a picture")
            px, py = (float(v) for v in request["image"][:2])
            spot = place(px, py)
            if spot is None:
                raise PilotError("no picture is shown, or that point is outside it")
            return spot
        fx, fy = (float(v) for v in (request.get("at") or (0.5, 0.5)))
        return int(w.winfo_width() * fx), int(w.winfo_height() * fy)

    @staticmethod
    def _press_release(widget: tk.Misc, x: int, y: int, button: int) -> Steps:
        widget.event_generate("<Enter>", x=x, y=y)
        widget.event_generate("<Motion>", x=x, y=y)
        widget.event_generate(f"<ButtonPress-{button}>", x=x, y=y)
        yield 90
        # From a timer of its own: a release that opens a dialog does not come back
        # until the dialog is closed, and this action must be able to finish.
        widget.after(1, lambda: widget.event_generate(f"<ButtonRelease-{button}>", x=x, y=y))
        yield 60
        return None

    # --- actions: looking -----------------------------------------------------------------

    def do_see(self, request: dict[str, Any]) -> Steps:
        yield 0
        listed = items(self.root, everything=bool(request.get("all")))
        return {
            "window": [self.root.winfo_width(), self.root.winfo_height()],
            "busy": self._busy(),
            "job_running": self._job_running(),
            "dialogs": self._dialogs(),
            "widgets": [describe(item, self.root) for item in listed],
            "state": self._page_state(),
        }

    def do_state(self, _request: dict[str, Any]) -> Steps:
        yield 0
        return {"busy": self._busy(), "state": self._page_state()}

    def do_picture(self, request: dict[str, Any]) -> Steps:
        """Write the image a picture shows, at its own resolution."""
        import cv2

        yield 0
        item = find(items(self.root), str(request.get("target") or "picture:picture"))
        image = getattr(item.widget.master, "_image", None)
        if image is None:
            raise PilotError("no picture is shown")
        out = Path(request.get("out") or default_shot_dir() / "picture.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), image):
            raise PilotError(f"could not write {out}")
        return {"out": str(out), "image_size": [image.shape[1], image.shape[0]]}

    def do_look(self, request: dict[str, Any]) -> Steps:
        """A screenshot of the app's window, or of another window by part of its title."""
        yield 0
        title = request.get("window")
        if title:
            found = [
                c
                for c in hypr_clients()
                if c.get("mapped") and str(title).lower() in str(c.get("title", "")).lower()
            ]
            if not found:
                raise PilotError(f"no window on the screen has {title!r} in its title")
            client = found[0]
        else:
            client = self.screen.client()
            if client is None:
                raise PilotError("could not find the app's window (is this Hyprland?)")
        out = Path(request.get("out") or default_shot_dir() / "look.png")
        screenshot(client, out)
        return {"out": str(out), "title": client.get("title"), "size": client.get("size")}

    def do_wait(self, request: dict[str, Any]) -> Steps:
        """Wait for the page to finish an edit; with ``job``, for the page's running
        command (a data check, a training run) to end as well."""
        timeout = float(request.get("timeout", 180.0))
        yield from self._settle(timeout)
        waited = 0.0
        while request.get("job") and self._job_running():
            if waited >= timeout:
                raise PilotError(f"the job was still running after {timeout:.0f} s")
            yield 200
            waited += 0.2
        yield 200 if request.get("job") else 0  # the page's last poll shows the result
        return {"busy": False, "job_running": self._job_running()}

    def do_dismiss(self, request: dict[str, Any]) -> Steps:
        """Answer the dialog in front: click the button named, or its only or OK button."""
        paths = self._dialog_paths()
        if not paths:
            raise PilotError("no dialog is open")
        texts, buttons = self._dialog_parts(paths[0])
        wanted = str(request.get("target") or request.get("value") or "").lower()
        if wanted in ("ok", "yes") and "use this model" in " ".join(texts).lower():
            raise PilotError("switching the detector to a new model is the person's decision")
        names = [n for n in buttons if n.lower() == wanted] if wanted else []
        if not names and not wanted:
            names = [n for n in buttons if n.lower() == "ok"] or list(buttons)[:1]
        if not names:
            raise PilotError(f"the dialog's buttons are: {', '.join(buttons) or 'none'}")
        path, call = buttons[names[0]], self.root.tk.call
        x, y = int(call("winfo", "width", path)) // 2, int(call("winfo", "height", path)) // 2
        rootx, rooty = int(call("winfo", "rootx", path)), int(call("winfo", "rooty", path))
        yield from self._glide(rootx + x, rooty + y)
        for event in ("<Enter>", "<ButtonPress-1>"):
            call("event", "generate", path, event, "-x", x, "-y", y)
        yield 90
        call("event", "generate", path, "<ButtonRelease-1>", "-x", x, "-y", y)
        yield 150
        return {"dismissed": names[0], "said": " ".join(texts)}

    def do_raise(self, _request: dict[str, Any]) -> Steps:
        raised = self.screen.raise_window()
        yield 250
        return {"raised": raised}

    # --- actions: working the window ------------------------------------------------------

    def do_point(self, request: dict[str, Any]) -> Steps:
        """Move the pointer to something without clicking, to show where it is."""
        item = self._item(request)
        x, y = self._spot(item, request)
        yield from self._glide_in(item.widget, x, y)
        return {"pointed": item.name}

    def do_click(self, request: dict[str, Any]) -> Steps:
        item = self._item(request)
        if item.kind == "button" and item.name in PERSON_ONLY_BUTTONS:
            raise PilotError(f"{item.name!r} is the person's decision; the pilot does not press it")
        button = int(request.get("button", 1))
        x, y = self._spot(item, request)
        yield from self._glide_in(item.widget, x, y)
        yield from self._press_release(item.widget, x, y, button)
        return {"clicked": item.name}

    def do_drag(self, request: dict[str, Any]) -> Steps:
        """Drag across a picture between two points of its image: x1, y1, x2, y2."""
        item = self._item(request)
        place = getattr(item.widget.master, "canvas_point", None)
        box = request.get("image")
        if place is None or box is None or len(box) != 4:
            raise PilotError("drag needs a picture and image points x1,y1,x2,y2")
        first, last = place(box[0], box[1]), place(box[2], box[3])
        if first is None or last is None:
            raise PilotError("no picture is shown, or a point is outside it")
        w = item.widget
        yield from self._glide_in(w, *first)
        w.event_generate("<Enter>", x=first[0], y=first[1])
        w.event_generate("<ButtonPress-1>", x=first[0], y=first[1])
        yield 80
        count = 14
        for i in range(1, count + 1):
            x = round(first[0] + (last[0] - first[0]) * i / count)
            y = round(first[1] + (last[1] - first[1]) * i / count)
            at = self.screen.point(w.winfo_rootx() + x, w.winfo_rooty() + y)
            if at is not None:
                self.screen.move(*at)
            w.event_generate("<B1-Motion>", x=x, y=y)
            yield 28
        w.event_generate("<ButtonRelease-1>", x=last[0], y=last[1])
        return {"dragged": item.name}

    def do_slide(self, request: dict[str, Any]) -> Steps:
        """Drag a slider's handle to a value."""
        item = self._item(request)
        if item.kind != "slider":
            raise PilotError(f"{item.name!r} is not a slider")
        w = item.widget
        low, high = sorted((float(w.cget("from")), float(w.cget("to"))))
        try:
            value = min(max(float(request["value"]), low), high)
        except (KeyError, TypeError, ValueError):
            raise PilotError("slide needs a number to slide to") from None
        start, end = w.coords(float(w.get())), w.coords(value)
        yield from self._glide_in(w, *start)
        w.event_generate("<Enter>", x=start[0], y=start[1])
        w.event_generate("<ButtonPress-1>", x=start[0], y=start[1])
        yield 110
        count = min(max(abs(end[0] - start[0]) // 4, 4), 24)
        for i in range(1, count + 1):
            x = round(start[0] + (end[0] - start[0]) * i / count)
            y = round(start[1] + (end[1] - start[1]) * i / count)
            at = self.screen.point(w.winfo_rootx() + x, w.winfo_rooty() + y)
            if at is not None:
                self.screen.move(*at)
            w.event_generate("<B1-Motion>", x=x, y=y)
            yield 30
        w.set(value)  # a drag only reaches the nearest pixel
        yield 60
        w.event_generate("<ButtonRelease-1>", x=end[0], y=end[1])
        return {"slider": item.name, "value": round(float(w.get()), 3)}

    def do_select(self, request: dict[str, Any]) -> Steps:
        """Click a row of a list: its number from 0, or part of its text."""
        item = self._item(request)
        if item.kind != "list":
            raise PilotError(f"{item.name!r} is not a list")
        w = item.widget
        rows = list(w.get(0, "end"))
        wanted = str(request.get("value", ""))
        if wanted.lstrip("-").isdigit():
            row = int(wanted)
        else:
            matches = [i for i, text in enumerate(rows) if wanted.lower() in text.lower()]
            if len(matches) != 1:
                raise PilotError(f"{len(matches)} rows have {wanted!r} in them; need exactly one")
            row = matches[0]
        if not 0 <= row < len(rows):
            raise PilotError(f"there is no row {row}; the list has {len(rows)}")
        w.see(row)
        yield 60
        x, y, width, height = w.bbox(row)
        spot = (x + min(width // 2, 60), y + height // 2)
        yield from self._glide_in(w, *spot)
        yield from self._press_release(w, *spot, 1)
        return {"selected": rows[row]}

    def do_choose(self, request: dict[str, Any]) -> Steps:
        """Open a drop-down and click one of its choices."""
        item = self._item(request)
        if item.kind != "choice":
            raise PilotError(f"{item.name!r} is not a drop-down")
        w, value = item.widget, str(request.get("value", ""))
        choices = [str(v) for v in w.cget("values")]
        if value not in choices:
            raise PilotError(f"{value!r} is not one of {', '.join(choices)}")
        spot = (w.winfo_width() // 2, w.winfo_height() // 2)
        yield from self._glide_in(w, *spot)
        yield from self._press_release(w, *spot, 1)
        yield 300
        call = self.root.tk.call
        try:
            box = f"{call('ttk::combobox::PopdownWindow', w)}.f.l"
            index = choices.index(value)
            call(box, "see", index)
            x, y, width, height = (int(v) for v in self.root.tk.splitlist(call(box, "bbox", index)))
            cx, cy = x + min(width // 2, 40), y + height // 2
            rootx, rooty = int(call("winfo", "rootx", box)), int(call("winfo", "rooty", box))
            yield from self._glide(rootx + cx, rooty + cy)
            for event in ("<Motion>", "<ButtonPress-1>"):
                call("event", "generate", box, event, "-x", cx, "-y", cy)
            yield 90
            call("event", "generate", box, "<ButtonRelease-1>", "-x", cx, "-y", cy)
            yield 120
        except (tk.TclError, ValueError):
            pass
        if w.get() != value:  # the list did not take the click; set it the plain way
            try:
                call("ttk::combobox::Unpost", w)
            except tk.TclError:
                pass
            w.set(value)
            w.event_generate("<<ComboboxSelected>>")
        return {"chosen": w.get()}

    def do_type(self, request: dict[str, Any]) -> Steps:
        """Replace what an entry holds; with ``enter``, press Return in it after."""
        item = self._item(request)
        if item.kind != "entry":
            raise PilotError(f"{item.name!r} is not a text field")
        w, text = item.widget, str(request.get("value", ""))
        spot = (min(w.winfo_width() // 2, 80), w.winfo_height() // 2)
        yield from self._glide_in(w, *spot)
        yield from self._press_release(w, *spot, 1)
        w.focus_set()
        w.delete(0, "end")
        for start in range(0, len(text), 4):
            w.insert("end", text[start : start + 4])
            yield 18
        if request.get("enter"):
            w.focus_force()  # Tk sends a key to the widget with the focus, if the app has it
            yield 120
            w.event_generate("<Return>")
            self.root.focus_set()
        return {"typed": w.get()}

    def do_key(self, request: dict[str, Any]) -> Steps:
        """Press a key in the window: a Tk key name such as Right, space, f or 4."""
        name = str(request.get("target") or request.get("value") or "")
        if not name:
            raise PilotError("key needs a key name, such as Right, space or f")
        if name in PERSON_ONLY_KEYS:
            raise PilotError(f"the {name} key is the person's decision; the pilot leaves it")
        self.root.focus_force()  # Tk only delivers keys while the app has the focus
        yield 80
        self.root.event_generate(f"<KeyPress-{name}>", state=1 if request.get("shift") else 0)
        yield 40
        self.root.event_generate(f"<KeyRelease-{name}>")
        return {"key": name}
