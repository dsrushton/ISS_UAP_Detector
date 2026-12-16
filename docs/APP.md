# The app: labelling and training

`uapd app` is the point-and-click window with three pages: Detect / Broadcast, Relabel and Retrain. This file covers the app itself, labelling and training. The detector that the Detect page starts is in [LIVE_APP.md](LIVE_APP.md).

Code: `uapd/app/`, `uapd/labels/`, `uapd/train/`.

## How the app is put together

- `app/window.py` is the Tk window. `app/jobs.py` builds command lines and runs each page's work as a child process (`python -m uapd ...`), reading its output.
- **The app must not import the detector or the trainer.** It only starts them. That keeps the three pages separable.
- Relabel is the exception: it runs inside the window's own process. The collector and `uapd prelabel` are still child processes.

## The pilot

`uapd app --pilot` opens the app with a local socket, and `uapd pilot <action>` works the window through it as a person would (`app/pilot.py`).

- Actions: see, state, picture, look, wait, click, drag, slide, select, choose, type, key, dismiss.
- The real pointer moves (Hyprland), the presses are Tk events on the widget under it, and each answer waits for the page to finish.
- It is for an assistant reviewing labels and thresholds while the person watches.
- **It refuses two things**: marking a folder OK, and switching the detector to a new model. Those stay the person's decisions.
- The Retrain page has a typed "Folder to add" field so its list can be filled without the file dialog.

## Labels

`uapd/labels/` is the contract between labelling and training.

- `Sample` and `Annotation`, and the native `labels.json` format.
- A reader for labelImg XML (the January 2025 labels that `best_map_model.pth` was trained on) and one for the older CSV label set.
- `review.py`: the `review.json` beside a folder's labels, holding the folder's verdict (ok, reject or draft) and its flagged frames.

**Drafts.** A label folder a person has not finished is a `draft`. Anything that writes labels nobody has checked (new stills, a model's guesses) must leave the folder a draft, so that unlabelled frames are never trained on as empty. `uapd train` leaves out drafts, rejected folders and flagged frames.

### From a chunk of the feed to labelled frames

1. **`stills.py`** turns a frame of a collected chunk into a folder of stills: that frame and every second frame within a quarter of a second each side, cropped as the detector crops.
2. **`prelabel.py`** (`uapd prelabel`) gives the folder its first labels from a region model.
3. **`follow.py`** (`uapd extend-stills`) adds the rest of the chunk to the folder, with the still's labels moved to follow the station. Frames it cannot follow are left out and recorded in `still.json`. The folder goes back to `draft`.

## Relabel

`uapd/app/relabel.py`. Three tabs.

### Labelled frames

Steps through a label folder with its boxes and outlines drawn, and writes `review.json`.

- **Click** outlines what is under the pointer with SAM 2. **Right-click** removes an outline or a box. Either works on one frame or on every frame of the folder, with one step of undo (`labels/edit.py`).
- **Drag** draws a box of the chosen class instead (`edit.add_box`). `td` and `nofeed` label the whole frame with one click.
- A clicked outline is cut out of the model's space and Earth outlines. Outlines with holes are stored as one polygon cut in to the hole.

How the station and space outlines are made:

- **The station is not outlined by SAM 2.** It is found by elimination: its box less the space and Earth outlines (`uapd masks --eliminate iss`, `eliminate_folder` in `labels/automask.py`). It is worked out again after every edit.
- **SAM 2 gets space wrong where a space box has a module in it** (it outlines the module). `uapd masks --fix-space` redoes those space outlines as dark sky (`fix_space_folder`). Sky washed out by glare stops being space under that rule, so the sunrise folders of `data/masks-jan` were left as SAM 2 made them.

### Captures

Plays the clips in `Detections/AVI` and writes one verdict per event to `<id>.verdict.json` (`app/captures.py`).

### Collected

`app/collected.py`.

- Starts and stops `uapd collect` and plays the chunks in `data/collected/chunks`.
- **Enter** turns the frame shown into a folder of stills in `data/collected/frames`. The folder gets first labels from the Detect page's model and opens in *Labelled frames* with "every frame of this folder" ticked, so each edit lands on the still and its neighbours.
- A new folder of stills is a `draft` until it is marked ok.

### Not built

Taking stills from a capture in `Detections/AVI`, and moving the points of an outline by hand. See `docs/V2_PLAN.md` section 10.

## Retrain

`uapd/train/`.

- `data.py` (folders to class ids, the split, the report) and `metrics.py` need no PyTorch.
- `rcnn.py` is the Faster R-CNN box trainer: the January 2025 script rebuilt (provenance in `docs/V2_PLAN.md` section 10). `yolo_seg.py` and `pixel_seg.py` are the others. `__init__.py` holds the trainer registry (`TRAINERS`) and the run folder.
- Training imports `regions/rcnn.py` only for `build_model` and `model_input`, so training and detection prepare frames with the same code. It reads `labels/` and writes a manifest (`regions/manifest.py`).
- `--baseline` scores an existing region model of any kind on the same frames, through `regions.load_region_model`. That is the one place training loads a detector's model.
- **Validation frames are split off by position within a folder, never at random.** Neighbouring video frames are near copies, so a random split would test on what was trained on.
- In the app, the Retrain page has a model-type choice and an optional settings file. The form's epochs, batch size and learning rate override that file.

**A trained model is a challenger.** Nothing may switch the detector to it automatically; that is the gate's job, and a person's.
