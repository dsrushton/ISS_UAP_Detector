# ISS UAP Detector — working brief

## What this project is

A detector that watches the ISS live feed for solid objects against the black of space that match nothing prosaic. V2 (branch `v2.0`) rebuilds it as a self-improving system. The design and milestones are in `docs/V2_PLAN.md`; read it before changing architecture.

Three rules from the plan that govern every change:

1. **We train a rejector, not a finder.** Real anomalies are almost never seen. The system learns what prosaic things look like (flare, ice, panel edge, debris, artifact) and surfaces what is left. Labelled data is a hard-negative stockpile.
2. **Decisions are temporal.** Candidates become tracks, tracks become events; events are what get classified, saved and labelled.
3. **Nothing is promoted without the gate.** A new model or parameter profile must reject more labelled junk without losing planted synthetic objects.

## Layout

- `uapd/` — the V2 package. This is where new work goes.
  - `config.py` — typed, immutable config; loaded once and passed explicitly
  - `pipeline.py` — the `Pipeline` interface and result types
  - `sources/` — frame sources (video file, frame folder)
  - `regions/` — region models; `rcnn.py` runs the V1 Faster R-CNN weights; `schedule.py` runs them in step (eval) or in a background thread (live)
  - `framestate.py` — whether a frame is searched (dark, no feed, no space)
  - `candidates.py` — full-resolution candidate generator; returns rejects with their gates. Its one edge gate is the distance from the top edge of the frame (`candidates.top_margin`), where the camera leaves artifacts; nearness to the station, the Earth and the other edges rejects nothing and is not measured
  - `tracking.py` — links detections into tracks; a track must persist for `tracking.confirm_frames` frames before it counts
  - `pipelines/` — runnable pipelines; `core.py` is V2, `legacy_v1.py` wraps the V1 detector
  - `events.py` — the data file written beside each recording
  - `runtime/live.py` — the live app: V2 detection behind the legacy window, recorder and restream. T plays `Config.source.test_clip` (`footage/synth/test_drift.mp4`, made from `profiles/test-drift.objects.json`) in the feed's place, frame for frame, then the legacy test frames; T again stops it. What is found in the clip, the test frames or a held test frame is drawn and reported ("Track N confirmed") but starts no capture: no recording, still or event file (`nothing_saved`), and a recording of the feed in progress is stopped when the test begins. An event of the feed whose lead-in frames were test material says so under `test_clip`
  - `runtime/panel.py` — the live app's control panel, a floating window (Hyprland is asked to float it) in place of the legacy V1 console: a sensitivity slider per class of each region model (writes the thresholds file beside the weights, as the Detect page's do, and re-reads it each second); the candidate gates as number fields and tick boxes, which reach the running detector through `PanelLink.settings` and `CorePipeline.set_candidates` (used at once, saved nowhere, listed in each event file under `candidate_settings`); and a box (F8) that holds the first test frame on screen
  - `runtime/rawclips.py` — the feed's own frames of each capture, nothing drawn on them, written as `<time>-capture<number>.mp4` with a data file into the collector's chunks folder (`capture.raw_clips_dir`), so false captures can be labelled from the Collected tab. Not written for test clips or a held test frame; deleted with a capture that started on the no-feed card (`capture.nofeed_discard_seconds`)
  - `runtime/collect.py` — the collector: saves a few seconds of the feed every so often, copied without re-encoding (ffmpeg), for labelling. Runs no model
  - `eval/headless.py` — the headless harness
  - `eval/tune.py` — `uapd tune`: tries settings of the brightness gates on planted clips, region models loaded once; a setting is kept only when it finds more planted objects without more tracks of other things. Writes a challenger profile, changes no default
  - `regions/thresholds.py` — the score threshold of each class of a region model, changeable while it runs, and the file beside the weights that overrides the defaults (`best.thresholds.json`)
  - `regions/manifest.py` — the JSON file beside a weights file: network kind, classes, input preparation, training record
  - `labels/` — the contract between labelling and training: `Sample`/`Annotation`, the native `labels.json` format, the labelImg XML reader (the January 2025 labels `best_map_model.pth` was trained on) and the reader for the older CSV label set; `stills.py` turns a frame of a collected chunk into a folder of stills to label, `prelabel.py` gives such a folder its first labels from a region model, `follow.py` adds the rest of the chunk to such a folder with the still's labels moved to follow the station (frames it cannot follow are left out and recorded in `still.json`; the folder goes back to `draft`)
  - `train/` — training. `data.py` (folders → class ids, split, report) and `metrics.py` need no PyTorch; `rcnn.py` is the Faster R-CNN box trainer (the January 2025 script rebuilt; provenance in `docs/V2_PLAN.md` section 10); `__init__.py` holds the trainer registry and the run folder
  - `app/` — the point-and-click app. `window.py` is Tk; `jobs.py` builds command lines and runs each branch as a child process
  - `app/pilot.py` — `uapd app --pilot` opens the app with a local socket, and `uapd pilot <action>` works the window through it as a person would (see, state, picture, look, wait, click, drag, slide, select, choose, type, key, dismiss): the real pointer moves (Hyprland), the presses are Tk events on the widget under it, and each answer waits for the page to finish. It is for an assistant reviewing labels and thresholds while the person watches. It refuses Folder OK and switching the detector to a new model: those stay the person's decisions. The Retrain page has a typed "Folder to add" field so its list can be filled without the file dialog
  - `timing.py` — the tally of what took how long (each frame, its candidate search, each run of each region model) that the pipeline and the models add to; the live app's performance report (`logs/perf_*.log`) and `run.timings_ms` of an eval report are made from it; the live report also gives the work of a frame by what the region models were doing meanwhile (none running, one running in the background, run inside the frame).
  - `synth.py` — synthetic objects (the gate's tripwire): `plant_clip` writes a video with moving dots, ovals and streaks planted on its sky and a truth file beside it; `score` says how many of them an eval report found and what stopped the rest; `plant_folder` copies a folder of labelled frames with objects planted in its space and the labels unchanged (a draft), for training a region model not to take small bright things for lens flares. Objects are drawn on sky only, so the station hides them. Clips for scoring (`footage/synth`) and folders for training (`data/synth/train`) come from different footage and are kept apart
  - `cli.py` — the `uapd` command
- `legacy/` — the V1 live app, with the July 2026 patch set applied (scale fix, 3-point contour minimum, working lens-flare guard, truthful `area`, dead-code cleanup). It is the app that runs day to day until V2 has a live runtime, and the baseline `uapd eval --pipeline legacy-v1` compares against. The original unpatched V1 is on `dev`. New work still goes in `uapd/`.
- `tests/` — pytest suite
- `docs/V2_PLAN.md` — architecture, data model, milestones, open decisions

## Commands

```bash
uv venv && uv pip install -e '.[torch,dev]'
pytest
ruff check .
uapd eval path/to/clip.mp4 --weights best_map_model.pth --out reports/clip.core.json
uapd eval path/to/clip.mp4 --pipeline legacy-v1 --weights best_map_model.pth --out reports/clip.v1.json
uapd config
uapd run                         # V2 live app, run from the repo root (q quits, s restreams, t test clip then test frames)
uapd run path/to/clip.mp4        # the same on a recorded clip
uapd run --restream              # the same, with the YouTube restream on from the first frame (the Detect page's "Start streaming" box)
uapd app                         # point-and-click app: Detect / Broadcast, Relabel, Retrain
uapd app --pilot                 # the same, and `uapd pilot see` / `click` / `slide lf 0.5` ... can work it
uapd collect                     # save 5 s of the live feed every 60 s into data/collected/chunks (needs ffmpeg, yt-dlp)
uapd prelabel data/collected/frames/<still> --weights models/<run>/best.pt   # first labels for a folder of stills
uapd extend-stills data/collected/frames             # label the rest of each chunk from its still (folders become drafts)
uapd synth clip footage/x.mp4 --out footage/synth/x.seed1.mp4      # plant objects; writes <out>.truth.json
uapd synth clip footage/x.mp4 --out footage/synth/test_drift.mp4 --objects-file profiles/test-drift.objects.json   # plant exactly the objects of a file
uapd eval footage/synth/x.seed1.mp4 --weights ... --frames all --out reports/synth/x.json
uapd synth score reports/synth/x.json footage/synth/x.seed1.mp4.truth.json   # recall on the planted objects
uapd tune footage/synth/tune/*.mp4 --weights ... --write-profile profiles/x.toml    # brightness settings against planted clips
uapd synth frames data/masks-jan/<folder> --out data/synth/train/<name>      # a planted copy to train on (a draft)
uapd train --data path/to/frames --check             # report what would be trained on
uapd train --data path/to/frames --baseline best_map_model.pth   # writes models/<run>/best.pth + best.json
python legacy/SOD_Main.py        # V1 live app, run from the repo root
```

`best_map_model.pth` is not in the repo; the download link is in `README.md`.

## Module boundaries

The three branches of the app stay separable. To work on one, read only its folder and the contract it shares:

- **Detect / Broadcast**: `runtime/`, `pipelines/`, `candidates.py`, `tracking.py`, `regions/`. Knows nothing about training.
- **Retrain**: `train/`, plus `labels/` (what it reads) and `regions/manifest.py` (what it writes). It imports `regions/rcnn.py` only for `build_model` and `model_input`, so training and detection prepare frames with the same code.
- **Two kinds of region model**, chosen by the manifest beside the weights (`regions/__init__.py`). Boxes: `rcnn-boxes` trainer, `regions/rcnn.py`. Boxes, several times faster: `yolo-boxes` trainer (the same file as `yolo-seg`, `train/yolo_seg.py`), `YoloBoxRegionModel` in `regions/yolo_seg.py`; like the outline model it has one confidence for every class, and `model_args.class_confidence` in the manifest sets it for single classes. Outlines: `yolo-seg` trainer (`train/yolo_seg.py`, ultralytics), `regions/yolo_seg.py`. A `Region` has an `outline` only from the second; everything that handles regions treats an empty outline as "the whole box", which is how the box path stays as it was: the search area (`candidates.build_search_area`), the records in reports and event files (`pipeline.region_record` adds `outline` only when there is one) and the live window (`runtime/live.draw_with_outlines` wraps the legacy drawing and passes box-only results straight through). The outline model's space, Earth and station masks are made whole before they are outlined (`regions/fields.py`): holes filled and narrow cuts closed, except where another mask of the frame covers the pixel, and except holes in space larger than `regions.space_hole_max`; `regions.field_fill = 0` turns it off. The outline model uses one confidence for every class (`model_args.confidence` in its manifest, default 0.4); `RegionConfig.thresholds` are the box model's. Two models can run together (`regions/combined.py`, `--second-weights`, the Detect page's second-model field): the second supplies lf, td, sun, nofeed and panel, the first the rest. `best_map_model.pth` is the usual second model, on its usual input: it then calls the night side total darkness, which stops detection, and that is wanted (`docs/V2_PLAN.md` section 11). `profiles/dual-models.toml` feeds it corrected colours instead, for comparison. Retrain in the app has a model-type choice and an optional settings file; the form's epochs, batch size and learning rate override that file.
- **A third kind, fields pixel by pixel** (`pixel-seg`; `docs/PER_PIXEL_SEG.md`): `train/pixel_seg.py` trains torchvision's DeepLabV3-MobileNetV3 to give every pixel one of space, Earth and station, and `regions/pixel_seg.py` returns each class's pieces as outlined `Region`s. It has no boxes, so a field does not end where a box ends. Labels become a class map in `labels/pixelmap.py`: pixels no outline covers, and those under lens flare, sun, total darkness and no-feed boxes, are "not known" and left out of the loss; they are never called station. Its thresholds are a probability cut-off per class (default 0.5): a pixel below it is in no region. Islands inside space no larger than `regions.space_hole_max` are given to space (`fields.fill_space_holes`), so a small object the model takes for station is still searched. Its training score is the mean overlap (IoU) of the three classes, stored under `map`; `--baseline` scores a region model of any kind on the same frames through `regions.load_region_model`, the one place training loads a detector's model. It supplies no lf, td, sun or nofeed: run a box model as the second model.
- **Relabel** (`uapd/app/relabel.py`): three tabs. *Labelled frames* steps through a label folder with its boxes and outlines drawn and writes `review.json` beside the labels (`uapd/labels/review.py`: folder ok or reject, flagged frames); `uapd train` leaves rejected folders and flagged frames out. *Captures* plays the clips in `Detections/AVI` and writes one verdict per event to `<id>.verdict.json` (`uapd/app/captures.py`). In an outlined folder a click outlines what is under the pointer with SAM 2 and a right-click removes an outline, on one frame or the whole folder, with one step of undo (`uapd/labels/edit.py`). The station is not outlined by SAM 2 but found by elimination: its box less the space and Earth outlines (`uapd masks --eliminate iss`, `eliminate_folder` in `uapd/labels/automask.py`), and it is worked out again after every edit. SAM 2 also gets space wrong where a space box has a module in it (it outlines the module), so `uapd masks --fix-space` redoes its space outlines as dark sky (`fix_space_folder`); sky washed out by glare stops being space under that rule, so the sunrise folders of `data/masks-jan` were left as SAM 2 made them. A clicked outline is cut out of the model's space and Earth outlines. Outlines with holes are stored as one polygon cut in to the hole. Dragging on a frame draws a box of the chosen class instead (`edit.add_box`); `td` and `nofeed` label the whole frame with one click; right-click removes boxes as well as outlines. *Collected* (`uapd/app/collected.py`) starts and stops `uapd collect`, plays the chunks in `data/collected/chunks`, and on Enter turns the frame shown into a folder of stills in `data/collected/frames` (`uapd/labels/stills.py`): that frame and every second frame within a quarter of a second each side, cropped as the detector crops. The folder gets first labels from the Detect page's model (`uapd prelabel`, a child process) and opens in *Labelled frames* with "every frame of this folder" ticked, so each edit lands on the still and its neighbours. A new folder of stills has the review verdict `draft` and `uapd train` leaves it out until it is marked ok. Relabel runs in the window's process, unlike the other two branches; the collector and `uapd prelabel` are child processes. Not built: taking stills from a capture in `Detections/AVI`, and moving the points of an outline by hand; see `docs/V2_PLAN.md` section 10.
- **App**: `app/` starts the others as `python -m uapd ...` processes and reads their output. It must not import them.

## Conventions

- Weights trained here carry a manifest (`best.pth` + `best.json`). The detector prepares frames as the manifest says. Weights with no manifest are the V1 weights and get V1's input (`legacy-v1`: BGR, normalised twice). They were trained on RGB, normalised twice; `regions.input = "rgb-normalized"` in a profile runs them that way. Do not change the default without a comparison on live clips: the thresholds were tuned on the BGR behaviour. New model types add a manifest `kind`, a loader in `regions.load_region_model` and a trainer in `train.TRAINERS`.
- Score thresholds belong to a weights file, not to a class: the two kinds of model score on different scales. Defaults come from `RegionConfig.thresholds` (Faster R-CNN) or the manifest (YOLO); `best.thresholds.json` beside the weights overrides them, is written by the Detect page's sliders and is re-read by a running detector. The YOLO models are run at a floor of 0.05 and filtered afterwards, and every model keeps its last frame's raw predictions, so a changed threshold takes effect without running the model (`refilter`); the pipeline rebuilds the search area when it does. Each event file lists the thresholds in force during it. Relabel's sliders save nothing: they label the frame shown again (`uapd prelabel --frame --threshold`, a child process), and `max_boxes` does not apply to labelling.
- A trained model is a challenger. Do not make anything switch the detector to it automatically; that is the gate's job.
- Validation frames are split off by position within a folder, never at random: neighbouring video frames are near copies.
- Configuration comes from a `Config` object passed in. Never read settings at import time and never add module-level mutable settings. (V1's `from SOD_Constants import X` froze values at import, so live edits never reached half the system.)
- All pixel measurements are in full-resolution pixels of the cropped frame. If an image is downscaled for speed, scale measurements back before comparing or storing them.
- Every stored measurement must be the exact value that was used to make the decision.
- Record rejected candidates and the gate that rejected them; do not drop them silently. The one exception is by count: candidates whose brightest pixel is below `min_contrast` (about 90 specks of 1–2 px noise per live frame) are tallied per frame as `faint`, not recorded one by one.
- A label folder a person has not finished is a `draft` (`review.json`). Anything that writes labels nobody has checked (new stills, model guesses) must leave the folder a draft, so that unlabelled frames are never trained on as empty.
- The live feed is 30 fps camera footage sent at 60 fps, so each camera frame arrives twice. The copies are not identical: a line along the top edge of the picture changes every frame, and below it a copy still differs from its original by encoding noise (hundreds of pixels by more than 12 of 255). The feed is also not always doubled: in some collected chunks every frame is as new as the next. Do not rely on detecting repeated frames. The detector works on every frame; evaluating every 2nd one was built and removed on 11 December 2026 because it lost planted objects (`docs/V2_PLAN.md` section 13).
- Anything that produces output records the versions behind it: config fingerprint, model weights hash, code commit.
- Each milestone must be verifiable headlessly with `uapd eval`. New pipeline stages implement `uapd.pipeline.Pipeline` and register in `uapd/pipelines/__init__.py`.
- No self-training on anomaly positives. Pseudo-labels are allowed only for distilling the region model on abundant region classes.
- Keep tests free of the GPU, the weights file and the network. `tests/test_legacy_v1.py` shows how to drive real detection code with the model stubbed.

## Known V1 behaviour (do not port)

Fixed in `legacy/` by the July 2026 patch set, still present on `dev`:

- Candidates were measured on a 0.6× image but checked against full-scale thresholds, so the real minimum object size was about 8 px, not 5.
- A candidate needed at least 10 contour points, which rejected small and square-edged objects.
- The lens-flare guard was inert. In `legacy/` it now skips anomaly detection while `MAX_LENS_FLARES` or more flares are present.
- Saved `area` was the bounding-box area. It is now the contour area that gated the detection, with `bbox_area` beside it.

Still in `legacy/`. V2 code must not reproduce these:

- Detection still runs on a 0.6× image; sizes are scaled back before the gates, so small objects are measured coarsely.
- The live feed URL is hard-coded in `legacy/SOD_Main.py`; V2 keeps it in `Config.source.live_url`.
- The background ring is built with the morphology kernel (size 1), so it is empty: `bg_brightness` is always 0, `contrast` equals object brightness and `MAX_BG_BRIGHTNESS` never rejects anything.
- Area is `cv2.contourArea`, which is 16 for a 5×5 px object, so `MIN_CONTOUR_AREA = 25` rejects it. V2 counts pixels.
- The first RCNN run happens on frame 120, so the first two seconds of any run have no regions.
- `legacy/Context.md` states thresholds and cadences that no longer match the code. Trust `legacy/SOD_Constants.py`.
