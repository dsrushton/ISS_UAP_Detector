# ISS UAP Detector V2.0 — rewrite plan

Status: M0 built; M1 onward planned. Branch: `v2.0` (cut from `dev` at `3d46021`). Merged into `main` on 15 December 2026; the V1 `main` is kept as the branch `legacy-v1` and the tag `v1.0`. The `dev` branch was deleted on 16 December 2026; where this plan says `dev`, read the commit `3d46021`, which is in the history of `main`.
Source of the design: the "Self-improving UAP detection system architecture" discussion, mapped onto the V1 code as it stands on `dev`.

## 1. What V2 is

V1 is a detector with hand-tuned thresholds. V2 is a **data flywheel**: capture → review → retrain → better capture.

Three principles drive every decision below:

1. **We are training a rejector, not a finder.** Real anomalies are almost never seen, so the system learns what prosaic things look like (flare, ice, panel edge, debris, artifact) and surfaces the residue that matches nothing. The labelled data is a hard-negative stockpile.
2. **The intelligence is temporal.** Single-frame thresholds cannot tell compression noise from an object. Candidates become tracks, tracks become events, and events are what get classified, saved and labelled.
3. **Nothing is promoted without passing a gate.** Every new model or threshold profile must reject more labelled junk *without losing planted synthetic objects*, or it is rolled back automatically.

## 2. Pipeline

```
frame source (live / file / folder)
  → frame state      nofeed / total-darkness check, no model needed
  → region model     space / earth / iss / panel / sun / lf   (RCNN first, YOLO-seg later)
  → candidates       contour + brightness inside the space mask, permissive
  → tracker          IoU association across frames
  → events           tracks that persist N frames
  → event classifier verdict + score                          (threshold profile first, GBM later)
  → capture          clip + keyframes + JSON sidecar + SQLite row
  → review viewer    one verdict per event, FP taxonomy
  → retrain + gate   golden set + synthetic recall → promote or roll back
```

What changes from V1 at each stage:

| Stage | V1 today | V2 |
|---|---|---|
| Frame state | `td` and `nofeed` are RCNN classes | Cheap histogram check per frame |
| Regions | Faster R-CNN boxes every 120 frames, consumed stale, with a caching layer to cope | Same RCNN behind an interface at first; YOLO-seg masks every frame later, which removes the caching layer |
| Candidates | Gate cascade that drops rejects silently, capped at 2 per frame | Permissive generator that records every candidate with its full measurement vector and which gate it failed |
| Temporal | None | IoU tracker; persistence gating kills single-frame noise before anything is saved |
| Decision | AND-ed constants in `SOD_Constants.py` | Versioned profile, then a gradient-boosted classifier on track features |
| Storage | Numbered JPG/AVI files | Event folder + sidecar + SQLite index |
| Review | None | Built-in viewer, event-level verdicts |
| Learning | Manual console tweaks | Retrain after each review session, gated |

## 3. Package layout

```
uapd/
  config.py          typed config object, loaded from a versioned profile file; no import-time snapshots
  sources/           youtube, file, frame folder — one FrameSource interface
  framestate.py      nofeed / darkness
  regions/           base interface, rcnn.py (V1 weights), yolo_seg.py (outlines and YOLO boxes)
  candidates.py      contour/brightness generator, ported from V1 detect_anomalies
  tracking.py        IoU tracker, track features
  events.py          event lifecycle, pre/post buffer
  classify/          thresholds.py, gbm.py, registry.py (champion/challenger)
  store/             sidecar.py, db.py (SQLite), dataset.py (snapshots)
  synth.py           synthetic object injection
  eval/              headless.py, gate.py
  viewer/            FastAPI app + single-page UI
  train/             filter.py (GBM), regions.py (detector fine-tune / distillation)
  runtime/           live loop, display, recording, YouTube restream
  cli.py             uapd run | eval | review | train | promote
tests/
docs/
```

V1's `SOD_*.py` files stay untouched on `dev`. On `v2.0` they live in `legacy/`, where the headless harness runs them for comparison, and are deleted when V2 reaches parity. Since M1, `legacy/` carries the July 2026 patch set (scale fix, 3-point contour minimum, working flare guard, truthful `area`, cleanup), because it is the only live app until M2. The baseline in `uapd eval --pipeline legacy-v1` is therefore patched V1; unpatched V1 is on `dev`.

## 4. What is ported, rewritten, or dropped

**Ported (the designs are sound):**
- Async region inference with a size-1 queue
- Rolling pre-buffer and post-detection continuation for clips
- Threaded save queue
- Max-RGB brightness channel and the dark-region / bright-pixel mask logic
- Cheap-to-expensive ordering of checks
- YouTube restream and broadcast rotation (`SOD_Stream.py`, `SOD_YouTubeAPI.py`), moved under `runtime/` with minimal change

**Rewritten:**
- `SOD_Constants.py` singleton → config object passed explicitly. Fixes the V1 problem that console edits never reach modules that did `from SOD_Constants import X`.
- `SOD_Main.py` (1,166 lines) → small runtime loop over the pipeline stages
- `SOD_Console.py` (Tk) → parameter panel inside the viewer
- `SOD_Capture.py` / `SOD_Video.py` file numbering → event store

**V1 defects that must not be carried over:**
- Scale mismatch: candidates are measured on a 0.6× image but `analyze_object` applies full-scale thresholds, so the real minimum size is about 8 px, not 5. This discards the small, faint objects the project exists to find. V2 measures everything in full-resolution pixels.
- `len(contour) < 10` point-count gate, which also biases against small objects
- Empty background ring (found during M1): the ring is dilated with the size-1 morphology kernel, so `bg_brightness` is always 0, `contrast` is just object brightness and `MAX_BG_BRIGHTNESS` is inert
- `cv2.contourArea` as the area (found during M1): a 5×5 px object measures 16 and fails `MIN_CONTOUR_AREA = 25`. V2 counts the pixels the object covers
- Flare guard that does nothing: `skip_save`, `consecutive_lf` and `lf_pause_until` are written but never read
- Saved `area` is overwritten with bounding-box area, so metadata does not match what gated the detection
- `gpu_crop_frame` (slower than a slice), repeated re-cropping, per-frame `import`
- Dead code: `crop_and_prepare_for_rcnn`, `_combine_overlapping_boxes`, `force_rcnn_detection`, `pause_capture`, duplicate burst logic, commented-out logger calls, the second timing system in Main
- `Context.md`, which states thresholds and cadences that no longer match the code. Replaced by `CLAUDE.md` + this plan.

## 5. Data model

**Sidecar (one JSON per event, next to its clip):**
- event id, start/end time, source, frame range
- per-frame track: box, centroid, measurement vector (width, height, contour area, aspect ratio, object brightness, background brightness, contrast, distance from the top edge of the frame, distance to nearest `lf`/`panel`/`iss` region)
- track features: duration, velocity, direction consistency, brightness profile, size change
- region context: classes, boxes/masks, scores at event start
- versions: region model, classifier, config profile, code commit
- classifier score and which gates passed or failed

Every value stored is exactly the value that was used to decide.

**SQLite tables:** `events`, `verdicts`, `models`, `profiles`, `eval_runs`, `golden_set`.

**Verdict taxonomy (starting set, editable):** `unknown-interesting`, `flare`, `ice`, `panel-edge`, `iss-structure`, `debris`, `earth-limb`, `star-or-planet`, `compression-artifact`, `hot-pixel`, `other-prosaic`.

**Labelling units:**
- Event verdict: one click, propagates to every frame in the track
- Whole-frame "nothing real here": free background data for detector training
- Boxes: only keyframe + interpolation, only when region-detector training needs them
- Masks: only for large regions, assisted (SAM2 inside CVAT or Label Studio), never for tiny targets

## 6. Evaluation gate

The gate scores a candidate model or profile on two things:

1. **Junk rejection** on a frozen golden set of labelled negatives, reported per taxonomy class
2. **Synthetic recall**: small moving dots with plausible size, brightness and trajectory planted into real archived footage. This is the tripwire against a rejector that grows greedy and starts eating the unknown space.

Promotion rule: the challenger must not lose synthetic recall beyond a set tolerance and must improve junk rejection. Otherwise the champion stays. Every run is recorded in `eval_runs`.

The golden set never enters training.

## 7. Milestones

Each milestone ends in something runnable and verifiable without a display.

**M0 — Skeleton and harness** (done)
- Package scaffold, `pyproject.toml`, config object, `CLAUDE.md`, tests wired up
- `uapd eval`: run a pipeline headlessly over a clip or frame folder and write detections + metrics to JSON
- Harness can run V1 from `legacy/` so later milestones have a baseline
- Remove committed `__pycache__`

**M1 — Core pipeline port** (built; check on real footage outstanding)
- Frame sources, frame state, RCNN region adapter, candidate generator with the scale fix
- Every candidate logged with its measurement vector and failed gate
- Check: on the same clips, V2 finds everything V1 finds plus additional small objects; differences are inspected by eye
- Status: `uapd eval --pipeline core` runs the pipeline; tests cover it on synthetic frames, including a side-by-side with V1. The check on real clips needs `best_map_model.pth` and archived footage.
- Deliberate differences from V1, to be judged in that check:
  - Contrast is now object minus a real background ring, so it reads up to about 10 lower than V1's (the ring lies in dark space, at or below `dark_region_threshold`). Objects with brightness 23–33 that V1 accepted can fail `min_contrast = 23`.
  - No limit of 2 accepted candidates per frame; up to `max_candidates` (200) are measured.
  - Until 16 December 2026 lens flares did not stop the search. Since then `regions.max_lens_flares` or more in a frame do (5 by default, 0 = never; frame state `flares`). The flare count is recorded per frame; candidates overlapping a flare box are still rejected.
  - Regions run in step with the frames (first frame, then every `cycle_frames`) rather than in a background thread. The async worker returns with the live runtime in M2.
  - `regions.max_boxes` is applied (best 10 regions); V1 never applied `MAX_RCNN_BOXES`.
  - Frame state still comes from the region model (`td`, `nofeed`); the histogram check waits for footage to tune it on.

**M2 — Tracker, events, store** (tracker, live app and per-recording data file built; SQLite index and flare handling outstanding)
- Built: `uapd/tracking.py`. Accepted candidates are matched to tracks by box distance (`tracking.match_distance`, 20 px). A track counts as a detection once seen on `tracking.confirm_frames` (3) frames; the feed doubles each camera frame, so a one-camera-frame flash is seen on 2 and ends as a counted transient. Tracks survive `max_missed_frames` (2). Not handled yet: stuck hot pixels, which persist and pass.
- Built: background region inference (`regions/schedule.py`) and faint-candidate tallying, both needed for live speed (about 1.5 ms per frame on a live clip).
- Built: `uapd run` (`runtime/live.py`). The legacy main loop, display, recorder, capture and restream are reused unchanged; only the detector is replaced. A recording starts for a confirmed track only. An event is one recording, with `Detections/AVI/NNNNN.json` beside the clip (`events.py`): versions, config, regions, and per-frame detections, pending detections, rejects and ended tracks, including the 3 seconds before the recording.
- Order agreed after M1: live app first, reusing the legacy display, recording and restream code around the V2 core, with a data file per recording; then the review viewer and importer; then the gate and learned filter.
- IoU tracker, persistence gating, event lifecycle with pre/post buffer
- Sidecars and SQLite index
- Working flare handling, decided from data rather than the dead V1 heuristic
- Live runtime: display, recording, restream — V2 can replace V1 for daily running here

**M3 — Review viewer**
- FastAPI + single page: event list, clip playback, verdict buttons, keyboard shortcuts
- Queue sorted by uncertainty once a classifier exists; by time until then
- Parameter panel replacing the Tk console
- Importer that turns existing V1 `Detections/` captures into reviewable events (features limited to what can be recomputed)

**M4 — Synthetic injection and the gate**
- `synth.py`, built from V1's test-frame injection idea
- Golden-set tooling, `uapd eval --gate`, model/profile registry with promote and rollback

**M5 — Learned filter**
- Threshold-profile optimiser (Optuna) as the first automatic step
- Gradient-boosted classifier on track features, retrained after each review session, gated
- Auto-dismissal of very-high-confidence known junk, with a sampled spot-check stream so drift cannot hide

**M6 — Per-frame region model**
- Distil the RCNN into a YOLO-seg model from pseudo-labels on archived footage, corrected in the viewer
- Promote only after it beats the RCNN on the golden set
- Delete the stale-mask caching path

**Deferred until the GBM plateaus:** frozen-embedding memory bank for nearest-neighbour FP dismissal; open-set / novelty scoring (one-class models, reconstruction error) as an extra signal on the residue.

## 8. Decisions to confirm

Defaults are chosen so work can start; change any of them before M1.

| Decision | Default |
|---|---|
| Rewrite style | New `uapd/` package beside V1, V1 kept in `legacy/` as the baseline until parity |
| Python / tooling | Python 3.11, `uv`, `pyproject.toml`, `ruff`, `pytest` |
| Viewer | Custom FastAPI viewer for event verdicts; export to CVAT or Label Studio only for box and mask editing |
| First learned filter | LightGBM on track features |
| Dataset versioning | Dated snapshots tracked in SQLite; add DVC only if the dataset outgrows that |
| YOLO licence | Ultralytics is AGPL-3.0. Fine for a public repo under a compatible licence; needs a decision if the project should be licensed otherwise |
| Self-training | Never for anomaly positives. Allowed only for RCNN → YOLO distillation on abundant region classes |

## 9. Needed from outside the repo

- `best_map_model.pth` (linked from the README) for M1 onward
- Archived footage: clean passes, flare storms, ice events — the baseline clips for the harness and the raw material for the golden set
- Existing `Detections/` captures, to seed the hard-negative stockpile through the M3 importer
- The patched files, `CLAUDE.md` and `TASKS.md` from the earlier discussion, if you want them folded in; none of them are in the repo
- A GPU machine for anything that runs the region model; this plan was written without running V1

## 10. The app, training and labelling (added November 2026)

`uapd app` opens a window with three branches. Each branch is a separate process started from the window, so they share only files and command lines.

| Branch | Runs | State |
|---|---|---|
| Detect / Broadcast | `uapd run` | Built (M2 live app) |
| Relabel captures | in the window | Viewer, review marks, verdicts, click outlines, drawn boxes, and stills from collected chunks built; stills from captures and moving outline points by hand not built |
| Retrain | `uapd train` | Built for the region model with boxes |

This replaces the FastAPI viewer of section 3 as the planned front end unless clip review turns out to need a browser.

### Where `best_map_model.pth` came from

Established on 25 November 2026 on the Windows drive, by file hash and not by name:

- The weights (SHA-256 `3de9a200d5a8…`) are byte-identical to `Desktop/Workspace/UAP_Python_2/trainJan10_bb-12e-Full-NoMoon-NoColorJitter/best_map_model.pth`, saved 2025-01-10.
- The script is `Desktop/Workspace/MTLiens/Pytorch_Training_Jan25.py`, the only file whose `working_dir` is that folder. It was saved 15 minutes after the weights, and says 20 epochs where the folder name says 12, so a setting may have changed after the run.
- Labels: labelImg XML files in a `2ndTrainingXMLs` subfolder of each frame folder. 27 frame folders under `UAP_Python_2`, 7,994 labelled frames. The `bboxes_N.csv` files beside the frames are the older August 2024 label set (10 classes) and were not used. `moon` boxes (215) were skipped.
- Recipe: COCO-pretrained `fasterrcnn_resnet50_fpn` with a 9-output head, Adam at 0.0001, batch 8, mixed precision, gradients clipped at 1.0, random horizontal and vertical flips, colour jitter off.
- The notebook in the `ISS_Object_Detect` repository is the August 2024 version and did not make these weights.

Colour order, measured on 800 of those labelled frames with the deployed weights: fed BGR as the V1 app does, 90.0% of labelled boxes are found (lens flares 74.0%); fed RGB as trained, 99.9% (lens flares 99.5%). The frames were training frames, so the gap on live footage will be smaller. The earlier run scripts converted BGR to RGB; the V1 app dropped the conversion. So the reversal is in detection, not training.

### Training

- `uapd train --data <folders>` writes `models/<date>-<kind>/` with `run.json`, `last.pth` and `best.pth`, each with a manifest (`.json`).
- It reads the January XML labels in place (`2ndTrainingXMLs`), and prefers them to the old CSVs in the same folder. Unknown labels such as `moon` are left out and counted.
- First trainer: `rcnn-boxes`, the January script rebuilt with the same recipe as its defaults. Faults removed: the random split leaked near-identical frames into validation; validation frames were flipped; the learning rate was cut while the model improved (`ReduceLROnPlateau(mode="min")` stepped with an accuracy); the class weighting multiplied the whole loss by one number; frames were normalised twice.
- Input modes (`uapd/regions/manifest.py`): new weights declare `rgb` (normalised once) in their manifest and the detector follows it. `best_map_model.pth` has no manifest and still gets `legacy-v1` (BGR, normalised twice), because every threshold was tuned on that. `regions.input = "rgb-normalized"` in a profile runs it on the input it was trained on; compare with `uapd eval` on live clips before making that the default.
- Score: mAP at IoU 0.5 on validation frames taken from the end of each folder. `--baseline` scores existing weights on the same frames; for the V1 weights it reports both inputs. That comparison is not the gate of section 6, and the baseline has seen those frames in training.
- Adding a model type (a segmentation model, say): a trainer in `uapd.train.TRAINERS`, a manifest `kind`, a loader in `uapd.regions.load_region_model`. The run folder, CLI and app do not change.

### Labelling contract

Trainers read `uapd.labels.Sample` objects: an image, a clip group, and annotations. An annotation has a label, a bounding box and a `kind` (`box`, `polygon`, `mask`); polygons and masks also carry a box, so box trainers can use data labelled for segmentation.

Two kinds of label, kept apart:

1. **Event verdicts** (rejector data): one verdict per recording from the taxonomy in section 5, stored beside the event's data file. This is the hard-negative stockpile for the learned filter (M5). It never trains the region model.
2. **Frame annotations** (region-model data): boxes now, masks later, stored as `labels.json` per folder of frames. `uapd train` already reads this, the January labelImg XML folders and the older CSV folders.

What Relabel needs to do, in build order (1 and 2 are built, as is a viewer for label folders with review marks that `uapd train` honours; a capture is played as recorded, with the boxes already drawn in it, not redrawn from the data file):

1. List recordings in `Detections/AVI` with their data files; play a clip with the detector's boxes drawn from the data file.
2. One-key verdict per event; write it to a verdict file beside the clip (and to SQLite when the index exists).
3. Export chosen frames of a clip to a frame folder, pre-filled with the current model's regions (`source: "model:<hash>"`), for correction by hand (`source: "human"`). Only human-checked frames are used for training. Built for collected chunks (see "Collecting new data"); not for captures.
4. Box editing on a frame: built (drag to draw, right-click to remove). Outlines are edited by click with SAM 2 in the app; moving single points of an outline is not built.

Open questions for Relabel: whether frames exported from recordings are cropped the same way as the old training frames (`uapd train --check` reports frame sizes per folder); whether to train `moon` once there are more than 215 boxes.

### Collecting new data (added 7 December 2026)

`uapd collect` saves 5 seconds of the live feed once a minute (both adjustable) to `data/collected/chunks/<date>/<time>.mp4`, with a data file beside each. The video is the feed's own, copied by ffmpeg without decoding, so a chunk is exactly what the detector would have been sent and collecting costs next to nothing beside a running detector. It runs no model.

In Relabel, the *Collected* tab starts and stops the collector, plays the chunks, and on Enter turns the frame shown into a label folder, `data/collected/frames/<chunk>_f<frame>/`:

- The folder holds that frame and every second frame within a quarter of a second each side (15 frames at the feed's 60 fps; every second one because each camera frame is sent twice). The scene barely moves in that time, so an edit made with "every frame of this folder" ticked labels all of them: one labelled still gives 15 training frames. Outlines made by click are found afresh on each frame; drawn boxes are copied as drawn.
- Frames are cropped with `Config.frame` (165 px left, 176 px right), as the detector crops, and saved as JPEG at quality 95. `still.json` records the chunk, frame numbers, crop and versions.
- The Detect page's model gives the folder its first labels (`uapd prelabel`, source `model:<hash>`); a person corrects them. This is step 3 of the build order below, for chunks instead of captures.
- The folder starts with the review verdict `draft` and is left out of training until marked ok. Without that, frames nobody had labelled would be trained on as containing nothing.

Things to settle as this is used:

- **Validation.** The split by position takes the last frames of each folder. In a 15-frame folder those are near copies of the training frames, so the score is flattered. Hold out whole folders instead (`val_folders` in the training settings file); a way to hold out by chunk or by day would be better.
- **Frame size.** Stills are 939 x 720. Whether the January 2025 frames were cropped the same way is still the open question below; `uapd train --check` warns when folders differ.
- **Disk.** A chunk is a few megabytes; a day at the default rate is 1,440 chunks. Nothing prunes chunks yet.
- Stills cannot yet be taken from captures in `Detections/AVI` (those clips have the detector's boxes drawn into them).

## 11. Parked: region memory through darkness (noted 27 November 2026)

Not designed or built. To be taken up if running two region models together (`--second-weights`, section 10 and `uapd/regions/combined.py`) proves efficient enough in live use.

**Why total darkness stops detection, and why that is worth keeping.** With no light, the region model relabels the Earth as space. Lightning and large cities on the night-side Earth then sit inside the search area and are flagged. In darkness the camera also records heavy cosmic-ray hits. So a `td` (total darkness) region from the box model arresting detection has been valuable, and it should stay the default behaviour.

**The idea.** Keep a memory of the regions from before the darkness began - where the Earth, the station and space were while they could still be told apart - and use it during darkness, in place of stopping altogether or of trusting what the model says in the dark. Detection could then continue in the remembered space and stay out of the remembered Earth.

**Open points for when it is designed.**
- The camera view must not have changed since the memory was taken; a camera switch or a zoom has to drop it.
- The Earth's limb moves as the station orbits, so a remembered Earth outline ages. How long it stays usable is not known.
- Cosmic-ray hits are single-frame events anywhere in the frame; the tracker's confirmation over several frames already rejects most of them, but that has not been measured in darkness.
- The outline model gives the shapes the memory would hold; the box model gives the `td` signal that says when to use it. That is the two-model arrangement.

## 12. Training notes to act on (noted 7 December 2026)

From a review of the trainers. Checked against the code; nothing here is built yet.

**Outline trainer (`uapd/train/yolo_seg.py`).**
- It passes only epochs, image size, batch, patience, flips, colour jitter, workers and seed to ultralytics. `optimizer`, `learning_rate`, `momentum`, `weight_decay`, `warmup_steps`, `lr_drop_at`, `grad_clip` and `amp` never arrive, yet the manifest records the whole `TrainConfig` as if they had. That breaks the rule that a stored value is the value used. To do: record the arguments ultralytics really used (its `args.yaml`, and the optimizer it chose) in the manifest, and pass the optimizer settings on only when a settings file sets them. Do not force Adam at 0.0001 on it: that figure is the box trainer's recipe.
- With `optimizer: auto`, ultralytics ignores `lr0` and picks its own optimizer and rate, so the `lr0: 0.01` in `args.yaml` is probably not what ran either. The run's log line starting `optimizer:` says what did.
- Mosaic is on by default (1.0): four frames stitched into one. That makes `td` and `nofeed` a quarter of a frame instead of all of it, and puts Earth, space and horizon in arrangements the camera never produces. Random scale (0.5) and translate (0.1) are on as well. To do: make all three settings, and compare a run with mosaic off on the same validation frames. This is worth trying before any new data.
- `erasing: 0.4` in `args.yaml` applies to ultralytics' classification training only (to be confirmed against its documentation); nothing to change for it.

**Box trainer (`uapd/train/rcnn.py`).**
- `workers` is 0 by default (`uapd/train/config.py`), so every frame is read and decoded on the main thread; from the NTFS drive an epoch took about 13 minutes on the RTX 3060. To do: a `--workers` flag and a higher default on Linux. Copying the frames to the Linux disk helps as much again.
- Taking every Nth frame of each folder per epoch, with the offset moving each epoch, would shorten epochs so that validation and early stopping act more often. It does not reduce overfitting for the same number of steps; more varied folders do that.
- `scheduler.step()` runs even when the gradient scaler skips an optimizer step. The schedule is a function of the step count, so this is harmless; a non-finite loss already stops the run. No change planned.

## 13. Parked: brief flashes starting recordings, and duplicate frames (noted 27 November 2026)

Not fixed. A change of `tracking.confirm_frames` from 3 to 5 was tried and rolled back the same evening in favour of the approach below, to be taken up later.

**What was seen.** On the evening of 27 November 2026, in a very dark and noisy scene, 36 of 38 recordings were started only by a track that lasted 3 or 4 feed frames. The persistence rule itself (`tracking.confirm_frames = 3`) had not changed.

**Why.** The live feed is 30 fps camera footage sent at 60 fps: each camera frame arrives twice (292 of 600 frames of a live grab were copies of the frame before; the copies differ only by a line along the top edge). A one-camera-frame flash is therefore seen on 2 feed frames. A different flash within `match_distance` (20 px) on the next camera frame is linked to it and makes the third. In those short tracks the spot jumps 17 to 60 px partway through. In a scene with a flash on about one frame in five this happens constantly.

**The approach to build (the user's).** Do not process the duplicate frames at all: detect and track on each camera frame once, then double the frames again afterwards for the window, the recording and the restream. Persistence is then counted in real camera frames, and the detector does half the work.

**For reference, the stopgap that was measured.** Replaying the 38 recordings' saved candidates through the tracker: recordings started only by a brief track were 36 at 3 frames, 14 at 4, 6 at 5 and 6 at 6; all 106 long-lived tracks were kept at every setting. Linking only within 6 px (at 3 frames) left 26. On the planted-dot demo the dot was still found on 418 of 422 frames at 5, against 420 at 3.

**Open points.** How to recognise a copy reliably (the top-edge line changes on every frame, so compare the picture below it); what to do when the feed is not doubled (a recorded clip at its true frame rate); the frame counts in `capture` and `regions.cycle_frames` are in feed frames today. The same evening's scene was very dark (mean brightness 13 of 255) and neither region model reported total darkness, which belongs with section 11.

**Built and removed on 11 December 2026.** A setting (`frame.evaluate_fps = 30`) made the detector work on every 2nd frame of a 60-a-second source, with the frames between repeating the result before. Frames are taken by count and not by recognising copies, because the collected chunks of 7 and 8 December showed copies are never exact (a copy differs from its original by a third as much as a new frame does, with hundreds of pixels off by more than 12 of 255) and the feed is not always doubled (of 24 chunks looked at: 5 clearly doubled, 7 with every frame as new as the next, 4 still pictures, 8 not clear). Taking every 2nd frame sees each camera frame once whichever of a pair it lands on. It did not pass the gate: planted objects found at every frame and at 30 a second were 4 and 4 of 4 (`test_drift`), 12 and 12 of 16 (`limb_night.seed1`), 14 and 12 of 16 (`station_day.seed2`; 13 with `confirm_frames = 2`), with no tracks of other things. Part of that loss may be the planted clips' own: their objects move on every frame of a 60-a-second clip, which a doubled feed's would not. The setting and its code were taken out the same day; the detector works on every frame. A measure of how much each frame differs from the one before, to say whether the feed is doubled at that hour, went with it; skipping copies some other way is left for later. What was kept: the live performance report says how many frames were evaluated and how long each region model takes; on the same day the loop handled 51 of the feed's 60 frames a second, at 18 ms a frame of which drawing was 9.5, the window 5.2 and detection 1.3.

## 13. YOLO box model (built 8 December 2026)

A third kind of region model, `yolo-boxes`: boxes only, like the Faster R-CNN, from the same library as the outline model. It exists because the box model's job has shrunk to lens flares, total darkness, the sun and the no-feed screen (the outline model has space, Earth and the station), and a YOLO model is several times faster per frame, so those can be checked more often. Whether it is as good is not known yet; runs are logged in `docs/BOX_RUNS.md`.

- **Train:** `uapd train --kind yolo-boxes`, or "Boxes (YOLO)" on the Retrain page. The trainer is the outline trainer (`uapd/train/yolo_seg.py`, `train_yolo`) with box label lines, the detection start weights (`yolo11s.pt`, downloaded once) and box mAP as the score shown. A label with an outline is trained as the box around it. `profiles/train-boxes-ltsn-yolo.sh` is the first run's setup.
- **Detect:** the manifest's `kind` picks `YoloBoxRegionModel` (`uapd/regions/yolo_seg.py`). It goes in either model field, so the pairing "outline model first, box model second" works with it as with `best_map_model.pth`.
- **Confidence:** one value for every class, `model_args.confidence` in the manifest (0.4 if absent), and `model_args.class_confidence` (`{"lf": 0.7}`) for single classes. This applies to the outline model as well. `RegionConfig.thresholds`, including the 0.99 for lens flares, are the Faster R-CNN's and are not used.
- **Total darkness** is labelled where the dark is, not always over the whole frame, and the detector acts when it covers half. A box model that finds darkness as it starts is wanted, so stitched training pictures (mosaic) are left on.
- **Not built:** scoring the model in use beside a YOLO run (`--baseline` is the Faster R-CNN trainer's). To compare a YOLO box model with a Faster R-CNN one, score both the same way on the same frames after training.
- **Before it replaces anything:** try it on a night clip (the model in use calls the night side total darkness, which stops detection, and that is wanted) and set its confidences on live clips. It is a challenger like any trained model.

## 14. Later: more classes for the box model (idea, 8 December 2026)

Not planned or started; noted so it is not forgotten. With space, Earth and the station handled by the outline model, the box model has room for more prosaic things to rule out, added as footage of them turns up:

- the moon;
- large patches of glare;
- small shadowed pieces of the station.
