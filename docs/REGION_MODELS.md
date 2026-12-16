# Region models

A region model looks at a frame and marks what is where: space, the Earth, the station, the sun, lens flares, solar panels, total darkness, no feed. The detector searches only space, so these models decide where it looks.

Code: `uapd/regions/`. Training is in `uapd/train/` and described in [APP.md](APP.md).

A word on names: in this project "panel" alone is ambiguous. The class `panel` is a **solar panel**. The window with sliders is the **control panel** ([LIVE_APP.md](LIVE_APP.md)).

## The kinds: boxes (two networks), outlines, pixel by pixel

Which kind a weights file is comes from the manifest beside it (`regions/__init__.py`, `regions.load_region_model`).

| Kind | Trainer | Detector code | What it gives |
|---|---|---|---|
| Boxes (Faster R-CNN) | `rcnn-boxes` (`train/rcnn.py`) | `regions/rcnn.py` | A rectangle per region |
| Boxes (YOLO), several times faster | `yolo-boxes` (`train/yolo_seg.py`) | `YoloBoxRegionModel` in `regions/yolo_seg.py` | A rectangle per region |
| Outlines (YOLO) | `yolo-seg` (`train/yolo_seg.py`, ultralytics) | `regions/yolo_seg.py` | A traced shape per region |
| Pixel by pixel | `pixel-seg` (`train/pixel_seg.py`) | `regions/pixel_seg.py` | Every pixel given to space, Earth or station |

A `Region` has an `outline` only from the outline and pixel models. **Everything that handles regions treats an empty outline as "the whole box"**, which is how the box models keep working unchanged:

- the search area (`candidates.build_search_area`),
- the records in reports and event files (`pipeline.region_record` adds `outline` only when there is one),
- the live window (`runtime/live.draw_with_outlines` wraps the legacy drawing and passes box-only results straight through).

### The outline model

- Its space, Earth and station masks are made whole before they are outlined (`regions/fields.py`): holes are filled and narrow cuts closed. Two exceptions: where another mask of the frame covers the pixel, and holes in space larger than `regions.space_hole_max`. `regions.field_fill = 0` turns this off.
- It uses one confidence for every class (`model_args.confidence` in its manifest, default 0.4). `RegionConfig.thresholds` belong to the Faster R-CNN model, not this one.
- The YOLO box model also has one confidence for every class; `model_args.class_confidence` in the manifest sets it for single classes.

### The pixel model

`docs/PER_PIXEL_SEG.md` has the full account.

- torchvision's DeepLabV3-MobileNetV3 gives every pixel one of space, Earth and station, and each class's pieces come back as outlined `Region`s. It has no boxes, so a field does not end where a box ends.
- Labels become a class map in `labels/pixelmap.py`. Pixels no outline covers, and those under lens flare, sun, total darkness and no-feed boxes, are "not known" and left out of the loss. They are never called station.
- Its thresholds are a probability cut-off per class (default 0.5). A pixel below it is in no region.
- Islands inside space no larger than `regions.space_hole_max` are given to space (`fields.fill_space_holes`), so a small object the model takes for station is still searched.
- Its training score is the mean overlap (IoU) of the three classes, stored under `map`.
- It supplies no lens flare, total darkness, sun or no-feed regions. Run a box model as the second model for those.

## Two models together

`regions/combined.py`; `--second-weights` on the command line; the second-model field on the Detect page.

- The second model supplies lens flares, total darkness, the sun, no feed and solar panels. The first supplies the rest.
- `best_map_model.pth` is the usual second model, on its usual input. It then calls the night side total darkness, which stops detection, and that is wanted (`docs/V2_PLAN.md` section 11).
- `profiles/dual-models.toml` feeds it corrected colours instead, for comparison.

## Running them

`regions/schedule.py` runs the models in step with the frames (eval) or in a background thread (live).

## Manifests and input

`regions/manifest.py`. Weights trained here carry a manifest: `best.pth` with `best.json` beside it, giving the network kind, the classes, how frames are prepared, and the training record. The detector prepares frames as the manifest says.

Weights with no manifest are the V1 weights and get V1's input (`legacy-v1`: BGR, normalised twice). They were trained on RGB, normalised twice; `regions.input = "rgb-normalized"` in a profile runs them that way. **Do not change that default without a comparison on live clips**: the thresholds were tuned on the BGR behaviour.

A new model type needs three things: a manifest `kind`, a loader in `regions.load_region_model`, and a trainer in `train.TRAINERS`.

## Score thresholds

`regions/thresholds.py`.

- Thresholds belong to a weights file, not to a class, because the kinds of model score on different scales.
- Defaults come from `RegionConfig.thresholds` (Faster R-CNN) or the manifest (YOLO). A file beside the weights, `best.thresholds.json`, overrides them. The sliders on the Detect page and in the control panel write that file, and a running detector re-reads it.
- A changed threshold takes effect without running the model again. The YOLO models are run at a floor of 0.05 and filtered afterwards, and every model keeps its last frame's raw predictions (`refilter`). The pipeline rebuilds the search area when a threshold changes.
- Each event file lists the thresholds in force during it.
- Relabel's sliders are different: they save nothing. They label the frame shown again (`uapd prelabel --frame --threshold`, a child process), and `max_boxes` does not apply to labelling.
