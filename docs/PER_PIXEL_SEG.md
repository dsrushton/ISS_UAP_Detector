# Per-pixel segmentation: a brief for a new session

Written 11 December 2026. This is a self-contained brief for building a per-pixel
(semantic) segmentation region model as a challenger to the YOLO outline model.
Read `CLAUDE.md` and `docs/V2_PLAN.md` first; this file adds only what they do not have.

## Why

The outline model in use (`models/20261208-112555-yolo-seg/best.pt`, kind `yolo-seg`)
does instance segmentation: separate objects, each with a box, a score and a mask.
Space, Earth and the station are not objects. They are fields that fill the frame
between them. Using an object model for fields causes four things, all seen on
11 December 2026:

1. **Masks are clipped to boxes.** The library (ultralytics) trims every mask to that
   object's own box. On `footage/synth/test_drift.mp4`, frame 900 (cropped frame):
   the station's box is `248, 6, 935, 719` and its outline spans exactly x 248 to 935,
   while the station really reaches left to about x 115. The shading in the live
   window stops in a vertical line at x 248.
2. **Unsearched sky.** The same clipping applies to space. In that frame the left
   space region's box ends at x 351, and the dark sky between x 351 and the station,
   lower middle of the picture, is in no space region, so it is never searched.
3. **Fields come back in pieces.** Space was three regions in that one frame, each
   with its own score, so a piece can drop out when its score dips.
4. **Patch-up code.** `uapd/regions/fields.py` fills holes and closes cuts after the
   model runs.

Turning the clipping off is not a fix. With `ultralytics.utils.ops.crop_mask`
replaced by a pass-through, each mask lights up scattered patches across the frame.

The tight boxes come from the labels, one step removed. YOLO seg is trained on
outlines only and takes each outline's extent as the box. The station outlines in
`data/masks-jan` were made by elimination inside the January 2025 hand-drawn station
box (`uapd masks --eliminate iss`, `eliminate_folder` in `uapd/labels/automask.py`),
so they have straight edges where that box was tight. In a one-in-ten sample of the
labelled frames, 462 of 6,989 station labels had a straight edge of 80 px or more
along their box, away from the picture edge. Worst folders: `sample_18_sunrise/frames_5`,
`frames_19`, `frames_16`, `sample_13_dark_flyover/frames_1`, `Captures/LilBlip/Frames`,
`sample_12/frames_1`.

## What to build

A region model that gives every pixel of the cropped frame one class.

- **Classes: space, Earth, station.** The station is every pixel that is neither
  space nor Earth, over the whole frame. No station box is used in training.
- **Lens flare, sun, total darkness and no feed stay with the box model**, run as the
  second model as now (`regions/combined.py`).
- **Same labels.** The outlines in `data/masks-jan` and `data/collected/frames`
  convert to a per-pixel map: draw space and Earth, call the rest station. Pixels
  under a labelled lens flare or sun should be left out of the loss, not called
  station. Rejected folders, flagged frames and drafts are left out as for any trainer.
- **Validation split by position within a folder**, never at random, and whole
  held-out folders where the trainers already support it.

## Where it goes

Follow the existing pattern for a new model type (`CLAUDE.md`, Conventions):

- a manifest `kind` in `uapd/regions/manifest.py`
- a loader branch in `regions.load_region_model` (`uapd/regions/__init__.py`) and a
  model class beside `uapd/regions/yolo_seg.py`
- a trainer registered in `train.TRAINERS` (`uapd/train/__init__.py`)
- the Retrain page's model-type choice (`uapd/app/`)

The model must return `Region`s with an `outline`, one or more per class, so the
search area (`candidates.build_search_area`), reports, event files and the live
window work unchanged. It has no per-object score: decide what `score` means (the
mean class probability inside the region is one option) and how the sensitivity
sliders apply (a per-class probability cut-off is the natural reading). Thresholds
belong to the weights file, as for the other kinds.

Model choice is open. torchvision has small ones that need no new dependency
(`lraspp_mobilenet_v3_large`, `deeplabv3_mobilenet_v3_large`). Speed matters little:
the region model runs every `regions.cycle_frames` (120) frames in a background thread.

## What done looks like

- `uapd train` with the new kind writes `best.*` and a manifest, and records versions.
- `uapd eval` runs it, alone and with the box model as second.
- On `footage/synth/test_drift.mp4` (truth beside it; made from
  `footage/test_drift_source.mp4` and `profiles/test-drift.objects.json`) it finds
  all four planted objects with no other tracks. The current models' result is in
  `reports/synth/test_drift.score.json`: 4 of 4, 1342 of 1580 frames, 0 other tracks.
- On frame 900 of that clip the station region reaches the station's real left edge
  and no dark sky beside the station is outside space.
- The same comparison on the held clips in `footage/synth/held`.
- Tests need no GPU, weights or network.
- It stays a challenger: nothing switches the detector to it.

## What a first look at the labels showed

"The station is whatever is not space or Earth" was tried on one frame from each of
eight label folders on 11 December 2026 (no labels were changed). It is right where
space and Earth are labelled all the way to each other, and wrong wherever some
other part of the frame has no label:

- **Good:** `sample_12/frames_1`, `sample_7_overflight/frames_1`,
  `Captures/LilBlip/Frames` (the upper half of the station, missing from the label
  now, comes back).
- **The glow along the limb.** In `sample_1/frames_5` and `sample_2/frames_5` there
  is a thin unlabelled band between the space outline and the Earth outline. The
  rule calls it station.
- **Night-side Earth, glare and dark frames.** In `sample_18_sunrise/frames_5` and
  `sample_13_dark_flyover/frames_1` large dark or washed-out areas have no label and
  the rule calls them station.
- **Lens flare boxes.** Taking the flares' boxes out of the station removes real
  station under a large flare box (`sample_18_sunrise/frames_19`).

So a per-pixel model needs a fourth value, "not known", that is left out of the
loss: the limb band, glare, and anything unlabelled that does not touch the station
as it is labelled now. Do not train "everything else is station" as it stands.

## Known limits

- It cures the box problem, not label errors. Where a space outline is wrong, the
  new model learns the same mistake.
- None of this has been trained or measured. The case for it is how the two kinds
  of model work, plus the four effects above.

## State of the repo when this was written

Branch `v2.0`, with uncommitted work: synthetic objects and tuning (`uapd/synth.py`,
`uapd/eval/tune.py`), the test clip on T, the live control panel
(`uapd/runtime/panel.py`), changeable candidate settings, the rewritten performance
report and the shading of Earth and station in the live window. Defaults changed
that day: `candidates.min_dimension` 3, `candidates.min_area` 9,
`regions.darkness_area_threshold` 0.4.

## First run, 11 December 2026

Built as the `pixel-seg` kind (`uapd/train/pixel_seg.py`, `uapd/regions/pixel_seg.py`,
`uapd/labels/pixelmap.py`) and trained once, quickly: `profiles/train-pixel-seg.toml`,
60 frames of each folder (2,136 frames), 8 epochs of about 90 s. Run folder
`models/20261211-153258-pixel-seg`; reports in `reports/pixel-seg`. "Known limits"
above said nothing had been measured; this is the first measurement.

Unlabelled pixels were trained as "not known", and the station only where it is
labelled now. Not as "everything else".

Against the YOLO outline model (`models/20261208-112555-yolo-seg/best.pt`), each
with `models/20261210-145614-rcnn-boxes/best.pth` as second model where a clip is run:

| | YOLO outline | per-pixel |
|---|---|---|
| Held-out label folders (450 frames new to both), mean overlap | 0.591 | 0.840 |
| space / Earth / station overlap | 0.47 / 0.86 / 0.44 | 0.94 / 0.88 / 0.71 |
| labelled pixels in no region | 25.9 % | 0.1 % |
| `test_drift.mp4`: objects, frames found, other tracks | 4 of 4, 1342 of 1580, 0 | 4 of 4, 1480 of 1580, 0 |
| five held clips: objects, frames found, other tracks | 78 of 120, 6542 of 11670, 2 | 81 of 120, 6936 of 11670, 3 |

On frame 900 of the test clip the station reaches its left edge and the dark sky at
lower middle is space (`reports/pixel-seg/frame900.jpg`).

Open after this run:

- One more track of something other than a planted object, on `iss2022.s24`. Not looked at.
- `night.s25` found fewer frames (991 against 1056).
- The validation score swung between 0.33 and 0.56 for epochs 2 to 6 and settled
  only when the learning rate dropped at epoch 7. 0.0003 is too high for this network;
  the next run should use 0.0001 and more of each folder.
- Station overlap of 0.71 is measured against labels that are themselves cut short by
  the January 2025 boxes, so it understates the model where it is right and the label is not.
