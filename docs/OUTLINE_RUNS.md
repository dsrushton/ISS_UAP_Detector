# Outline model runs

One entry per training run of the outline model (space, earth, station), newest
first. Start a run with `profiles/train-outlines-sei.sh`; its settings are in
`profiles/train-outlines-sei.toml`. Add `--check` to see the data without training.

## Run 3 (8 December 2026): `models/20261208-112555-yolo-seg`

**Change from the run before:** training frames are flipped at random (left-right
and top-bottom); two folders are held out whole for validation; validation is
not flipped.

| | |
|---|---|
| Training frames | 5,155 from the 13 January folders and 13 collected chunks of Run 2 (the no-feed chunk is left out: its black screen is not space), flipped at random |
| Held out, never trained on | `data/collected/frames/20261207-220906_f0031` (150 frames) and `data/masks-jan/sample_9-11/frames_1` (300 frames) |
| Also validation | 264 frames: a twentieth of every training folder, picked at random. They have near copies in training |
| Classes | space, earth, iss (panels count as iss). The lf and sun boxes of sample_9-11 are left out |
| Model, length, other | as Run 2: yolo11s-seg, 960 px, up to 40 epochs, stops after 6 with no new best, touching pieces fused, mosaic on |

The stopping score is over all 714 validation frames. Afterwards score the
held-out folders and the random frames separately: only the first shows how new
footage fares.

A first start with the no-feed chunk in training was stopped after 3 epochs
(0.656, 0.572, 0.665) and its folder removed.

**Result:** stopped itself at epoch 11, best at epoch 5. 30 minutes. Score over
all 714 validation frames, mask mAP50 / mAP50-95 by epoch: 0.637/0.437,
0.606/0.500, 0.621/0.494, 0.602/0.474, **0.701/0.578**, 0.641/0.545, 0.694/0.564,
0.647/0.554, 0.551/0.476, 0.607/0.546, 0.676/0.559.

`best.pt` (epoch 5), mask mAP50 / mAP50-95 on each part of validation:

| Class | Held-out chunk `220906_f0031` | Held-out `sample_9-11` | Random frames |
|---|---|---|---|
| space | 1.000 / 1.000 | 0.222 / 0.149 | 0.996 / 0.844 |
| earth | 1.000 / 1.000 | 0.519 / 0.456 | 0.990 / 0.881 |
| iss | 0.802 / 0.702 | 0.505 / 0.067 | 0.989 / 0.865 |
| all | 0.934 / 0.901 | 0.415 / 0.224 | 0.992 / 0.863 |

`last.pt` (epoch 11) is the same on the chunk, tighter on the random frames
(0.999 / 0.900) and worse on sample_9-11 (0.268 / 0.153; iss 0.039). Run 2's
last weights on sample_9-11, which it did not train on either: 0.257 / 0.210,
iss 0.009.

**What it shows**

- A new chunk of the kind of footage in training is handled well (0.93).
- sample_9-11 is a sunrise: the sun in frame, glare and a streak across the
  picture, the sky lit blue. Nothing like it is in training. The model finds the
  Earth on the clear side and mostly misses the sky and the station
  (`reports/outline-run3-sample_9-11.jpg`). Its labels look right, so the fault
  is the model's, not the labels'.
- The swings from epoch to epoch come from sample_9-11: it is 300 of the 714
  frames and the model's answer on it changes from epoch to epoch.
- `best.pt` is the one to try. It is a challenger: nothing uses it unless it is
  picked on the Detect page.

**What the score means:** only the two held-out columns say anything about new
footage. The random frames have near copies in training.

**Next:** to be decided. Sunrise and glare footage needs to be in training for
the model to learn it; then something else has to be held out in its place.

## Run 2 (8 December 2026): `models/20261208-103829-yolo-seg`

**Change from the run before:** station labels redone by hand in the January
folders (no leftover boxes), whole chunks from the live feed added, three classes
instead of eight, touching pieces fused, validation on flipped frames.

| | |
|---|---|
| Data | `data/masks-jan` sample_1, 2, 3, 4, 5, 7, 8, 9 (13 folders, 3,600 frames) and 14 folders of `data/collected/frames` (1,969 frames) |
| Training frames | 5,569, every frame, not flipped |
| Validation frames | 1,114: a fifth of the same frames, flipped left-right, top-bottom or both in turn |
| Classes | space, earth, iss (panels count as iss); lf, td, sun, nofeed left to the box model |
| Model | yolo11s-seg from COCO weights, 960 px |
| Length | up to 40 epochs, stops after 6 with no new best |
| Other | touching pieces of one class fused (129,875 labels became 53,307 outlines); mosaic on; ultralytics picks optimizer and learning rate |

**Result:** stopped itself at epoch 8; the best score was at epoch 2 and it fell
from there (0.577, 0.604, 0.572, 0.519, 0.574, 0.528, 0.529, 0.520). 24 minutes.

Mask mAP50 / mAP50-95, on the flipped validation frames and on the same number of
training frames shown upright:

| Class | Best (epoch 2), flipped | Last (epoch 8), flipped | Best, upright | Last, upright |
|---|---|---|---|---|
| space | 0.702 / 0.449 | 0.614 / 0.449 | 0.987 / 0.846 | 0.990 / 0.937 |
| earth | 0.700 / 0.474 | 0.587 / 0.326 | 0.989 / 0.857 | 0.989 / 0.906 |
| iss | 0.408 / 0.226 | 0.361 / 0.184 | 0.980 / 0.850 | 0.985 / 0.903 |

**What went wrong:** training only ever saw upright frames, so the model learned
where things usually are (and the station's usual look), and that does not hold
on a flipped frame. The longer it trained, the better it got upright and the
worse flipped, so early stopping kept the least trained weights. `best.pt` is
therefore not the better model; `last.pt` fits the frames more closely. The
upright figures are on frames it trained on, so they show fit, not skill on new
footage.

**What the score means:** validation frames are flipped copies of training frames.
With no flips in training it measures whether the model copes with a flipped
picture, which this run never taught. It cannot pick the stopping point. Judge a
model by running it on new chunks.

**Next:** Run 3: flips in training, two folders held out.

## Run 1 (27 November 2026): `models/20261127-165617-yolo-seg`

Eight classes, January folders only, six folders held out for validation, station
found by elimination (some pieces were still plain boxes). Best at epoch 20 of 30.

| Class | Mask mAP50 | Mask mAP50-95 |
|---|---|---|
| space | 0.663 | 0.570 |
| earth | 0.744 | 0.477 |
| iss | 0.894 | 0.723 |
| lf | 0.100 | 0.039 |

Not comparable with Run 2: different validation frames and classes.
